"""Chase-Lev work-stealing runtime pool, cooperative cancellation, and parallel primitives.

Provides a zero-allocation stack-task `WorkStealingPool` with per-worker
128-byte padded Chase-Lev deques, an MPMC injector queue, xorshift64* victim
stealing, help-first `fork_join`, binary-split / bounded dynamic-pull
`parallel_for`, and TLS-propagated cooperative `CancelToken`.

Algorithm references:
- David Chase & Yossi Lev, "Dynamic Circular Work-Stealing Deque" (SPAA 2005).
- Nhat Minh Le, Antoniu Pop, Albert Cohen, & Francesco Zappa Nardelli,
  "Correct and Efficient Work-Stealing for Weak Memory Models" (PPoPP 2013).
- George Marsaglia (2003) / Sebastiano Vigna (2016), xorshift64* PRNG.
"""

from .os_sync import OsMutex, OsParker, OsThread, OsTlsKey, cpu_relax, os_yield
from .runtime import parallelism_level
from std.atomic import Atomic, Ordering, fence
from std.benchmark import keep
from std.ffi import _Global
from std.math import max, min
from std.memory import (
    Allocation,
    Layout,
    OpaquePointer,
    OwnedPointer,
    ThinAllocation,
    alloc,
    dealloc,
)
from std.os import abort
from std.os.env import getenv
from std.sys.info import CompilationTarget, num_logical_cores, num_physical_cores
from std.time import perf_counter_ns

comptime _DEQUE_CAP: Int = 1024
comptime _DEQUE_MASK: Int = _DEQUE_CAP - 1
comptime _SPIN_HINTS_PER_POLL: Int = 16
comptime _IDLE_SPIN_NS: Int = 15_000
comptime _ACTIVE_SPIN_NS: Int = 250_000

comptime TaskFn = def(OpaquePointer[MutUntrackedOrigin]) thin -> None
"""Thin stack-task entrypoint taking an untracked context pointer."""


@fieldwise_init
struct StackTask(Copyable, Movable, TrivialRegisterPassable):
    """Zero-allocation task descriptor placed directly on the caller's stack."""

    var fn_ptr: TaskFn
    """Function pointer invoked by the worker or help-first loop."""
    var ctx: OpaquePointer[MutUntrackedOrigin]
    """Untracked context pointer passed to `fn_ptr`."""


struct CancelToken(Movable):
    """Cooperative cancellation token safe to share across worker threads."""

    var _cancelled: Atomic[UInt8]
    var _deadline_ns: UInt64

    def __init__(out self, deadline_ns: UInt64 = 0):
        """Construct a cancellation token with an optional monotonic deadline.

        Args:
            deadline_ns: Monotonic deadline in nanoseconds (`0` disables deadline).
        """
        self._cancelled = Atomic[UInt8](0)
        self._deadline_ns = deadline_ns

    def __init__(out self, *, deinit move: Self):
        """Move-construct a cancellation token.

        Args:
            move: Source cancellation token.
        """
        self._cancelled = Atomic[UInt8](
            move._cancelled.load[ordering=Ordering.relaxed]()
        )
        self._deadline_ns = move._deadline_ns

    @staticmethod
    def with_deadline_ns(deadline_ns: UInt64) -> Self:
        """Create a cancellation token that automatically trips at `deadline_ns`.

        Args:
            deadline_ns: Monotonic timestamp in nanoseconds after which
                `is_cancelled()` returns `True`.

        Returns:
            A new `CancelToken` configured with the given deadline.
        """
        return Self(deadline_ns=deadline_ns)

    @always_inline
    def is_cancelled(self) -> Bool:
        """Return whether cancellation was requested or the deadline expired.

        Returns:
            `True` if `cancel()` was called or `perf_counter_ns() >= deadline_ns`.
        """
        if self._cancelled.load[ordering=Ordering.acquire]() != 0:
            return True
        if (
            self._deadline_ns != 0
            and UInt64(perf_counter_ns()) >= self._deadline_ns
        ):
            return True
        return False

    @always_inline
    def cancel(mut self):
        """Mark this token as cancelled with release visibility."""
        self._cancelled.store[ordering=Ordering.release](1)

    @always_inline
    def reset(mut self):
        """Clear an explicit cancellation flag with release visibility."""
        self._cancelled.store[ordering=Ordering.release](0)


struct _TlsKeys(Movable):
    var worker_key: OsTlsKey
    var cancel_key: OsTlsKey

    def __init__(out self):
        self.worker_key = OsTlsKey(delete_on_deinit=False)
        self.cancel_key = OsTlsKey(delete_on_deinit=False)


struct _TlsKeysHandle(Movable):
    var ptr: Pointer[_TlsKeys, MutUntrackedOrigin]

    def __init__(out self):
        var a = alloc(Layout[_TlsKeys].single())
        self.ptr = a^.unsafe_leak().unsafe_origin_cast[MutUntrackedOrigin]()
        self.ptr.unsafe_write(_TlsKeys())


def _init_tls_keys_handle() -> _TlsKeysHandle:
    return _TlsKeysHandle()


def _get_tls_keys() -> Pointer[_TlsKeys, MutUntrackedOrigin]:
    try:
        return _Global[
            "MOSTRA_WS_TLS_KEYS", _init_tls_keys_handle
        ].get_or_create_ptr()[].ptr
    except e:
        abort(String("Failed to initialize work-stealing TLS keys: ", e))


@always_inline
def _get_cancel_tls_key() -> Pointer[OsTlsKey, MutUntrackedOrigin]:
    var keys = _get_tls_keys()
    return Pointer(to=keys[].cancel_key).unsafe_origin_cast[MutUntrackedOrigin]()


@always_inline
def _get_worker_tls_key() -> Pointer[OsTlsKey, MutUntrackedOrigin]:
    var keys = _get_tls_keys()
    return Pointer(to=keys[].worker_key).unsafe_origin_cast[MutUntrackedOrigin]()


@always_inline
def current_cancel_token() -> Optional[Pointer[CancelToken, ImmUntrackedOrigin]]:
    """Return the active thread-local `CancelToken` pointer, if any.

    Returns:
        Pointer to the current thread's active `CancelToken`, or `None`.
    """
    var raw = _get_cancel_tls_key()[].get()
    if case .some(ptr) = raw:
        return (
            ptr.unsafe_bitcast[CancelToken]()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
    return None


@always_inline
def push_cancel_token(
    token: Optional[Pointer[CancelToken, ImmUntrackedOrigin]],
) -> Optional[Pointer[CancelToken, ImmUntrackedOrigin]]:
    """Install `token` into thread-local storage and return the previous token.

    Args:
        token: New active `CancelToken` pointer, or `None` to clear.

    Returns:
        The previously active `CancelToken` pointer to pass to
        `pop_cancel_token`.
    """
    var prev = current_cancel_token()
    var key = _get_cancel_tls_key()
    if case .some(tok) = token:
        key[].set(
            tok.unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
    else:
        key[].set(None)
    return prev


@always_inline
def pop_cancel_token(
    prev: Optional[Pointer[CancelToken, ImmUntrackedOrigin]],
):
    """Restore a previously saved thread-local `CancelToken`.

    Args:
        prev: Previous token returned by `push_cancel_token`.
    """
    var key = _get_cancel_tls_key()
    if case .some(tok) = prev:
        key[].set(
            tok.unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
    else:
        key[].set(None)


struct _WorkStealingDeque:
    """Fixed-capacity Chase-Lev work-stealing deque with 128-byte cache padding
    and TSan-safe atomic ring slot storage.
    """

    var _top: Atomic[Int64]
    var _pad0: Array[Int64, 15]
    var _bottom: Atomic[Int64]
    var _pad1: Array[Int64, 15]
    var _fn_addrs: Array[Atomic[Int64], _DEQUE_CAP]
    var _ctx_addrs: Array[Atomic[Int64], _DEQUE_CAP]

    def __init__(out self):
        self._top = Atomic[Int64](0)
        self._pad0 = Array[Int64, 15](fill=0)
        self._bottom = Atomic[Int64](0)
        self._pad1 = Array[Int64, 15](fill=0)
        self._fn_addrs = Array[Atomic[Int64], _DEQUE_CAP](uninitialized=True)
        self._ctx_addrs = Array[Atomic[Int64], _DEQUE_CAP](uninitialized=True)
        var fn_ptr = self._fn_addrs.unsafe_ptr()
        var ctx_ptr = self._ctx_addrs.unsafe_ptr()
        for i in range(_DEQUE_CAP):
            fn_ptr.unsafe_offset(i).unsafe_write(Atomic[Int64](0))
            ctx_ptr.unsafe_offset(i).unsafe_write(Atomic[Int64](0))

    @always_inline
    def has_tasks(self) -> Bool:
        var t = self._top.load[ordering=Ordering.acquire]()
        var b = self._bottom.load[ordering=Ordering.acquire]()
        return t < b

    @always_inline
    def push(mut self, task: StackTask) -> Bool:
        var b = self._bottom.load[ordering=Ordering.relaxed]()
        var t = self._top.load[ordering=Ordering.acquire]()
        if b - t >= Int64(_DEQUE_CAP - 1):
            return False
        var idx = Int(b & Int64(_DEQUE_MASK))
        var fn_copy = task.fn_ptr
        var fn_addr = Pointer(to=fn_copy).unsafe_bitcast[Int64]()[]
        var ctx_addr = Int64(Int(task.ctx))
        self._fn_addrs[idx].store[ordering=Ordering.relaxed](fn_addr)
        self._ctx_addrs[idx].store[ordering=Ordering.relaxed](ctx_addr)
        self._bottom.store[ordering=Ordering.release](b + 1)
        return True

    @always_inline
    def pop(mut self) -> Optional[StackTask]:
        var cur_b = self._bottom.load[ordering=Ordering.relaxed]()
        if cur_b <= self._top.load[ordering=Ordering.acquire]():
            return None
        var b = cur_b - 1
        self._bottom.store[ordering=Ordering.relaxed](b)
        fence[Ordering.sequential]()
        var t = self._top.load[ordering=Ordering.relaxed]()
        if t > b:
            self._bottom.store[ordering=Ordering.relaxed](b + 1)
            return None
        var idx = Int(b & Int64(_DEQUE_MASK))
        var fn_addr = self._fn_addrs[idx].load[ordering=Ordering.relaxed]()
        var ctx_addr = self._ctx_addrs[idx].load[ordering=Ordering.relaxed]()
        if t == b:
            var expected = t
            var won = self._top.compare_exchange[
                success_ordering=Ordering.sequential,
                failure_ordering=Ordering.relaxed,
            ](expected, t + 1)
            self._bottom.store[ordering=Ordering.relaxed](b + 1)
            if not won:
                return None
        var fn_ptr = Pointer(to=fn_addr).unsafe_bitcast[TaskFn]()[]
        var ctx = OpaquePointer[MutUntrackedOrigin](
            unsafe_from_address=Int(ctx_addr)
        )
        return StackTask(fn_ptr=fn_ptr, ctx=ctx)

    @always_inline
    def steal(mut self) -> Optional[StackTask]:
        var t0 = self._top.load[ordering=Ordering.relaxed]()
        var b0 = self._bottom.load[ordering=Ordering.relaxed]()
        if t0 >= b0:
            return None
        var t = self._top.load[ordering=Ordering.acquire]()
        fence[Ordering.sequential]()
        var b = self._bottom.load[ordering=Ordering.acquire]()
        if t < b:
            var idx = Int(t & Int64(_DEQUE_MASK))
            var fn_addr = self._fn_addrs[idx].load[ordering=Ordering.relaxed]()
            var ctx_addr = self._ctx_addrs[idx].load[ordering=Ordering.relaxed]()
            var expected = t
            if not self._top.compare_exchange[
                success_ordering=Ordering.sequential,
                failure_ordering=Ordering.relaxed,
            ](expected, t + 1):
                return None
            var fn_ptr = Pointer(to=fn_addr).unsafe_bitcast[TaskFn]()[]
            var ctx = OpaquePointer[MutUntrackedOrigin](
                unsafe_from_address=Int(ctx_addr)
            )
            return StackTask(fn_ptr=fn_ptr, ctx=ctx)
        return None


struct _InjectorQueue:
    """Global MPMC circular ring queue guarded by `OsMutex` with atomic empty check."""

    var _mtx: OsMutex
    var _len: Atomic[Int64]
    var _buf: Allocation[StackTask]
    var _cap: Int
    var _head: Int
    var _tail: Int
    var _count: Int

    def __init__(out self, initial_cap: Int = 256, *, deferred: Bool = False):
        self._mtx = OsMutex(deferred=deferred)
        self._len = Atomic[Int64](0)
        var cap = max(initial_cap, 16)
        self._buf = alloc(Layout[StackTask](length=cap))
        self._cap = cap
        self._head = 0
        self._tail = 0
        self._count = 0

    def init(mut self):
        self._mtx.init()

    def __deinit__(deinit self):
        self._mtx.destroy()
        dealloc(self._buf^)

    @always_inline
    def is_empty(self) -> Bool:
        return self._len.load[ordering=Ordering.acquire]() == 0

    def _grow(mut self, min_cap: Int):
        var new_cap = self._cap * 2
        while new_cap < min_cap:
            new_cap *= 2
        var new_alloc = alloc(Layout[StackTask](length=new_cap))
        var dst = new_alloc.unsafe_ptr()
        var src = self._buf.unsafe_ptr()
        for i in range(self._count):
            var idx = (self._head + i) % self._cap
            dst.unsafe_offset(i).unsafe_write(src.unsafe_offset(idx)[])
        var old_alloc = self._buf^
        self._buf = new_alloc^
        dealloc(old_alloc^)
        self._cap = new_cap
        self._head = 0
        self._tail = self._count

    def push(mut self, task: StackTask):
        self._mtx.lock()
        if self._count == self._cap:
            self._grow(self._cap + 1)
        self._buf.unsafe_ptr().unsafe_offset(self._tail).unsafe_write(task)
        self._tail = (self._tail + 1) % self._cap
        self._count += 1
        self._len.store[ordering=Ordering.sequential](Int64(self._count))
        self._mtx.unlock()

    def push_many(mut self, tasks: Pointer[StackTask, ImmUntrackedOrigin], n: Int):
        if n <= 0:
            return
        self._mtx.lock()
        if self._count + n > self._cap:
            self._grow(self._count + n)
        var ptr = self._buf.unsafe_ptr()
        for i in range(n):
            ptr.unsafe_offset(self._tail).unsafe_write(tasks.unsafe_offset(i)[])
            self._tail = (self._tail + 1) % self._cap
        self._count += n
        self._len.store[ordering=Ordering.sequential](Int64(self._count))
        self._mtx.unlock()

    def push_copies(mut self, task: StackTask, n: Int):
        if n <= 0:
            return
        self._mtx.lock()
        if self._count + n > self._cap:
            self._grow(self._count + n)
        var ptr = self._buf.unsafe_ptr()
        for _ in range(n):
            ptr.unsafe_offset(self._tail).unsafe_write(task)
            self._tail = (self._tail + 1) % self._cap
        self._count += n
        self._len.store[ordering=Ordering.sequential](Int64(self._count))
        self._mtx.unlock()

    @always_inline
    def pop(mut self) -> Optional[StackTask]:
        if self._len.load[ordering=Ordering.acquire]() == 0:
            return None
        self._mtx.lock()
        if self._count == 0:
            self._mtx.unlock()
            return None
        var task = self._buf.unsafe_ptr().unsafe_offset(self._head)[]
        self._head = (self._head + 1) % self._cap
        self._count -= 1
        self._len.store[ordering=Ordering.release](Int64(self._count))
        self._mtx.unlock()
        return task


@fieldwise_init
struct _WorkerArg(Copyable, Movable, TrivialRegisterPassable):
    var pool_state: Pointer[_PoolState, MutUntrackedOrigin]
    var worker_id: Int


struct _PoolState:
    var num_workers: Int
    var spawned_workers: Int
    var shutdown: Atomic[UInt8]
    var ext_owner: Atomic[UInt8]
    var active_calls: Atomic[Int32]
    var deques_alloc: Allocation[_WorkStealingDeque]
    var deques: Pointer[_WorkStealingDeque, MutUntrackedOrigin]
    var threads_alloc: Allocation[OsThread]
    var threads: Pointer[OsThread, MutUntrackedOrigin]
    var args_alloc: Allocation[_WorkerArg]
    var args: Pointer[_WorkerArg, MutUntrackedOrigin]
    var injector: _InjectorQueue
    var parker: OsParker
    var worker_tls_key: Pointer[OsTlsKey, MutUntrackedOrigin]
    var cancel_tls_key: Pointer[OsTlsKey, MutUntrackedOrigin]

    def __init__(out self, num_workers: Int):
        self.num_workers = num_workers
        self.spawned_workers = 0
        self.shutdown = Atomic[UInt8](0)
        self.ext_owner = Atomic[UInt8](0)
        self.active_calls = Atomic[Int32](0)

        var total_deques = num_workers + 1
        self.deques_alloc = alloc(
            Layout[_WorkStealingDeque](length=total_deques)
        )
        self.deques = self.deques_alloc.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        for i in range(total_deques):
            self.deques.unsafe_offset(i).unsafe_write(
                init_with=lambda () -> _WorkStealingDeque: _WorkStealingDeque()
            )

        self.threads_alloc = alloc(Layout[OsThread](length=num_workers))
        self.threads = self.threads_alloc.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        self.args_alloc = alloc(Layout[_WorkerArg](length=num_workers))
        self.args = self.args_alloc.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        self.injector = _InjectorQueue(deferred=True)
        self.parker = OsParker(deferred=True)
        var keys = _get_tls_keys()
        self.worker_tls_key = Pointer(to=keys[].worker_key).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.cancel_tls_key = Pointer(to=keys[].cancel_key).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

    def init_sync(mut self):
        self.injector.init()
        self.parker.init()

    def __deinit__(deinit self):
        self.shutdown.store[ordering=Ordering.release](1)
        self.parker.shutdown()
        for i in range(self.spawned_workers):
            self.threads.unsafe_offset(i).unsafe_take_pointee().join()
        keep(self.parker)
        keep(self.injector)
        keep(self.shutdown)
        dealloc(self.threads_alloc^)
        dealloc(self.args_alloc^)
        for i in range(self.num_workers + 1):
            self.deques.unsafe_offset(i).unsafe_deinit_pointee()
        dealloc(self.deques_alloc^)


@always_inline
def _xorshift64_star(mut state: UInt64) -> UInt64:
    state ^= state >> 12
    state ^= state << 25
    state ^= state >> 27
    return state * 0x2545F4914F6CDD1D


def _pool_has_work(raw_state: OpaquePointer[MutUntrackedOrigin]) -> Bool:
    var state = raw_state.unsafe_bitcast[_PoolState]()
    if state[].shutdown.load[ordering=Ordering.acquire]() != 0:
        return True
    if not state[].injector.is_empty():
        return True
    var total_deques = state[].num_workers + 1
    for i in range(total_deques):
        if state[].deques.unsafe_offset(i)[].has_tasks():
            return True
    return False


@always_inline
def _steal_any(
    state: Pointer[_PoolState, MutUntrackedOrigin],
    self_id: Int,
    mut rng: UInt64,
) -> Optional[StackTask]:
    var n = state[].num_workers + 1
    var start = Int(_xorshift64_star(rng) % UInt64(n))
    for offset in range(n):
        var victim = (start + offset) % n
        if victim == self_id:
            continue
        var stolen = state[].deques.unsafe_offset(victim)[].steal()
        if stolen:
            return stolen
    return None


def _worker_entry(
    raw_arg: OpaquePointer[MutUntrackedOrigin],
) abi("C") -> Optional[OpaquePointer[MutUntrackedOrigin]]:
    var arg_ptr = raw_arg.unsafe_bitcast[_WorkerArg]()
    var state = arg_ptr[].pool_state
    var wid = arg_ptr[].worker_id

    state[].worker_tls_key[].set(raw_arg)
    state[].parker.park_initial[_pool_has_work](
        state.unsafe_bitcast[NoneType]()
    )

    var rng = UInt64(wid + 1) * 0x9E3779B97F4A7C15
    if rng == 0:
        rng = 0x9E3779B97F4A7C15

    var spin_rounds = 0
    var idle_start_ns = 0
    var is_spinning = True
    while state[].shutdown.load[ordering=Ordering.acquire]() == 0:
        var task = state[].deques.unsafe_offset(wid)[].pop()
        if not task:
            task = _steal_any(state, wid, rng)
        if not task:
            task = state[].injector.pop()

        if case .some(t) = task:
            if is_spinning:
                state[].parker.leave_idle()
                is_spinning = False
            spin_rounds = 0
            t.fn_ptr(t.ctx)
            continue

        if not is_spinning:
            state[].parker.enter_idle()
            is_spinning = True
            spin_rounds = 0
            continue

        if spin_rounds == 0:
            idle_start_ns = perf_counter_ns()
            for _ in range(_SPIN_HINTS_PER_POLL):
                cpu_relax()
            spin_rounds = 1
            continue

        var limit_ns = (
            _ACTIVE_SPIN_NS if state[].active_calls.load[
                ordering=Ordering.acquire
            ]()
            > 0 else _IDLE_SPIN_NS
        )
        if (spin_rounds & 7) == 0:
            var elapsed = perf_counter_ns() - idle_start_ns
            if elapsed >= limit_ns:
                spin_rounds = 0
                state[].parker.park[_pool_has_work](
                    state.unsafe_bitcast[NoneType]()
                )
                continue
            if elapsed >= 150_000:
                os_yield()
                spin_rounds += 1
                continue

        for _ in range(_SPIN_HINTS_PER_POLL):
            cpu_relax()
        spin_rounds += 1

    if is_spinning:
        state[].parker.mark_inactive()
    state[].worker_tls_key[].set(None)
    return None


@fieldwise_init
struct _ForkBranchCtx(Copyable, Movable):
    var branch_idx: Int
    var user_ctx: OpaquePointer[MutUntrackedOrigin]
    var remaining_ptr: Pointer[Atomic[Int32], MutUntrackedOrigin]
    var cancel_tok: Optional[Pointer[CancelToken, ImmUntrackedOrigin]]
    var cancel_key: Pointer[OsTlsKey, MutUntrackedOrigin]


def _fork_branch_trampoline[
    branch_fn: def(Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
](raw_ctx: OpaquePointer[MutUntrackedOrigin]):
    var cptr = raw_ctx.unsafe_bitcast[_ForkBranchCtx]()
    # Read all fields before executing branch_fn and before decrementing remaining.
    var idx = cptr[].branch_idx
    var uctx = cptr[].user_ctx
    var rem_ptr = cptr[].remaining_ptr
    var tok = cptr[].cancel_tok
    var ckey = cptr[].cancel_key

    if case .some(t) = tok:
        var prev_raw = ckey[].get()
        ckey[].set(
            t.unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        branch_fn(idx, uctx)
        ckey[].set(prev_raw)
    else:
        branch_fn(idx, uctx)

    # Very last memory access: caller may observe 0 and unwind stack immediately.
    _ = rem_ptr[].fetch_sub[ordering=Ordering.release](1)


@always_inline
def _is_cancelled_pair(
    c1: Optional[Pointer[CancelToken, ImmUntrackedOrigin]],
    c2: Optional[Pointer[CancelToken, ImmUntrackedOrigin]],
) -> Bool:
    if case .some(p1) = c1:
        if p1[].is_cancelled():
            return True
    if case .some(p2) = c2:
        if p2[].is_cancelled():
            return True
    return False


comptime _RangeFn = def(Int, Int, OpaquePointer[MutUntrackedOrigin]) thin -> None


@fieldwise_init
struct _ParSplitEnv(Copyable, Movable):
    var self_fn: TaskFn
    var range_fn: _RangeFn
    var pool: Pointer[WorkStealingPool, MutUntrackedOrigin]
    var eff_grain: Int
    var eff_split: Int
    var user_ctx: OpaquePointer[MutUntrackedOrigin]
    var cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]]
    var tls_cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]]
    var abort_on_cancel: Bool


@fieldwise_init
struct _ParSplitNode(Copyable, Movable):
    var env: Pointer[_ParSplitEnv, ImmUntrackedOrigin]
    var start: Int
    var end: Int
    var remaining_ptr: Pointer[Atomic[Int32], MutUntrackedOrigin]


@always_inline
def _exec_leaf(
    rfn: _RangeFn,
    start: Int,
    end: Int,
    eff_grain: Int,
    user_ctx: OpaquePointer[MutUntrackedOrigin],
    cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]],
    tls_cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]],
    abort_on_cancel: Bool,
):
    if not abort_on_cancel or (not cancel and not tls_cancel):
        rfn(start, end, user_ctx)
        return
    var cur = start
    while cur < end:
        if _is_cancelled_pair(cancel, tls_cancel):
            break
        var nxt = min(cur + eff_grain, end)
        rfn(cur, nxt, user_ctx)
        cur = nxt


def _par_split_run(
    env: Pointer[_ParSplitEnv, ImmUntrackedOrigin],
    var start: Int,
    end: Int,
):
    if start >= end:
        return
    if env[].abort_on_cancel and _is_cancelled_pair(
        env[].cancel, env[].tls_cancel
    ):
        return
    if end - start <= env[].eff_split:
        _exec_leaf(
            env[].range_fn,
            start,
            end,
            env[].eff_grain,
            env[].user_ctx,
            env[].cancel,
            env[].tls_cancel,
            env[].abort_on_cancel,
        )
        return

    var pool = env[].pool
    var state_ptr = pool[]._state_ptr()
    var wid = pool[]._current_worker_id(state_ptr)
    var remaining = Atomic[Int32](0)
    var rem_ptr = Pointer(to=remaining).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var nodes = Array[_ParSplitNode, 32](uninitialized=True)
    var nodes_ptr = nodes.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var depth = 0

    while end - start > env[].eff_split and depth < 32:
        if env[].abort_on_cancel and _is_cancelled_pair(
            env[].cancel, env[].tls_cancel
        ):
            break
        var mid = start + (end - start) // 2
        _ = remaining.fetch_add[ordering=Ordering.relaxed](1)
        nodes_ptr.unsafe_offset(depth).unsafe_write(
            _ParSplitNode(
                env=env,
                start=start,
                end=mid,
                remaining_ptr=rem_ptr,
            )
        )
        var task = StackTask(
            fn_ptr=env[].self_fn,
            ctx=nodes_ptr.unsafe_offset(depth).unsafe_bitcast[NoneType](),
        )
        if wid >= 0:
            if not state_ptr[].deques.unsafe_offset(wid)[].push(task):
                state_ptr[].injector.push(task)
        else:
            state_ptr[].injector.push(task)
        if depth < 5:
            state_ptr[].parker.notify_all(
                min(state_ptr[].num_workers, 1 << depth)
            )
        depth += 1
        start = mid

    if start < end and (
        not env[].abort_on_cancel
        or not _is_cancelled_pair(env[].cancel, env[].tls_cancel)
    ):
        _exec_leaf(
            env[].range_fn,
            start,
            end,
            env[].eff_grain,
            env[].user_ctx,
            env[].cancel,
            env[].tls_cancel,
            env[].abort_on_cancel,
        )

    var rng = UInt64(wid + 2) * 0x9E3779B97F4A7C15
    if rng == 0:
        rng = 0x9E3779B97F4A7C15
    pool[]._help_until_zero(state_ptr, wid, rng, remaining)
    keep(remaining)
    keep(nodes)


def _par_split_task(raw_ctx: OpaquePointer[MutUntrackedOrigin]):
    var cptr = raw_ctx.unsafe_bitcast[_ParSplitNode]()
    var env = cptr[].env
    var start = cptr[].start
    var end = cptr[].end
    var rem_ptr = cptr[].remaining_ptr

    var eff_tok = env[].cancel if env[].cancel else env[].tls_cancel
    if eff_tok:
        var prev = push_cancel_token(eff_tok)
        _par_split_run(env, start, end)
        pop_cancel_token(prev)
    else:
        _par_split_run(env, start, end)

    # Very last memory access before parent stack frame may unwind.
    _ = rem_ptr[].fetch_sub[ordering=Ordering.release](1)


@fieldwise_init
struct _PullSharedCtx(Copyable, Movable):
    var next_chunk: Pointer[Atomic[Int64], MutUntrackedOrigin]
    var remaining: Pointer[Atomic[Int32], MutUntrackedOrigin]
    var total: Int
    var eff_grain: Int
    var num_chunks: Int
    var user_ctx: OpaquePointer[MutUntrackedOrigin]
    var cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]]
    var tls_cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]]
    var abort_on_cancel: Bool


@always_inline
def _run_pull_loop[
    range_fn: def(Int, Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
](
    next_ptr: Pointer[Atomic[Int64], MutUntrackedOrigin],
    total: Int,
    eff_grain: Int,
    num_chunks: Int,
    user_ctx: OpaquePointer[MutUntrackedOrigin],
    cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]],
    tls_cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]],
    abort_on_cancel: Bool,
):
    while True:
        if abort_on_cancel and _is_cancelled_pair(cancel, tls_cancel):
            break
        var idx = Int(next_ptr[].fetch_add[ordering=Ordering.relaxed](1))
        if idx >= num_chunks:
            break
        var s = idx * eff_grain
        var e = min(s + eff_grain, total)
        range_fn(s, e, user_ctx)


def _pull_worker_trampoline[
    range_fn: def(Int, Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
](raw_ctx: OpaquePointer[MutUntrackedOrigin]):
    var cptr = raw_ctx.unsafe_bitcast[_PullSharedCtx]()
    var next_ptr = cptr[].next_chunk
    var rem_ptr = cptr[].remaining
    var total = cptr[].total
    var eff_grain = cptr[].eff_grain
    var num_chunks = cptr[].num_chunks
    var uctx = cptr[].user_ctx
    var cancel = cptr[].cancel
    var tls_cancel = cptr[].tls_cancel
    var abort_on_cancel = cptr[].abort_on_cancel

    var eff_tok = cancel if cancel else tls_cancel
    if eff_tok:
        var prev = push_cancel_token(eff_tok)
        _run_pull_loop[range_fn](
            next_ptr,
            total,
            eff_grain,
            num_chunks,
            uctx,
            cancel,
            tls_cancel,
            abort_on_cancel,
        )
        pop_cancel_token(prev)
    else:
        _run_pull_loop[range_fn](
            next_ptr,
            total,
            eff_grain,
            num_chunks,
            uctx,
            cancel,
            tls_cancel,
            abort_on_cancel,
        )

    # Very last memory access before caller may unwind stack.
    _ = rem_ptr[].fetch_sub[ordering=Ordering.release](1)


def _parse_positive_int(s: String) -> Int:
    if s.byte_length() == 0:
        return 0
    var val = 0
    for b in s.as_bytes():
        if b < UInt8(ord("0")) or b > UInt8(ord("9")):
            return 0
        val = val * 10 + Int(b - UInt8(ord("0")))
    return val


def _resolve_worker_count(requested: Int) -> Int:
    if requested > 0:
        return requested
    var env_val = _parse_positive_int(getenv("MOSTRA_NUM_THREADS"))
    if env_val > 0:
        return env_val
    var phys = num_physical_cores()
    comptime if CompilationTarget.is_macos():
        var par = parallelism_level()
        if par > 0:
            if phys > 0:
                return min(phys, par)
            return par
    if phys > 0:
        return phys
    var logical = num_logical_cores()
    return max(logical, 1)


struct _GlobalPoolSlot:
    var lock: OsMutex
    var pool_addr: Atomic[Int64]

    def __init__(out self):
        self.lock = OsMutex(deferred=True)
        self.pool_addr = Atomic[Int64](0)

    def init_lock(mut self):
        self.lock.init()


struct _GlobalPoolHolder(Movable):
    var slot: Pointer[_GlobalPoolSlot, MutUntrackedOrigin]

    def __init__(out self):
        var a = alloc(Layout[_GlobalPoolSlot].single())
        self.slot = a^.unsafe_leak().unsafe_origin_cast[MutUntrackedOrigin]()
        self.slot.unsafe_write(_GlobalPoolSlot())
        self.slot[].init_lock()


def _init_global_pool_holder() -> _GlobalPoolHolder:
    return _GlobalPoolHolder()


@always_inline
def _get_global_slot() -> Pointer[_GlobalPoolSlot, MutUntrackedOrigin]:
    try:
        return _Global[
            "MOSTRA_GLOBAL_WS_POOL",
            _init_global_pool_holder,
        ].get_or_create_ptr()[].slot
    except e:
        abort(String("Failed to initialize global WorkStealingPool slot: ", e))


struct WorkStealingPool(Movable):
    """Multi-threaded Chase-Lev work-stealing execution pool.

    Supports both a process-wide lazy singleton (`WorkStealingPool.global_pool()`)
    and explicit scoped pool instances with deterministic thread teardown on
    destruction.
    """

    var _state: OwnedPointer[_PoolState]

    @staticmethod
    def global_pool() -> Pointer[WorkStealingPool, MutUntrackedOrigin]:
        """Return a pointer to the lazy process-wide `WorkStealingPool`.

        Returns:
            Mutable pointer to the global singleton pool.
        """
        var slot = _get_global_slot()
        var addr = slot[].pool_addr.load[ordering=Ordering.acquire]()
        if addr != 0:
            return Pointer[WorkStealingPool, MutUntrackedOrigin](
                unsafe_from_address=Int(addr)
            )
        slot[].lock.lock()
        addr = slot[].pool_addr.load[ordering=Ordering.relaxed]()
        if addr == 0:
            var a = alloc(Layout[WorkStealingPool].single())
            var p = a^.unsafe_leak().unsafe_origin_cast[MutUntrackedOrigin]()
            p.unsafe_write(
                init_with=lambda () -> WorkStealingPool: WorkStealingPool(0)
            )
            addr = Int64(Int(p))
            slot[].pool_addr.store[ordering=Ordering.release](addr)
        slot[].lock.unlock()
        return Pointer[WorkStealingPool, MutUntrackedOrigin](
            unsafe_from_address=Int(addr)
        )

    @staticmethod
    def shutdown_global_pool():
        """Shut down and join the global singleton pool if initialized.

        Resets the global pool slot so a subsequent `global_pool()` call will
        lazily construct a fresh `WorkStealingPool`. Useful for deterministic
        teardown before `mojo` JIT exit.
        """
        var slot = _get_global_slot()
        slot[].lock.lock()
        var addr = slot[].pool_addr.load[ordering=Ordering.acquire]()
        if addr != 0:
            slot[].pool_addr.store[ordering=Ordering.release](0)
            var p = Pointer[WorkStealingPool, MutUntrackedOrigin](
                unsafe_from_address=Int(addr)
            )
            p.unsafe_deinit_pointee()
            dealloc(
                ThinAllocation(unsafe_owned_ptr=p).unsafe_with_layout(
                    {length = 1}
                )
            )
        slot[].lock.unlock()

    def __init__(out self, num_workers: Int = 0):
        """Construct a pool and spawn dedicated OS worker threads.

        Args:
            num_workers: Number of dedicated background worker threads. When
                `<= 0`, reads `MOSTRA_NUM_THREADS` or falls back to
                `max(num_physical_cores(), 1)`.
        """
        var eff_workers = max(_resolve_worker_count(num_workers), 1)
        self._state = OwnedPointer(
            init_with=lambda () -> _PoolState: _PoolState(eff_workers)
        )
        var state_ptr = (
            self._state.ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        state_ptr[].init_sync()
        for i in range(eff_workers):
            state_ptr[].args.unsafe_offset(i).unsafe_write(
                _WorkerArg(pool_state=state_ptr, worker_id=i)
            )
            var arg_opaque = (
                state_ptr[].args.unsafe_offset(i)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            try:
                var th = OsThread.spawn(_worker_entry, arg_opaque)
                state_ptr[].threads.unsafe_offset(i).unsafe_write(th^)
                state_ptr[].spawned_workers += 1
            except e:
                abort(String("Failed to spawn WorkStealingPool worker: ", e))

    @always_inline
    def num_workers(self) -> Int:
        """Return the number of dedicated worker threads in this pool.

        Returns:
            Worker thread count (always `>= 1`).
        """
        return self._state[].num_workers

    @always_inline
    def _state_ptr(mut self) -> Pointer[_PoolState, MutUntrackedOrigin]:
        return (
            self._state.ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    @always_inline
    def _current_worker_id(
        self, state_ptr: Pointer[_PoolState, MutUntrackedOrigin]
    ) -> Int:
        var raw = state_ptr[].worker_tls_key[].get()
        if case .some(ptr) = raw:
            var arg_ptr = ptr.unsafe_bitcast[_WorkerArg]()
            if arg_ptr[].pool_state == state_ptr:
                return arg_ptr[].worker_id
        return -1

    def _help_until_zero(
        mut self,
        state_ptr: Pointer[_PoolState, MutUntrackedOrigin],
        wid: Int,
        mut rng: UInt64,
        mut remaining: Atomic[Int32],
    ):
        while remaining.load[ordering=Ordering.acquire]() > 0:
            var task = Optional[StackTask]()
            if wid >= 0:
                task = state_ptr[].deques.unsafe_offset(wid)[].pop()
            if not task:
                task = _steal_any(state_ptr, wid, rng)
            if not task:
                task = state_ptr[].injector.pop()

            if case .some(t) = task:
                t.fn_ptr(t.ctx)
            else:
                for _ in range(4):
                    cpu_relax()

    def fork_join[
        N: Int,
        branch_fn: def(Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](mut self, ctx: OpaquePointer[MutUntrackedOrigin]):
        """Execute `N` branches in parallel and block until all finish.

        Branch contexts and the join counter are allocated directly on the
        caller's stack with zero heap allocations. While waiting for stolen
        branches, the calling thread participates in a help-first work loop,
        guaranteeing deadlock-free arbitrary nesting.

        Parameters:
            N: Compile-time number of branches to execute.
            branch_fn: Thin branch function taking `(branch_idx, ctx)`.

        Args:
            ctx: Untracked context pointer forwarded to every branch.
        """
        comptime if N <= 0:
            return
        comptime if N == 1:
            branch_fn(0, ctx)
            return
        else:
            var state_ptr = self._state_ptr()
            _ = state_ptr[].active_calls.fetch_add[ordering=Ordering.relaxed](1)
            var wid = self._current_worker_id(state_ptr)
            var ext_arg = _WorkerArg(
                pool_state=state_ptr, worker_id=state_ptr[].num_workers
            )
            var prev_tls = Optional[OpaquePointer[MutUntrackedOrigin]](None)
            var claimed_ext = False
            if wid < 0:
                var exp: UInt8 = 0
                if state_ptr[].ext_owner.compare_exchange[
                    success_ordering=Ordering.acquire,
                    failure_ordering=Ordering.relaxed,
                ](exp, 1):
                    claimed_ext = True
                    wid = state_ptr[].num_workers
                    prev_tls = state_ptr[].worker_tls_key[].get()
                    state_ptr[].worker_tls_key[].set(
                        Pointer(to=ext_arg)
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUntrackedOrigin]()
                    )

            var ckey = state_ptr[].cancel_tls_key
            var captured_cancel = Optional[
                Pointer[CancelToken, ImmUntrackedOrigin]
            ](None)
            if case .some(raw_tok) = ckey[].get():
                captured_cancel = (
                    raw_tok.unsafe_bitcast[CancelToken]()
                    .unsafe_mut_cast[False]()
                    .unsafe_origin_cast[ImmUntrackedOrigin]()
                )

            var remaining = Atomic[Int32](Int32(N - 1))
            var rem_ptr = Pointer(to=remaining).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var branch_ctxs = Array[_ForkBranchCtx, N - 1](uninitialized=True)
            var ctxs_ptr = branch_ctxs.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()

            for i in range(N - 1):
                ctxs_ptr.unsafe_offset(i).unsafe_write(
                    _ForkBranchCtx(
                        branch_idx=i,
                        user_ctx=ctx,
                        remaining_ptr=rem_ptr,
                        cancel_tok=captured_cancel,
                        cancel_key=ckey,
                    )
                )

            if wid >= 0:
                var local_dq = state_ptr[].deques.unsafe_offset(wid)
                for i in range(N - 1):
                    var task = StackTask(
                        fn_ptr=_fork_branch_trampoline[branch_fn],
                        ctx=ctxs_ptr.unsafe_offset(i).unsafe_bitcast[
                            NoneType
                        ](),
                    )
                    if not local_dq[].push(task):
                        state_ptr[].injector.push(task)
            else:
                var tasks = Array[StackTask, N - 1](uninitialized=True)
                var tasks_ptr = tasks.unsafe_ptr()
                for i in range(N - 1):
                    tasks_ptr.unsafe_offset(i).unsafe_write(
                        StackTask(
                            fn_ptr=_fork_branch_trampoline[branch_fn],
                            ctx=ctxs_ptr.unsafe_offset(i).unsafe_bitcast[
                                NoneType
                            ](),
                        )
                    )
                state_ptr[].injector.push_many(
                    tasks_ptr.unsafe_mut_cast[False]().unsafe_origin_cast[
                        ImmUntrackedOrigin
                    ](),
                    N - 1,
                )
                keep(tasks)

            state_ptr[].parker.notify_all(N - 1)

            # Execute the final branch inline on the caller thread.
            branch_fn(N - 1, ctx)

            var rng = UInt64(wid + 2) * 0x9E3779B97F4A7C15
            if rng == 0:
                rng = 0x9E3779B97F4A7C15
            self._help_until_zero(state_ptr, wid, rng, remaining)
            keep(remaining)
            keep(branch_ctxs)
            if claimed_ext:
                state_ptr[].worker_tls_key[].set(prev_tls)
                keep(ext_arg)
                state_ptr[].ext_owner.store[ordering=Ordering.release](0)
            _ = state_ptr[].active_calls.fetch_sub[ordering=Ordering.release](1)

    def parallel_for[
        range_fn: def(Int, Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](
        mut self,
        total: Int,
        grain_size: Int,
        ctx: OpaquePointer[MutUntrackedOrigin],
        max_workers: Int = 0,
        cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]] = None,
        abort_on_cancel: Bool = True,
    ):
        """Execute `range_fn(start, end, ctx)` over `[0, total)` in parallel.

        When `max_workers <= 0`, uses recursive binary range-splitting down to
        `max(grain_size, 1)`. When `max_workers > 0`, dispatches up to
        `min(max_workers, num_workers)` workers pulling chunks dynamically from
        an atomic work cursor without wave barriers.

        Parameters:
            range_fn: Thin function taking `(start, end, ctx)`.

        Args:
            total: Exclusive upper bound of `[0, total)`.
            grain_size: Minimum chunk size per range invocation (clamped `>= 1`).
            ctx: Untracked context pointer forwarded to `range_fn`.
            max_workers: Maximum concurrent workers (`<= 0` means unbounded).
            cancel: Optional cooperative `CancelToken` pointer propagated via
                TLS and checked before splitting or pulling remaining chunks.
            abort_on_cancel: When `True` (default), skip remaining chunks once
                `cancel` or the active TLS token is cancelled. When `False`,
                still propagate the token via TLS while executing `[0, total)`
                completely.
        """
        if total <= 0:
            return
        var state_ptr = self._state_ptr()
        var ckey = state_ptr[].cancel_tls_key
        var prev_cancel_raw = ckey[].get()
        var tls_cancel = Optional[Pointer[CancelToken, ImmUntrackedOrigin]](
            None
        )
        if case .some(raw_tok) = prev_cancel_raw:
            tls_cancel = (
                raw_tok.unsafe_bitcast[CancelToken]()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUntrackedOrigin]()
            )
        if abort_on_cancel and _is_cancelled_pair(cancel, tls_cancel):
            return

        var eff_grain = max(grain_size, 1)
        var changed_cancel = Bool(cancel)
        if case .some(c_tok) = cancel:
            ckey[].set(
                c_tok.unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )

        if max_workers <= 0:
            if total <= eff_grain:
                range_fn(0, total, ctx)
            else:
                _ = state_ptr[].active_calls.fetch_add[
                    ordering=Ordering.relaxed
                ](1)
                var target_chunks = max(state_ptr[].num_workers * 8, 8)
                if total <= 256:
                    target_chunks = max(state_ptr[].num_workers, 4)
                elif total <= 4096:
                    target_chunks = max(state_ptr[].num_workers * 4, 8)
                var eff_split = max(
                    eff_grain, (total + target_chunks - 1) // target_chunks
                )
                var wid = self._current_worker_id(state_ptr)
                var ext_arg = _WorkerArg(
                    pool_state=state_ptr, worker_id=state_ptr[].num_workers
                )
                var prev_tls = Optional[OpaquePointer[MutUntrackedOrigin]](None)
                var claimed_ext = False
                if wid < 0:
                    var exp: UInt8 = 0
                    if state_ptr[].ext_owner.compare_exchange[
                        success_ordering=Ordering.acquire,
                        failure_ordering=Ordering.relaxed,
                    ](exp, 1):
                        claimed_ext = True
                        prev_tls = state_ptr[].worker_tls_key[].get()
                        state_ptr[].worker_tls_key[].set(
                            Pointer(to=ext_arg)
                            .unsafe_bitcast[NoneType]()
                            .unsafe_origin_cast[MutUntrackedOrigin]()
                        )

                var self_ptr = Pointer(to=self).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
                var env = _ParSplitEnv(
                    self_fn=_par_split_task,
                    range_fn=range_fn,
                    pool=self_ptr,
                    eff_grain=eff_grain,
                    eff_split=eff_split,
                    user_ctx=ctx,
                    cancel=cancel,
                    tls_cancel=tls_cancel,
                    abort_on_cancel=abort_on_cancel,
                )
                var env_ptr = (
                    Pointer(to=env)
                    .unsafe_mut_cast[False]()
                    .unsafe_origin_cast[ImmUntrackedOrigin]()
                )
                _par_split_run(env_ptr, 0, total)
                keep(env)
                if claimed_ext:
                    state_ptr[].worker_tls_key[].set(prev_tls)
                    keep(ext_arg)
                    state_ptr[].ext_owner.store[ordering=Ordering.release](0)
                _ = state_ptr[].active_calls.fetch_sub[
                    ordering=Ordering.release
                ](1)
            if changed_cancel:
                ckey[].set(prev_cancel_raw)
            return

        var num_chunks = (total + eff_grain - 1) // eff_grain
        if max_workers == 1 or num_chunks <= 1:
            var idx = 0
            while idx < num_chunks:
                if abort_on_cancel and _is_cancelled_pair(cancel, tls_cancel):
                    break
                var s = idx * eff_grain
                var e = min(s + eff_grain, total)
                range_fn(s, e, ctx)
                idx += 1
            if changed_cancel:
                ckey[].set(prev_cancel_raw)
            return

        var active = min(max_workers, min(state_ptr[].num_workers, num_chunks))
        if active <= 1:
            var idx = 0
            while idx < num_chunks:
                if abort_on_cancel and _is_cancelled_pair(cancel, tls_cancel):
                    break
                var s = idx * eff_grain
                var e = min(s + eff_grain, total)
                range_fn(s, e, ctx)
                idx += 1
            if changed_cancel:
                ckey[].set(prev_cancel_raw)
            return

        _ = state_ptr[].active_calls.fetch_add[ordering=Ordering.relaxed](1)
        var ext_arg = _WorkerArg(
            pool_state=state_ptr, worker_id=state_ptr[].num_workers
        )
        var prev_tls = Optional[OpaquePointer[MutUntrackedOrigin]](None)
        var claimed_ext = False
        var wid = self._current_worker_id(state_ptr)
        if wid < 0:
            var exp: UInt8 = 0
            if state_ptr[].ext_owner.compare_exchange[
                success_ordering=Ordering.acquire,
                failure_ordering=Ordering.relaxed,
            ](exp, 1):
                claimed_ext = True
                wid = state_ptr[].num_workers
                prev_tls = state_ptr[].worker_tls_key[].get()
                state_ptr[].worker_tls_key[].set(
                    Pointer(to=ext_arg)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )

        var next_chunk = Atomic[Int64](0)
        var remaining = Atomic[Int32](Int32(active - 1))
        var next_ptr = Pointer(to=next_chunk).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var rem_ptr = Pointer(to=remaining).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var shared = _PullSharedCtx(
            next_chunk=next_ptr,
            remaining=rem_ptr,
            total=total,
            eff_grain=eff_grain,
            num_chunks=num_chunks,
            user_ctx=ctx,
            cancel=cancel,
            tls_cancel=tls_cancel,
            abort_on_cancel=abort_on_cancel,
        )
        var shared_opaque = (
            Pointer(to=shared)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var worker_task = StackTask(
            fn_ptr=_pull_worker_trampoline[range_fn],
            ctx=shared_opaque,
        )

        if wid >= 0:
            var local_dq = state_ptr[].deques.unsafe_offset(wid)
            for _ in range(active - 1):
                if not local_dq[].push(worker_task):
                    state_ptr[].injector.push(worker_task)
        else:
            state_ptr[].injector.push_copies(worker_task, active - 1)

        state_ptr[].parker.notify_all(active - 1)

        _run_pull_loop[range_fn](
            next_ptr,
            total,
            eff_grain,
            num_chunks,
            ctx,
            cancel,
            tls_cancel,
            abort_on_cancel,
        )

        var rng = UInt64(wid + 2) * 0x9E3779B97F4A7C15
        if rng == 0:
            rng = 0x9E3779B97F4A7C15
        self._help_until_zero(state_ptr, wid, rng, remaining)
        keep(remaining)
        keep(next_chunk)
        keep(shared)
        if claimed_ext:
            state_ptr[].worker_tls_key[].set(prev_tls)
            keep(ext_arg)
            state_ptr[].ext_owner.store[ordering=Ordering.release](0)
        _ = state_ptr[].active_calls.fetch_sub[ordering=Ordering.release](1)
        if changed_cancel:
            ckey[].set(prev_cancel_raw)
