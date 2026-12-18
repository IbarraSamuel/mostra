"""Low-level POSIX/OS synchronization, thread, TLS, and parker primitives.

Provides pure-Mojo wrappers over `pthread` mutexes, condition variables,
threads, thread-local storage keys, CPU relax/yield hints, and a race-free
mutex-guarded parker (with optional Linux futex helpers) using `std.ffi`.
"""

from std.atomic import Atomic, Ordering, fence
from std.ffi import c_int, c_long, external_call
from std.math import max, min
from std.memory import OpaquePointer
from std.sys.info import CompilationTarget, is_64bit
from std.sys.intrinsics import llvm_intrinsic

comptime _PTHREAD_KEY_DTYPE = (
    DType.uint64 if CompilationTarget.is_macos() else DType.uint32
)
comptime _PthreadKeyT = Scalar[_PTHREAD_KEY_DTYPE]

comptime _FUTEX_WAIT_PRIVATE: c_int = 128
comptime _FUTEX_WAKE_PRIVATE: c_int = 129
comptime _SYS_FUTEX_X86_64: c_long = 202
comptime _SYS_FUTEX_AARCH64: c_long = 98


@always_inline
def cpu_relax():
    """Emit a lightweight hardware spin-wait hint for tight polling loops.

    Uses `llvm.x86.sse2.pause` on x86 and `llvm.aarch64.hint(1)` (`YIELD`) on
    64-bit ARM.
    """
    comptime if CompilationTarget.is_x86():
        llvm_intrinsic["llvm.x86.sse2.pause", NoneType]()
    elif CompilationTarget.is_arm() and is_64bit():
        llvm_intrinsic["llvm.aarch64.hint", NoneType](Int32(1))


@always_inline
def os_yield():
    """Yield the current OS thread's remaining time slice via `sched_yield`."""
    _ = external_call["sched_yield", c_int]()


struct OsMutex(Movable):
    """OS mutual exclusion lock backed by a 64-byte aligned `pthread_mutex_t`."""

    var _storage: Array[Int64, 8]
    var _initialized: Bool

    def __init__(out self):
        """Allocate storage and initialize the underlying `pthread_mutex_t`."""
        self._storage = Array[Int64, 8](fill=0)
        self._initialized = False
        self.init()

    def __init__(out self, *, deferred: Bool):
        """Construct mutex storage with optional deferred `pthread_mutex_init`.

        Args:
            deferred: When `True`, defers `pthread_mutex_init` until `init()` is
                called at the mutex's final stable memory address.
        """
        self._storage = Array[Int64, 8](fill=0)
        self._initialized = False
        if not deferred:
            self.init()

    def __init__(out self, *, deinit move: Self):
        """Move an uncontended mutex handle.

        Args:
            move: Source mutex to transfer ownership from.
        """
        self._storage = move._storage.copy()
        self._initialized = move._initialized

    def __deinit__(deinit self):
        """Destroy the mutex if it is still initialized."""
        if self._initialized:
            var ptr = (
                self._storage.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _ = external_call["pthread_mutex_destroy", c_int](ptr)

    @always_inline
    def _ptr(mut self) -> OpaquePointer[MutUntrackedOrigin]:
        return (
            self._storage.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    def init(mut self):
        """Initialize the underlying `pthread_mutex_t` if not already active."""
        if self._initialized:
            return
        var null_attr = Optional[OpaquePointer[MutUntrackedOrigin]]()
        _ = external_call["pthread_mutex_init", c_int](self._ptr(), null_attr)
        self._initialized = True

    @always_inline
    def lock(mut self):
        """Acquire the mutex, blocking until it becomes available."""
        _ = external_call["pthread_mutex_lock", c_int](self._ptr())

    @always_inline
    def unlock(mut self):
        """Release the mutex held by the calling thread."""
        _ = external_call["pthread_mutex_unlock", c_int](self._ptr())

    def destroy(mut self):
        """Destroy the underlying `pthread_mutex_t` if initialized."""
        if self._initialized:
            _ = external_call["pthread_mutex_destroy", c_int](self._ptr())
            self._initialized = False


struct OsCondVar(Movable):
    """OS condition variable backed by a 64-byte aligned `pthread_cond_t`."""

    var _storage: Array[Int64, 8]
    var _initialized: Bool

    def __init__(out self):
        """Allocate storage and initialize the underlying `pthread_cond_t`."""
        self._storage = Array[Int64, 8](fill=0)
        self._initialized = False
        self.init()

    def __init__(out self, *, deferred: Bool):
        """Construct condvar storage with optional deferred `pthread_cond_init`.

        Args:
            deferred: When `True`, defers `pthread_cond_init` until `init()` is
                called at the condition variable's final stable memory address.
        """
        self._storage = Array[Int64, 8](fill=0)
        self._initialized = False
        if not deferred:
            self.init()

    def __init__(out self, *, deinit move: Self):
        """Move an unwaited condition variable handle.

        Args:
            move: Source condition variable to transfer ownership from.
        """
        self._storage = move._storage.copy()
        self._initialized = move._initialized

    def __deinit__(deinit self):
        """Destroy the condition variable if it is still initialized."""
        if self._initialized:
            var ptr = (
                self._storage.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _ = external_call["pthread_cond_destroy", c_int](ptr)

    @always_inline
    def _ptr(mut self) -> OpaquePointer[MutUntrackedOrigin]:
        return (
            self._storage.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    def init(mut self):
        """Initialize the underlying `pthread_cond_t` if not already active."""
        if self._initialized:
            return
        var null_attr = Optional[OpaquePointer[MutUntrackedOrigin]]()
        _ = external_call["pthread_cond_init", c_int](self._ptr(), null_attr)
        self._initialized = True

    @always_inline
    def wait(mut self, mut mtx: OsMutex):
        """Atomically release `mtx` and block until signalled or spuriously woken.

        Args:
            mtx: Locked mutex protecting the wait predicate.
        """
        _ = external_call["pthread_cond_wait", c_int](self._ptr(), mtx._ptr())

    @always_inline
    def signal(mut self):
        """Wake at least one thread currently blocked on this condition variable.
        """
        _ = external_call["pthread_cond_signal", c_int](self._ptr())

    @always_inline
    def broadcast(mut self):
        """Wake all threads currently blocked on this condition variable."""
        _ = external_call["pthread_cond_broadcast", c_int](self._ptr())

    def destroy(mut self):
        """Destroy the underlying `pthread_cond_t` if initialized."""
        if self._initialized:
            _ = external_call["pthread_cond_destroy", c_int](self._ptr())
            self._initialized = False


struct OsThread(Movable):
    """Owned handle to an OS thread spawned via `pthread_create`."""

    var _handle: Optional[OpaquePointer[MutUntrackedOrigin]]

    def __init__(
        out self, handle: Optional[OpaquePointer[MutUntrackedOrigin]] = None
    ):
        """Construct a thread handle wrapper.

        Args:
            handle: Optional underlying `pthread_t` value.
        """
        self._handle = handle

    def __init__(out self, *, deinit move: Self):
        """Move ownership of the thread handle without detaching.

        Args:
            move: Source thread handle to consume.
        """
        self._handle = move._handle

    def __deinit__(deinit self):
        """Detach the thread if it was never explicitly joined."""
        if case .some(tid) = self._handle:
            _ = external_call["pthread_detach", c_int](tid)

    @staticmethod
    def spawn(
        entry: def(OpaquePointer[MutUntrackedOrigin]) thin abi("C") -> Optional[
            OpaquePointer[MutUntrackedOrigin]
        ],
        arg: OpaquePointer[MutUntrackedOrigin],
    ) raises -> OsThread:
        """Spawn a new OS thread running `entry(arg)`.

        Args:
            entry: C-ABI entrypoint function pointer.
            arg: Untracked context pointer passed to `entry`.

        Returns:
            An owned `OsThread` handle that must be joined before exit.

        Raises:
            Error: If `pthread_create` returns a non-zero error code.
        """
        var tid = Optional[OpaquePointer[MutUntrackedOrigin]]()
        var null_attr = Optional[OpaquePointer[MutUntrackedOrigin]]()
        var rc = external_call["pthread_create", c_int](
            Pointer(to=tid), null_attr, entry, arg
        )
        if rc != 0:
            raise Error(String("pthread_create failed with code ", rc))
        return OsThread(tid)

    def join(deinit self):
        """Block until the thread terminates and reclaim its resources."""
        if case .some(tid) = self._handle:
            var retval = Optional[OpaquePointer[MutUntrackedOrigin]]()
            _ = external_call["pthread_join", c_int](tid, Pointer(to=retval))


struct OsTlsKey(Movable):
    """POSIX thread-local storage key (`pthread_key_t`)."""

    var _key: _PthreadKeyT
    var _initialized: Bool
    var _delete_on_deinit: Bool

    def __init__(out self, delete_on_deinit: Bool = True):
        """Allocate a new process-wide thread-local storage key.

        Args:
            delete_on_deinit: Whether `__deinit__` should call
                `pthread_key_delete`. Set `False` for process-wide `_Global`
                keys so arbitrary static-destruction order at exit cannot race
                with exiting worker threads.
        """
        self._key = 0
        self._initialized = False
        self._delete_on_deinit = delete_on_deinit
        var null_dtor = Optional[OpaquePointer[MutUntrackedOrigin]]()
        var rc = external_call["pthread_key_create", c_int](
            Pointer(to=self._key), null_dtor
        )
        if rc == 0:
            self._initialized = True

    def __init__(out self, *, deinit move: Self):
        """Transfer ownership of the TLS key.

        Args:
            move: Source TLS key wrapper.
        """
        self._key = move._key
        self._initialized = move._initialized
        self._delete_on_deinit = move._delete_on_deinit

    def __deinit__(deinit self):
        """Delete the TLS key if active and `delete_on_deinit` is enabled."""
        if self._initialized and self._delete_on_deinit:
            _ = external_call["pthread_key_delete", c_int](self._key)

    @always_inline
    def get(self) -> Optional[OpaquePointer[MutUntrackedOrigin]]:
        """Read the calling thread's pointer value for this TLS key.

        Returns:
            The stored pointer, or `None` if unset in this thread.
        """
        if not self._initialized:
            return None
        return external_call[
            "pthread_getspecific",
            Optional[OpaquePointer[MutUntrackedOrigin]],
        ](self._key)

    @always_inline
    def set(self, val: Optional[OpaquePointer[MutUntrackedOrigin]]):
        """Store a pointer value in this TLS key for the calling thread.

        Args:
            val: Pointer value to associate with the current thread, or `None`.
        """
        if not self._initialized:
            return
        _ = external_call["pthread_setspecific", c_int](self._key, val)

    def destroy(mut self):
        """Delete the underlying `pthread_key_t` if initialized."""
        if self._initialized:
            _ = external_call["pthread_key_delete", c_int](self._key)
            self._initialized = False


struct OsParker:
    """Thread parker preventing lost and spurious wakeups across platforms.

    Uses an `OsMutex`-guarded predicate loop (`while pending_work == 0 and not
    shutdown:`) around `OsCondVar.wait` with a `seq_cst` sleeper fast path so
    wake notifications when no workers are parked incur zero mutex locks.
    Also exposes Linux `futex` wait/wake primitives on Linux targets.
    """

    var _mtx: OsMutex
    var _cv: OsCondVar
    var _pending_work: Int64
    var _shutdown: Bool
    var _sleepers: Atomic[Int32]
    var _idle_spinning: Atomic[Int32]

    def __init__(out self):
        """Construct a new idle-thread parker."""
        self._mtx = OsMutex()
        self._cv = OsCondVar()
        self._pending_work = 0
        self._shutdown = False
        self._sleepers = Atomic[Int32](0)
        self._idle_spinning = Atomic[Int32](0)

    def __init__(out self, *, deferred: Bool):
        """Construct an idle-thread parker with optional deferred OS init.

        Args:
            deferred: When `True`, defers `pthread_mutex_init` and
                `pthread_cond_init` until `init()` is called in-place.
        """
        self._mtx = OsMutex(deferred=deferred)
        self._cv = OsCondVar(deferred=deferred)
        self._pending_work = 0
        self._shutdown = False
        self._sleepers = Atomic[Int32](0)
        self._idle_spinning = Atomic[Int32](0)

    def init(mut self):
        """Initialize the underlying mutex and condition variable in-place."""
        self._mtx.init()
        self._cv.init()

    def __deinit__(deinit self):
        """Release mutex and condition variable resources."""
        self._cv.destroy()
        self._mtx.destroy()

    @staticmethod
    @always_inline
    def futex_wait(
        addr: Pointer[Atomic[Int32], MutUntrackedOrigin], expected: Int32
    ):
        """Block on a 32-bit futex address if its value equals `expected`.

        Args:
            addr: Pointer to the 32-bit atomic word to wait on.
            expected: Expected value while sleeping.
        """
        comptime if CompilationTarget.is_linux():
            comptime sysno = (
                _SYS_FUTEX_X86_64 if CompilationTarget.is_x86() else _SYS_FUTEX_AARCH64
            )
            var null_ptr = Optional[OpaquePointer[MutUntrackedOrigin]]()
            _ = external_call["syscall", c_long](
                sysno,
                addr.unsafe_bitcast[NoneType](),
                _FUTEX_WAIT_PRIVATE,
                c_int(expected),
                null_ptr,
                null_ptr,
                c_int(0),
            )

    @staticmethod
    @always_inline
    def futex_wake_one(addr: Pointer[Atomic[Int32], MutUntrackedOrigin]):
        """Wake at most one thread waiting on `addr` via Linux futex.

        Args:
            addr: Pointer to the 32-bit atomic word.
        """
        comptime if CompilationTarget.is_linux():
            comptime sysno = (
                _SYS_FUTEX_X86_64 if CompilationTarget.is_x86() else _SYS_FUTEX_AARCH64
            )
            var null_ptr = Optional[OpaquePointer[MutUntrackedOrigin]]()
            _ = external_call["syscall", c_long](
                sysno,
                addr.unsafe_bitcast[NoneType](),
                _FUTEX_WAKE_PRIVATE,
                c_int(1),
                null_ptr,
                null_ptr,
                c_int(0),
            )

    @staticmethod
    @always_inline
    def futex_wake_all(addr: Pointer[Atomic[Int32], MutUntrackedOrigin]):
        """Wake all threads waiting on `addr` via Linux futex.

        Args:
            addr: Pointer to the 32-bit atomic word.
        """
        comptime if CompilationTarget.is_linux():
            comptime sysno = (
                _SYS_FUTEX_X86_64 if CompilationTarget.is_x86() else _SYS_FUTEX_AARCH64
            )
            var null_ptr = Optional[OpaquePointer[MutUntrackedOrigin]]()
            _ = external_call["syscall", c_long](
                sysno,
                addr.unsafe_bitcast[NoneType](),
                _FUTEX_WAKE_PRIVATE,
                c_int(0x7FFFFFFF),
                null_ptr,
                null_ptr,
                c_int(0),
            )

    def park_initial[
        has_work_fn: def(OpaquePointer[MutUntrackedOrigin]) thin -> Bool,
    ](mut self, ctx: OpaquePointer[MutUntrackedOrigin]):
        """Park a newly spawned worker until work arrives or shutdown begins.

        Does not decrement the idle-spinning counter on entry (since new
        workers start uncounted) and increments it upon waking.

        Parameters:
            has_work_fn: Predicate invoked after registering as a sleeper.

        Args:
            ctx: Context pointer passed to `has_work_fn`.
        """
        self._mtx.lock()
        _ = self._sleepers.fetch_add[ordering=Ordering.sequential](1)
        fence[Ordering.sequential]()
        if has_work_fn(ctx) or self._shutdown:
            _ = self._sleepers.fetch_sub[ordering=Ordering.sequential](1)
            self._mtx.unlock()
            self.enter_idle()
            return
        while self._pending_work == 0 and not self._shutdown:
            self._cv.wait(self._mtx)
        if self._pending_work > 0:
            self._pending_work -= 1
        _ = self._sleepers.fetch_sub[ordering=Ordering.sequential](1)
        self._mtx.unlock()
        self.enter_idle()

    @always_inline
    def enter_idle(mut self):
        """Mark the calling worker as idle-spinning before polling for work."""
        _ = self._idle_spinning.fetch_add[ordering=Ordering.sequential](1)
        fence[Ordering.sequential]()

    @always_inline
    def leave_idle(mut self):
        """Mark the calling worker as busy (no longer idle-spinning)."""
        _ = self._idle_spinning.fetch_sub[ordering=Ordering.sequential](1)

    def mark_inactive(mut self):
        """Decrement the idle-spinning worker count on worker thread exit."""
        _ = self._idle_spinning.fetch_sub[ordering=Ordering.relaxed](1)

    def park[
        has_work_fn: def(OpaquePointer[MutUntrackedOrigin]) thin -> Bool,
    ](mut self, ctx: OpaquePointer[MutUntrackedOrigin]):
        """Park the calling worker until work is available or shutdown begins.

        Parameters:
            has_work_fn: Predicate invoked after registering as a sleeper to
                prevent lost wakeups between queue checks and sleeping.

        Args:
            ctx: Context pointer passed to `has_work_fn`.
        """
        self.leave_idle()
        self._mtx.lock()
        _ = self._sleepers.fetch_add[ordering=Ordering.sequential](1)
        fence[Ordering.sequential]()
        if has_work_fn(ctx) or self._shutdown:
            _ = self._sleepers.fetch_sub[ordering=Ordering.sequential](1)
            self._mtx.unlock()
            self.enter_idle()
            return
        while self._pending_work == 0 and not self._shutdown:
            self._cv.wait(self._mtx)
        if self._pending_work > 0:
            self._pending_work -= 1
        _ = self._sleepers.fetch_sub[ordering=Ordering.sequential](1)
        self._mtx.unlock()
        self.enter_idle()

    @always_inline
    def notify_one(mut self):
        """Wake one parked worker if no idle workers are currently spinning."""
        fence[Ordering.sequential]()
        if self._idle_spinning.load[ordering=Ordering.relaxed]() >= 1:
            return
        if self._sleepers.load[ordering=Ordering.relaxed]() == 0:
            return
        self._mtx.lock()
        var awake = Int(self._idle_spinning.load[ordering=Ordering.relaxed]())
        var sleepers = Int(self._sleepers.load[ordering=Ordering.relaxed]())
        var pending = Int(self._pending_work)
        if awake < 1 and sleepers > pending:
            self._pending_work += 1
            self._cv.signal()
        self._mtx.unlock()

    @always_inline
    def notify_all(mut self, count: Int = 1):
        """Ensure up to `count` idle or waking workers, waking sleepers as needed.

        Args:
            count: Desired number of concurrent helper workers.
        """
        fence[Ordering.sequential]()
        var eff_count = max(count, 1)
        var awake = Int(self._idle_spinning.load[ordering=Ordering.relaxed]())
        if awake >= eff_count:
            return
        if self._sleepers.load[ordering=Ordering.relaxed]() == 0:
            return
        self._mtx.lock()
        var cur_awake = Int(
            self._idle_spinning.load[ordering=Ordering.relaxed]()
        )
        var cur_sleepers = Int(self._sleepers.load[ordering=Ordering.relaxed]())
        var cur_pending = Int(self._pending_work)
        var effective_awake = cur_awake + cur_pending
        var needed = eff_count - effective_awake
        var unsignaled = cur_sleepers - cur_pending
        if needed > 0 and unsignaled > 0:
            var wake = min(needed, unsignaled)
            self._pending_work += Int64(wake)
            for _ in range(wake):
                self._cv.signal()
        self._mtx.unlock()

    def shutdown(mut self):
        """Signal shutdown and wake all parked worker threads."""
        self._mtx.lock()
        self._shutdown = True
        self._cv.broadcast()
        self._mtx.unlock()

    @always_inline
    def is_shutdown(self) -> Bool:
        """Return whether shutdown has been signalled.

        Returns:
            `True` if `shutdown()` has been called.
        """
        return self._shutdown
