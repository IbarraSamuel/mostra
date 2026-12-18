"""Unit, concurrency, and stress tests for the Chase-Lev work-stealing runtime
and OS synchronization primitives.
"""

from mostra._internal.os_sync import (
    OsCondVar,
    OsMutex,
    OsThread,
    OsTlsKey,
    cpu_relax,
    os_yield,
)
from mostra._internal.work_stealing import (
    CancelToken,
    StackTask,
    WorkStealingPool,
    _WorkStealingDeque,
    current_cancel_token,
    pop_cancel_token,
    push_cancel_token,
)
from std.atomic import Atomic, Ordering
from std.benchmark import keep
from std.collections import MutSpan, Span
from std.memory import Allocation, Layout, OpaquePointer, alloc, dealloc
from std.os.env import setenv
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)
from std.time import perf_counter_ns, sleep

from mostra.executors import BoundedExecutor, WorkStealingExecutor
from mostra.pipeline import ComposableStage
from mostra.pipeline.combinators import map_stage
from mostra.pipeline.fallible import ComposableFallibleStage
from mostra.pipeline.span_par import ScaleSimd, par_span


def _noop_task(ctx: OpaquePointer[MutUntrackedOrigin]):
    _ = ctx


def _record_slot_task(ctx: OpaquePointer[MutUntrackedOrigin]):
    var slot_ptr = ctx.unsafe_bitcast[Atomic[Int64]]()
    _ = slot_ptr[].fetch_add[ordering=Ordering.relaxed](1)


struct _DequeFuzzCtx:
    var dq: _WorkStealingDeque
    var counts: Allocation[Atomic[Int64]]
    var done: Atomic[UInt8]
    var total_items: Int

    def __init__(out self, total_items: Int):
        self.dq = _WorkStealingDeque()
        self.counts = alloc(Layout[Atomic[Int64]](length=total_items))
        var ptr = self.counts.unsafe_ptr()
        for i in range(total_items):
            ptr.unsafe_offset(i).unsafe_write(Atomic[Int64](0))
        self.done = Atomic[UInt8](0)
        self.total_items = total_items

    def __deinit__(deinit self):
        dealloc(self.counts^)


def _thief_entry(
    raw_ctx: OpaquePointer[MutUntrackedOrigin],
) abi("C") -> Optional[OpaquePointer[MutUntrackedOrigin]]:
    var fctx = raw_ctx.unsafe_bitcast[_DequeFuzzCtx]()
    while True:
        var stolen = fctx[].dq.steal()
        if case .some(t) = stolen:
            t.fn_ptr(t.ctx)
            continue
        if fctx[].done.load[ordering=Ordering.acquire]() != 0:
            # Drain any last visible item after producer sets done.
            var last = fctx[].dq.steal()
            if case .some(t) = last:
                t.fn_ptr(t.ctx)
                continue
            break
        cpu_relax()
    return None


def test_os_sync_primitives() raises:
    cpu_relax()
    os_yield()

    var mtx = OsMutex()
    var cv = OsCondVar()
    mtx.lock()
    cv.signal()
    cv.broadcast()
    mtx.unlock()
    cv.destroy()
    mtx.destroy()

    var key = OsTlsKey()
    assert_false(Bool(key.get()))
    var dummy = 123
    var ptr = (
        Pointer(to=dummy)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    key.set(ptr)
    assert_true(Bool(key.get()))
    key.set(None)
    assert_false(Bool(key.get()))
    keep(dummy)
    key.destroy()


def test_chase_lev_deque_sequential_and_capacity() raises:
    var dq = _WorkStealingDeque()
    assert_false(dq.pop())
    assert_false(dq.steal())

    var slots = Array[Int64, 1025](fill=0)
    var base = slots.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    # Capacity is 1024 with 1 reserved sentinel slot -> max 1023 items.
    for i in range(1023):
        var t = StackTask(
            fn_ptr=_noop_task,
            ctx=base.unsafe_offset(i).unsafe_bitcast[NoneType](),
        )
        assert_true(dq.push(t))

    var extra = StackTask(
        fn_ptr=_noop_task,
        ctx=base.unsafe_offset(1023).unsafe_bitcast[NoneType](),
    )
    assert_false(dq.push(extra))

    # Thief steals FIFO from top (index 0, 1).
    var s0 = dq.steal()
    assert_true(Bool(s0))
    assert_equal(Int(s0.value().ctx), Int(base.unsafe_offset(0)))

    var s1 = dq.steal()
    assert_true(Bool(s1))
    assert_equal(Int(s1.value().ctx), Int(base.unsafe_offset(1)))

    # Owner pops LIFO from bottom (index 1022, ...).
    var p0 = dq.pop()
    assert_true(Bool(p0))
    assert_equal(Int(p0.value().ctx), Int(base.unsafe_offset(1022)))

    # Drain remaining 1020 items.
    var drained = 0
    while True:
        var item = dq.pop()
        if not item:
            break
        drained += 1
    assert_equal(drained, 1020)
    assert_false(dq.pop())
    assert_false(dq.steal())
    keep(slots)


def test_chase_lev_deque_concurrent_fuzz() raises:
    comptime TOTAL_ITEMS = 20000
    comptime NUM_THIEVES = 3

    for _round in range(3):
        var fctx = _DequeFuzzCtx(TOTAL_ITEMS)
        var fctx_ptr = (
            Pointer(to=fctx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

        var thieves = List[OsThread]()
        for _ in range(NUM_THIEVES):
            thieves.append(OsThread.spawn(_thief_entry, fctx_ptr))

        var counts_ptr = fctx.counts.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        for i in range(TOTAL_ITEMS):
            var t = StackTask(
                fn_ptr=_record_slot_task,
                ctx=counts_ptr.unsafe_offset(i).unsafe_bitcast[NoneType](),
            )
            if not fctx.dq.push(t):
                # Deque full: owner pops and executes inline to make room.
                if case .some(popped) = fctx.dq.pop():
                    popped.fn_ptr(popped.ctx)
                while not fctx.dq.push(t):
                    if case .some(popped) = fctx.dq.pop():
                        popped.fn_ptr(popped.ctx)
                    else:
                        cpu_relax()
            if (i & 7) == 0:
                if case .some(popped) = fctx.dq.pop():
                    popped.fn_ptr(popped.ctx)

        # Owner drains remaining tasks in its deque.
        while True:
            var popped = fctx.dq.pop()
            if case .some(t) = popped:
                t.fn_ptr(t.ctx)
            else:
                break

        fctx.done.store[ordering=Ordering.release](1)
        for _ in range(NUM_THIEVES):
            thieves.pop().join()

        # Verify every single task ran exactly once (zero duplicates, zero losses).
        for i in range(TOTAL_ITEMS):
            assert_equal(
                Int(fctx.counts.unsafe_ptr().unsafe_offset(i)[].load()), 1
            )


def _rapid_fork_branch(
    branch_idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var arr = raw_ctx.unsafe_bitcast[Int64]()
    arr.unsafe_offset(branch_idx)[] = Int64(branch_idx + 1)


def test_rapid_100k_fork_join() raises:
    var pool = WorkStealingPool.global_pool()
    var total_sum: Int64 = 0
    for _iter in range(100_000):
        var outputs = Array[Int64, 4](fill=0)
        var ctx = (
            outputs.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        pool[].fork_join[4, _rapid_fork_branch](ctx)
        keep(outputs)
        total_sum += outputs[0] + outputs[1] + outputs[2] + outputs[3]
    # Each iteration yields 1 + 2 + 3 + 4 = 10.
    assert_equal(total_sum, Int64(1_000_000))


struct _NestCtx:
    var pool: Pointer[WorkStealingPool, MutUntrackedOrigin]
    var acc: Atomic[Int64]

    def __init__(
        out self, pool: Pointer[WorkStealingPool, MutUntrackedOrigin]
    ):
        self.pool = pool
        self.acc = Atomic[Int64](0)


def _nest_l4_branch(
    branch_idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var nctx = raw_ctx.unsafe_bitcast[_NestCtx]()
    _ = nctx[].acc.fetch_add[ordering=Ordering.relaxed](Int64(branch_idx + 1))


def _nest_l3_range(
    start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var nctx = raw_ctx.unsafe_bitcast[_NestCtx]()
    for _ in range(start, end):
        # Level 4: fork_join[2] inside parallel_for leaf
        nctx[].pool[].fork_join[2, _nest_l4_branch](raw_ctx)


def _nest_l2_branch(
    branch_idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var nctx = raw_ctx.unsafe_bitcast[_NestCtx]()
    _ = branch_idx
    # Level 3: parallel_for inside nested fork_join
    nctx[].pool[].parallel_for[_nest_l3_range](8, 2, raw_ctx)


def _nest_l1_branch(
    branch_idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var nctx = raw_ctx.unsafe_bitcast[_NestCtx]()
    _ = branch_idx
    # Level 2: fork_join[3] inside outer fork_join
    nctx[].pool[].fork_join[3, _nest_l2_branch](raw_ctx)


def test_four_level_deep_nesting_no_deadlock() raises:
    for workers in [1, 2, 4]:
        var pool = WorkStealingPool(workers)
        var pool_ptr = Pointer(to=pool).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var nctx = _NestCtx(pool_ptr)
        var raw = (
            Pointer(to=nctx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        # Level 1 (4) * Level 2 (3) * Level 3 (8) * Level 4 (1 + 2 = 3) = 288
        pool.fork_join[4, _nest_l1_branch](raw)
        assert_equal(Int(nctx.acc.load()), 288)


struct _NoWaveBarrierCtx:
    var done: Atomic[Int64]
    var wave1_progress: Atomic[Int64]
    var straggler_saw_wave1: Atomic[Int64]

    def __init__(out self):
        self.done = Atomic[Int64](0)
        self.wave1_progress = Atomic[Int64](0)
        self.straggler_saw_wave1 = Atomic[Int64](0)


def _straggler_range(
    start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var ctx = raw_ctx.unsafe_bitcast[_NoWaveBarrierCtx]()
    for i in range(start, end):
        if i == 0:
            # Hold chunk 0 (wave 0) until at least one chunk past the first
            # 4-worker wave (i >= 4) completes. A wave barrier of size 4 would
            # prevent chunks 4..11 from starting until chunk 0 returns.
            var deadline = perf_counter_ns() + 2_000_000_000
            while perf_counter_ns() < deadline:
                if ctx[].wave1_progress.load[ordering=Ordering.acquire]() > 0:
                    ctx[].straggler_saw_wave1.store[ordering=Ordering.release](
                        1
                    )
                    break
                sleep(0.0005)
        elif i >= 4:
            _ = ctx[].wave1_progress.fetch_add[ordering=Ordering.release](1)
        _ = ctx[].done.fetch_add[ordering=Ordering.relaxed](1)


def test_parallel_for_max_workers_no_wave_barrier() raises:
    var pool = WorkStealingPool(4)
    var ctx = _NoWaveBarrierCtx()
    var raw = (
        Pointer(to=ctx)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    # 12 chunks of size 1 across 4 workers; chunk 0 waits until a chunk with
    # index >= 4 completes. Dynamic work-pulling allows other workers to pull
    # past wave 0 immediately without waiting on chunk 0.
    pool.parallel_for[_straggler_range](12, 1, raw, max_workers=4)

    assert_equal(Int(ctx.done.load()), 12)
    assert_equal(Int(ctx.straggler_saw_wave1.load()), 1)


def _sum_range(
    start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var out = raw_ctx.unsafe_bitcast[Atomic[Int64]]()
    var local_sum: Int64 = 0
    for i in range(start, end):
        local_sum += Int64(i)
    _ = out[].fetch_add[ordering=Ordering.relaxed](local_sum)


def test_parallel_for_binary_split_and_edge_cases() raises:
    var pool = WorkStealingPool.global_pool()

    var empty_sum = Atomic[Int64](0)
    pool[].parallel_for[_sum_range](
        0,
        1,
        Pointer(to=empty_sum)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    assert_equal(Int(empty_sum.load()), 0)

    var single_sum = Atomic[Int64](0)
    pool[].parallel_for[_sum_range](
        1,
        64,
        Pointer(to=single_sum)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    assert_equal(Int(single_sum.load()), 0)

    var large_sum = Atomic[Int64](0)
    pool[].parallel_for[_sum_range](
        10_000,
        37,
        Pointer(to=large_sum)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    assert_equal(Int(large_sum.load()), 49_995_000)


struct _CancelParCtx:
    var count: Atomic[Int64]
    var tok: Pointer[CancelToken, MutUntrackedOrigin]

    def __init__(
        out self, tok: Pointer[CancelToken, MutUntrackedOrigin]
    ):
        self.count = Atomic[Int64](0)
        self.tok = tok


def _cancel_after_few_range(
    start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var cctx = raw_ctx.unsafe_bitcast[_CancelParCtx]()
    _ = start
    _ = end
    var prev = Int(cctx[].count.fetch_add[ordering=Ordering.relaxed](1))
    if prev >= 5:
        cctx[].tok[].cancel()
    sleep(0.002)


def _deadline_range(
    start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    _ = start
    _ = end
    var count = raw_ctx.unsafe_bitcast[Atomic[Int64]]()
    _ = count[].fetch_add[ordering=Ordering.relaxed](1)
    sleep(0.005)


def _tls_check_branch(
    branch_idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var hits = raw_ctx.unsafe_bitcast[Atomic[Int64]]()
    _ = branch_idx
    if case .some(tok) = current_cancel_token():
        if not tok[].is_cancelled():
            _ = hits[].fetch_add[ordering=Ordering.relaxed](1)


def test_cancel_token_explicit_deadline_and_tls() raises:
    # 1. Explicit cancel() + reset() + parallel_for early abort
    var tok = CancelToken()
    assert_false(tok.is_cancelled())

    var pool = WorkStealingPool(2)
    var cctx = _CancelParCtx(
        Pointer(to=tok).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    pool.parallel_for[_cancel_after_few_range](
        1000,
        1,
        Pointer(to=cctx)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        max_workers=2,
        cancel=Pointer(to=tok)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin](),
    )
    assert_true(tok.is_cancelled())
    assert_true(Int(cctx.count.load()) < 1000)

    tok.reset()
    assert_false(tok.is_cancelled())

    # 2. Wall-clock deadline via with_deadline_ns()
    var deadline_tok = CancelToken.with_deadline_ns(
        UInt64(perf_counter_ns() + 20_000_000)
    )
    assert_false(deadline_tok.is_cancelled())
    var dl_count = Atomic[Int64](0)
    pool.parallel_for[_deadline_range](
        200,
        1,
        Pointer(to=dl_count)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        max_workers=2,
        cancel=Pointer(to=deadline_tok)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin](),
    )
    assert_true(deadline_tok.is_cancelled())
    assert_true(Int(dl_count.load()) < 200)

    # 3. TLS propagation across fork_join workers + clean pop restore
    assert_false(Bool(current_cancel_token()))
    var tls_tok = CancelToken()
    var tls_tok_ptr = (
        Pointer(to=tls_tok)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    var prev = push_cancel_token(tls_tok_ptr)
    assert_false(Bool(prev))
    assert_true(Bool(current_cancel_token()))

    var hits = Atomic[Int64](0)
    pool.fork_join[8, _tls_check_branch](
        Pointer(to=hits)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    assert_equal(Int(hits.load()), 8)

    pop_cancel_token(prev)
    keep(tls_tok)
    assert_false(Bool(current_cancel_token()))


def test_scoped_pool_repeated_teardown() raises:
    for i in range(15):
        var workers = (i % 4) + 1
        var pool = WorkStealingPool(workers)
        var acc = Atomic[Int64](0)
        pool.parallel_for[_sum_range](
            200,
            10,
            Pointer(to=acc)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        assert_equal(Int(acc.load()), 19_900)


def test_global_pool_shutdown_and_recreation() raises:
    var p1 = WorkStealingPool.global_pool()
    var out1 = Array[Int64, 4](fill=0)
    p1[].fork_join[4, _rapid_fork_branch](
        out1.unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    keep(out1)
    assert_equal(out1[0] + out1[1] + out1[2] + out1[3], Int64(10))

    WorkStealingPool.shutdown_global_pool()
    # Calling shutdown_global_pool() again while uninitialized is a safe no-op.
    WorkStealingPool.shutdown_global_pool()

    var p2 = WorkStealingPool.global_pool()
    var out2 = Array[Int64, 4](fill=0)
    p2[].fork_join[4, _rapid_fork_branch](
        out2.unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    keep(out2)
    assert_equal(out2[0] + out2[1] + out2[2] + out2[3], Int64(10))

    var acc = Atomic[Int64](0)
    p2[].parallel_for[_sum_range](
        100,
        10,
        Pointer(to=acc)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    assert_equal(Int(acc.load()), 4_950)
    WorkStealingPool.shutdown_global_pool()


struct _ExtSubmitCtx:
    var pool: Pointer[WorkStealingPool, MutUntrackedOrigin]
    var iters: Int
    var total_sum: Atomic[Int64]
    var errors: Atomic[Int64]

    def __init__(
        out self,
        pool: Pointer[WorkStealingPool, MutUntrackedOrigin],
        iters: Int,
    ):
        self.pool = pool
        self.iters = iters
        self.total_sum = Atomic[Int64](0)
        self.errors = Atomic[Int64](0)


struct _ExtInnerCtx:
    var pool: Pointer[WorkStealingPool, MutUntrackedOrigin]
    var acc: Atomic[Int64]

    def __init__(
        out self, pool: Pointer[WorkStealingPool, MutUntrackedOrigin]
    ):
        self.pool = pool
        self.acc = Atomic[Int64](0)


def _ext_inner_leaf(
    start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var ictx = raw_ctx.unsafe_bitcast[_ExtInnerCtx]()
    var local_sum: Int64 = 0
    for i in range(start, end):
        local_sum += Int64(i + 1)
    _ = ictx[].acc.fetch_add[ordering=Ordering.relaxed](local_sum)


def _ext_nested_branch(
    branch_idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var ictx = raw_ctx.unsafe_bitcast[_ExtInnerCtx]()
    if (branch_idx & 1) == 0:
        ictx[].pool[].parallel_for[_ext_inner_leaf](64, 4, raw_ctx)
    else:
        ictx[].pool[].parallel_for[_ext_inner_leaf](
            64, 4, raw_ctx, max_workers=2
        )


def _ext_submitter_entry(
    raw_ctx: OpaquePointer[MutUntrackedOrigin],
) abi("C") -> Optional[OpaquePointer[MutUntrackedOrigin]]:
    var sctx = raw_ctx.unsafe_bitcast[_ExtSubmitCtx]()
    var pool = sctx[].pool
    for _ in range(sctx[].iters):
        var ictx = _ExtInnerCtx(pool)
        var raw_ictx = (
            Pointer(to=ictx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        pool[].fork_join[4, _ext_nested_branch](raw_ictx)
        var got = ictx.acc.load()
        if got != 8320:
            _ = sctx[].errors.fetch_add(1)
        _ = sctx[].total_sum.fetch_add(got)
        keep(ictx)
    return None


def test_concurrent_external_submitters_nested_fork_and_parallel_for() raises:
    _ = setenv("MOSTRA_NUM_THREADS", "4", overwrite=True)
    var pool = WorkStealingPool(0)
    assert_equal(pool.num_workers(), 4)
    var pool_ptr = Pointer(to=pool).unsafe_origin_cast[MutUntrackedOrigin]()

    comptime NUM_EXT = 4
    comptime ITERS = 100
    var ctxs = List[_ExtSubmitCtx](capacity=NUM_EXT)
    for _ in range(NUM_EXT):
        ctxs.append(_ExtSubmitCtx(pool_ptr, ITERS))

    var threads = List[OsThread]()
    for t in range(NUM_EXT):
        threads.append(
            OsThread.spawn(
                _ext_submitter_entry,
                Pointer(to=ctxs[t])
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin](),
            )
        )
    for _ in range(NUM_EXT):
        threads.pop().join()
    keep(pool)

    var grand_sum: Int64 = 0
    var total_errors: Int64 = 0
    for t in range(NUM_EXT):
        grand_sum += ctxs[t].total_sum.load()
        total_errors += ctxs[t].errors.load()
    assert_equal(total_errors, 0)
    assert_equal(grand_sum, Int64(NUM_EXT * ITERS * 8320))


def _rapid_cycle_branch(
    branch_idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var ictx = raw_ctx.unsafe_bitcast[_ExtInnerCtx]()
    _ = branch_idx
    ictx[].pool[].parallel_for[_ext_inner_leaf](32, 2, raw_ctx)


def test_100_rapid_pool_create_stress_destroy() raises:
    for _ in range(100):
        var pool = WorkStealingPool(4)
        var pool_ptr = Pointer(to=pool).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var ictx = _ExtInnerCtx(pool_ptr)
        var raw_ictx = (
            Pointer(to=ictx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        pool.fork_join[4, _rapid_cycle_branch](raw_ictx)
        assert_equal(Int(ictx.acc.load()), 2112)
        keep(ictx)
        keep(pool)


def _huge_fork_branch(
    branch_idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var acc = raw_ctx.unsafe_bitcast[Atomic[Int64]]()
    _ = acc[].fetch_add[ordering=Ordering.relaxed](Int64(branch_idx + 1))


def test_deque_overflow_fallback_to_injector() raises:
    var pool = WorkStealingPool(4)
    var acc = Atomic[Int64](0)
    pool.fork_join[1100, _huge_fork_branch](
        Pointer(to=acc)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    assert_equal(acc.load(), Int64(1100 * 1101 // 2))

    var acc2 = Atomic[Int64](0)
    pool.parallel_for[_sum_range](
        50_000,
        1,
        Pointer(to=acc2)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    assert_equal(acc2.load(), Int64(50_000 * 49_999 // 2))
    keep(pool)


comptime _SAFE_BOX_MAGIC: Int = 0xCAFE1234


struct _SafeCounters:
    var constructed: Atomic[Int64]
    var destroyed: Atomic[Int64]

    def __init__(out self):
        self.constructed = Atomic[Int64](0)
        self.destroyed = Atomic[Int64](0)


struct _SafeBox(Copyable, Movable):
    var magic: Int
    var val: Int
    var counters: Pointer[_SafeCounters, MutUntrackedOrigin]

    def __init__(
        out self, val: Int, counters: Pointer[_SafeCounters, MutUntrackedOrigin]
    ):
        self.magic = _SAFE_BOX_MAGIC
        self.val = val
        self.counters = counters
        _ = self.counters[].constructed.fetch_add(1)

    def __init__(out self, *, copy: Self):
        self.magic = copy.magic
        self.val = copy.val
        self.counters = copy.counters
        if self.magic == _SAFE_BOX_MAGIC:
            _ = self.counters[].constructed.fetch_add(1)

    def __init__(out self, *, deinit move: Self):
        self.magic = move.magic
        self.val = move.val
        self.counters = move.counters

    def __deinit__(deinit self):
        if self.magic == _SAFE_BOX_MAGIC:
            _ = self.counters[].destroyed.fetch_add(1)


struct _MakeSafeBox(ComposableStage, Movable):
    comptime I = Int
    comptime O = _SafeBox
    var delta: Int
    var counters: Pointer[_SafeCounters, MutUntrackedOrigin]

    def __init__(
        out self,
        delta: Int,
        counters: Pointer[_SafeCounters, MutUntrackedOrigin],
    ):
        self.delta = delta
        self.counters = counters

    def __call__(self, arg: Int) -> _SafeBox:
        return _SafeBox(arg + self.delta, self.counters)


struct _FailSafeBox(ComposableFallibleStage, Movable):
    comptime I = Int
    comptime O = _SafeBox
    var branch_id: Int
    var should_fail: Bool
    var counters: Pointer[_SafeCounters, MutUntrackedOrigin]

    def __init__(
        out self,
        branch_id: Int,
        should_fail: Bool,
        counters: Pointer[_SafeCounters, MutUntrackedOrigin],
    ):
        self.branch_id = branch_id
        self.should_fail = should_fail
        self.counters = counters

    def __call__(self, arg: Int) raises -> _SafeBox:
        if self.should_fail:
            raise Error(String("fail_", self.branch_id))
        return _SafeBox(arg + self.branch_id, self.counters)


def test_bounded_fork_join_and_infallible_stages_with_expired_cancel_token() raises:
    var counters = _SafeCounters()
    var cptr = Pointer(to=counters).unsafe_origin_cast[MutUntrackedOrigin]()

    var tok = CancelToken()
    tok.cancel()
    var tok_ptr = (
        Pointer(to=tok)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )

    var s0 = _MakeSafeBox(1, cptr)
    var s1 = _MakeSafeBox(2, cptr)
    var s2 = _MakeSafeBox(3, cptr)
    var par = s0 & s1 & s2

    var bounded = BoundedExecutor(2)
    var prev = push_cancel_token(tok_ptr)
    var res = par.run_with(bounded, 10)
    pop_cancel_token(prev)
    assert_equal(res[0].magic, _SAFE_BOX_MAGIC)
    assert_equal(res[1].magic, _SAFE_BOX_MAGIC)
    assert_equal(res[2].magic, _SAFE_BOX_MAGIC)
    assert_equal(res[0].val, 11)
    assert_equal(res[1].val, 12)
    assert_equal(res[2].val, 13)
    _ = res^

    var r0 = _FailSafeBox(0, True, cptr)
    var r1 = _FailSafeBox(1, False, cptr)
    var r2 = _FailSafeBox(2, True, cptr)
    var rpar = r0 & r1 & r2
    var prev2 = push_cancel_token(tok_ptr)
    with assert_raises(contains="Parallel stage failures (2):"):
        var rout = rpar.run_with(bounded, 10)
        _ = rout^
    pop_cancel_token(prev2)

    var mk = _MakeSafeBox(100, cptr)
    var mp = map_stage(mk)
    var items: List[Int] = [1, 2, 3, 4, 5, 6, 7, 8]
    var ws = WorkStealingExecutor()
    var prev3 = push_cancel_token(tok_ptr)
    var mout = mp.run_with(ws, items)
    pop_cancel_token(prev3)
    for i in range(len(mout)):
        assert_equal(mout[i].magic, _SAFE_BOX_MAGIC)
        assert_equal(mout[i].val, items[i] + 100)
    _ = mout^

    var sp = par_span(ScaleSimd[.float64](2.0), tile_size=16)
    var fin: List[Float64] = []
    for i in range(64):
        fin.append(Float64(i + 1))
    var prev4 = push_cancel_token(tok_ptr)
    var fout = sp.run_with(ws, fin)
    pop_cancel_token(prev4)
    keep(tok)
    for i in range(64):
        assert_equal(fout[i], Float64(i + 1) * 2.0)

    assert_equal(counters.constructed.load(), counters.destroyed.load())


struct _AbortFalseCtx:
    var sum: Atomic[Int64]
    var saw_cancelled_tls: Atomic[Int64]

    def __init__(out self):
        self.sum = Atomic[Int64](0)
        self.saw_cancelled_tls = Atomic[Int64](0)


def _abort_false_range(
    start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var ctx = raw_ctx.unsafe_bitcast[_AbortFalseCtx]()
    if case .some(tok) = current_cancel_token():
        if tok[].is_cancelled():
            _ = ctx[].saw_cancelled_tls.fetch_add[ordering=Ordering.relaxed](1)
    var local_sum: Int64 = 0
    for i in range(start, end):
        local_sum += Int64(i)
    _ = ctx[].sum.fetch_add[ordering=Ordering.relaxed](local_sum)


def test_parallel_for_abort_on_cancel_false_propagates_token() raises:
    var pool = WorkStealingPool(4)
    var tok = CancelToken()
    tok.cancel()
    var tok_ptr = (
        Pointer(to=tok)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )

    # Unbounded binary-split path with explicit cancel and abort_on_cancel=False
    var ctx0 = _AbortFalseCtx()
    pool.parallel_for[_abort_false_range](
        1000,
        10,
        Pointer(to=ctx0)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        cancel=tok_ptr,
        abort_on_cancel=False,
    )
    keep(ctx0)
    assert_equal(ctx0.sum.load(), Int64(1000 * 999 // 2))
    assert_true(ctx0.saw_cancelled_tls.load() > 0)

    # Bounded pull path (max_workers=2) with TLS cancel and abort_on_cancel=False
    var ctx1 = _AbortFalseCtx()
    var prev = push_cancel_token(tok_ptr)
    pool.parallel_for[_abort_false_range](
        1000,
        10,
        Pointer(to=ctx1)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        max_workers=2,
        abort_on_cancel=False,
    )
    keep(ctx1)
    pop_cancel_token(prev)
    assert_equal(ctx1.sum.load(), Int64(1000 * 999 // 2))
    assert_true(ctx1.saw_cancelled_tls.load() > 0)

    # Sequential bounded fallback (max_workers=1) with explicit cancel and abort_on_cancel=False
    var ctx2 = _AbortFalseCtx()
    pool.parallel_for[_abort_false_range](
        200,
        10,
        Pointer(to=ctx2)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        max_workers=1,
        cancel=tok_ptr,
        abort_on_cancel=False,
    )
    keep(ctx2)
    keep(tok)
    assert_equal(ctx2.sum.load(), Int64(200 * 199 // 2))
    assert_true(ctx2.saw_cancelled_tls.load() > 0)
    keep(pool)


def main() raises:
    try:
        TestSuite.discover_tests[__functions_in_module()]().run()
    finally:
        WorkStealingPool.shutdown_global_pool()
