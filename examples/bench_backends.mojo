"""Benchmark suite comparing Mostra execution backends (`WorkStealingExecutor`,
`AsyncRTExecutor`, `SequentialExecutor`, and `BoundedExecutor`).

Run via:
    pixi run bench_backends
    # or:
    pixi run mojo -I package examples/bench_backends.mojo
"""

from std.benchmark import keep
from std.memory import OpaquePointer
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns, sleep

from mostra.executors import (
    AsyncRTExecutor,
    BoundedExecutor,
    Executor,
    SequentialExecutor,
    WorkStealingExecutor,
)
from mostra.pipeline import Fn
from mostra.pipeline.combinators import map_stage


# ===----------------------------------------------------------------------=== #
# Deterministic Workloads
# ===----------------------------------------------------------------------=== #


@inline(.never)
def _spin_mix(seed: Int, steps: Int) -> Int:
    var acc = UInt64(seed) ^ 0x9E3779B97F4A7C15
    for _ in range(steps):
        acc = acc * 6364136223846793005 + 1442695040888963407
        acc ^= acc >> 17
    keep(acc)
    return Int(acc & 0x7FFF_FFFF)


@inline(.never)
def _spin_ns(seed: Int, duration_ns: Int) -> Int:
    var t0 = perf_counter_ns()
    var acc = UInt64(seed) ^ 0xBF58476D1CE4E5B9
    while perf_counter_ns() - t0 < duration_ns:
        acc = acc * 6364136223846793005 + 1
    keep(acc)
    return Int(acc & 0xFFFF)


def _tiny_branch[id: Int](x: Int) -> Int:
    var r = _spin_mix(x + id * 17, 24)
    keep(r)
    return x + id + (r & 0)


def _medium_branch[id: Int](x: Int) -> Int:
    var r = _spin_ns(x + id * 31, 5_000)
    keep(r)
    return x + id + (r & 0)


def _heavy_branch[id: Int](x: Int) -> Int:
    var r = _spin_ns(x + id * 53, 1_000_000)
    keep(r)
    return x + id + (r & 0)


def _map_uniform(x: Int) -> Int:
    var r = _spin_mix(x, 12)
    return x * 3 + 1 + (r & 0)


def _map_skewed(x: Int) -> Int:
    var steps = 1500 if (x % 128 == 0) else 8
    var r = _spin_mix(x, steps)
    return x * 3 + 1 + (r & 0)


# ===----------------------------------------------------------------------=== #
# Formatting Helpers
# ===----------------------------------------------------------------------=== #


def _fmt_rate(elapsed_ns: Int, iters: Int) -> String:
    var per_call_ns = Float64(elapsed_ns) / Float64(iters)
    if per_call_ns >= 1_000_000.0:
        var ms = Int(per_call_ns / 1_000.0)
        return String(ms // 1000, ".", (ms % 1000) // 10, " ms")
    elif per_call_ns >= 1_000.0:
        var tenths_us = Int(per_call_ns / 100.0)
        return String(tenths_us // 10, ".", tenths_us % 10, " us")
    else:
        var tenths_ns = Int(per_call_ns * 10.0)
        return String(tenths_ns // 10, ".", tenths_ns % 10, " ns")


def _fmt_speedup(base_ns: Int, fast_ns: Int) -> String:
    if fast_ns <= 0:
        return "inf"
    var hundredths = Int((Float64(base_ns) * 100.0) / Float64(fast_ns))
    return String(hundredths // 100, ".", (hundredths % 100) // 10, hundredths % 10, "x")


def _print_row(
    label: String,
    iters: Int,
    seq_ns: Int,
    async_ns: Int,
    ws_ns: Int,
):
    print(
        label,
        " | Seq: ",
        _fmt_rate(seq_ns, iters),
        " | AsyncRT: ",
        _fmt_rate(async_ns, iters),
        " | WorkStealing: ",
        _fmt_rate(ws_ns, iters),
        " | AsyncRT/WS: ",
        _fmt_speedup(async_ns, ws_ns),
        sep="",
    )


# ===----------------------------------------------------------------------=== #
# 1. Fan-Out Benchmarks (2-way, 4-way, 8-way)
# ===----------------------------------------------------------------------=== #


def _bench_fanout_2[
    b0: def(Int) thin -> Int,
    b1: def(Int) thin -> Int,
](
    label: String,
    warmup: Int,
    iters: Int,
    mut seq_exec: SequentialExecutor,
    mut async_exec: AsyncRTExecutor,
    mut ws_exec: WorkStealingExecutor,
) raises:
    var pipe = Fn(b0) & Fn(b1)
    for _ in range(warmup):
        keep(pipe.run_with(seq_exec, 10))
        keep(pipe.run_with(async_exec, 10))
        keep(pipe.run_with(ws_exec, 10))

    var t0 = perf_counter_ns()
    for i in range(iters):
        var r = pipe.run_with(seq_exec, i)
        assert_equal(r[0] + r[1], 2 * i + 1)
    var seq_ns = perf_counter_ns() - t0

    t0 = perf_counter_ns()
    for i in range(iters):
        var r = pipe.run_with(async_exec, i)
        assert_equal(r[0] + r[1], 2 * i + 1)
    var async_ns = perf_counter_ns() - t0

    t0 = perf_counter_ns()
    for i in range(iters):
        var r = pipe.run_with(ws_exec, i)
        assert_equal(r[0] + r[1], 2 * i + 1)
    var ws_ns = perf_counter_ns() - t0

    _print_row(label, iters, seq_ns, async_ns, ws_ns)


def _bench_fanout_4[
    b0: def(Int) thin -> Int,
    b1: def(Int) thin -> Int,
    b2: def(Int) thin -> Int,
    b3: def(Int) thin -> Int,
](
    label: String,
    warmup: Int,
    iters: Int,
    mut seq_exec: SequentialExecutor,
    mut async_exec: AsyncRTExecutor,
    mut ws_exec: WorkStealingExecutor,
) raises:
    var pipe = Fn(b0) & Fn(b1) & Fn(b2) & Fn(b3)
    for _ in range(warmup):
        keep(pipe.run_with(seq_exec, 10))
        keep(pipe.run_with(async_exec, 10))
        keep(pipe.run_with(ws_exec, 10))

    var t0 = perf_counter_ns()
    for i in range(iters):
        var r = pipe.run_with(seq_exec, i)
        assert_equal(r[0] + r[1] + r[2] + r[3], 4 * i + 6)
    var seq_ns = perf_counter_ns() - t0

    t0 = perf_counter_ns()
    for i in range(iters):
        var r = pipe.run_with(async_exec, i)
        assert_equal(r[0] + r[1] + r[2] + r[3], 4 * i + 6)
    var async_ns = perf_counter_ns() - t0

    t0 = perf_counter_ns()
    for i in range(iters):
        var r = pipe.run_with(ws_exec, i)
        assert_equal(r[0] + r[1] + r[2] + r[3], 4 * i + 6)
    var ws_ns = perf_counter_ns() - t0

    _print_row(label, iters, seq_ns, async_ns, ws_ns)


def _bench_fanout_8[
    b0: def(Int) thin -> Int,
    b1: def(Int) thin -> Int,
    b2: def(Int) thin -> Int,
    b3: def(Int) thin -> Int,
    b4: def(Int) thin -> Int,
    b5: def(Int) thin -> Int,
    b6: def(Int) thin -> Int,
    b7: def(Int) thin -> Int,
](
    label: String,
    warmup: Int,
    iters: Int,
    mut seq_exec: SequentialExecutor,
    mut async_exec: AsyncRTExecutor,
    mut ws_exec: WorkStealingExecutor,
) raises:
    var pipe = (
        Fn(b0)
        & Fn(b1)
        & Fn(b2)
        & Fn(b3)
        & Fn(b4)
        & Fn(b5)
        & Fn(b6)
        & Fn(b7)
    )
    for _ in range(warmup):
        keep(pipe.run_with(seq_exec, 10))
        keep(pipe.run_with(async_exec, 10))
        keep(pipe.run_with(ws_exec, 10))

    var t0 = perf_counter_ns()
    for i in range(iters):
        var r = pipe.run_with(seq_exec, i)
        var s = r[0] + r[1] + r[2] + r[3] + r[4] + r[5] + r[6] + r[7]
        assert_equal(s, 8 * i + 28)
    var seq_ns = perf_counter_ns() - t0

    t0 = perf_counter_ns()
    for i in range(iters):
        var r = pipe.run_with(async_exec, i)
        var s = r[0] + r[1] + r[2] + r[3] + r[4] + r[5] + r[6] + r[7]
        assert_equal(s, 8 * i + 28)
    var async_ns = perf_counter_ns() - t0

    t0 = perf_counter_ns()
    for i in range(iters):
        var r = pipe.run_with(ws_exec, i)
        var s = r[0] + r[1] + r[2] + r[3] + r[4] + r[5] + r[6] + r[7]
        assert_equal(s, 8 * i + 28)
    var ws_ns = perf_counter_ns() - t0

    _print_row(label, iters, seq_ns, async_ns, ws_ns)


# ===----------------------------------------------------------------------=== #
# 2. Nested Diamond / Tree Fan-Out (Depth 3 & Depth 4)
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _NestedCtx[E: Executor](TrivialRegisterPassable):
    var exec_ptr: Pointer[Self.E, MutUntrackedOrigin]
    var val: Int
    var outs: Pointer[Int, MutUntrackedOrigin]


def _nested_branch_2[
    depth: Int, E: Executor
](idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]):
    var c = raw_ctx.unsafe_bitcast[_NestedCtx[E]]()[]
    var child_val = _run_nested_tree_2[depth - 1, E](
        c.exec_ptr[], c.val + idx + 1
    )
    c.outs.unsafe_offset(idx)[] = child_val


def _run_nested_tree_2[depth: Int, E: Executor](mut exec: E, val: Int) -> Int:
    comptime if depth <= 0:
        var r = _spin_mix(val, 24)
        keep(r)
        return val + (r & 0)
    else:
        var outs = Array[Int, 2](fill=0)
        var outs_ptr = outs.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var exec_ptr = Pointer(to=exec).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var ctx = _NestedCtx[E](exec_ptr, val, outs_ptr)
        var raw_ctx = (
            Pointer(to=ctx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        exec.fork_join[2, _nested_branch_2[depth, E]](raw_ctx)
        keep(ctx)
        return outs[0] + outs[1]


def _bench_nested_depth[depth: Int](
    label: String,
    iters: Int,
    expected_val: Int,
    mut seq_exec: SequentialExecutor,
    mut async_exec: AsyncRTExecutor,
    mut ws_exec: WorkStealingExecutor,
) raises:
    for _ in range(20):
        assert_equal(_run_nested_tree_2[depth](seq_exec, 1), expected_val)
        assert_equal(_run_nested_tree_2[depth](async_exec, 1), expected_val)
        assert_equal(_run_nested_tree_2[depth](ws_exec, 1), expected_val)

    var t0 = perf_counter_ns()
    for _ in range(iters):
        assert_equal(_run_nested_tree_2[depth](seq_exec, 1), expected_val)
    var seq_ns = perf_counter_ns() - t0

    t0 = perf_counter_ns()
    for _ in range(iters):
        assert_equal(_run_nested_tree_2[depth](async_exec, 1), expected_val)
    var async_ns = perf_counter_ns() - t0

    t0 = perf_counter_ns()
    for _ in range(iters):
        assert_equal(_run_nested_tree_2[depth](ws_exec, 1), expected_val)
    var ws_ns = perf_counter_ns() - t0

    _print_row(label, iters, seq_ns, async_ns, ws_ns)


# ===----------------------------------------------------------------------=== #
# 3. Map / parallel_for Benchmarks (64, 10_000, 1_000_000)
# ===----------------------------------------------------------------------=== #


def _bench_map[
    fn_elem: def(Int) thin -> Int
](
    label: String,
    n: Int,
    grain_size: Int,
    iters: Int,
    mut seq_exec: SequentialExecutor,
    mut async_exec: AsyncRTExecutor,
    mut ws_exec: WorkStealingExecutor,
) raises:
    var data = List[Int](capacity=n)
    for i in range(n):
        data.append(i)

    var elem_stage = Fn(fn_elem)
    var m = map_stage(elem_stage, grain_size=grain_size)

    # Warmup & correctness check
    var expected = m.run_with(seq_exec, data)
    var r_async = m.run_with(async_exec, data)
    var r_ws = m.run_with(ws_exec, data)
    assert_equal(len(expected), n)
    assert_equal(len(r_async), n)
    assert_equal(len(r_ws), n)
    assert_equal(r_async[0], expected[0])
    assert_equal(r_async[n - 1], expected[n - 1])
    assert_equal(r_ws[0], expected[0])
    assert_equal(r_ws[n - 1], expected[n - 1])

    var t0 = perf_counter_ns()
    for _ in range(iters):
        var res = m.run_with(seq_exec, data)
        keep(res[0])
    var seq_ns = perf_counter_ns() - t0

    t0 = perf_counter_ns()
    for _ in range(iters):
        var res = m.run_with(async_exec, data)
        keep(res[0])
    var async_ns = perf_counter_ns() - t0

    t0 = perf_counter_ns()
    for _ in range(iters):
        var res = m.run_with(ws_exec, data)
        keep(res[0])
    var ws_ns = perf_counter_ns() - t0

    _print_row(label, iters, seq_ns, async_ns, ws_ns)


# ===----------------------------------------------------------------------=== #
# 4. BoundedExecutor(4) Straggler Benchmark (Zero Wave Barriers)
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _StragglerCtx(TrivialRegisterPassable):
    var ends: Pointer[Int, MutUntrackedOrigin]
    var straggler_ns: Int
    var fast_ns: Int


def _straggler_branch(idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]):
    var c = raw_ctx.unsafe_bitcast[_StragglerCtx]()[]
    if idx == 0:
        sleep(Float64(c.straggler_ns) / 1_000_000_000.0)
    else:
        _ = _spin_ns(idx, c.fast_ns)
    c.ends.unsafe_offset(idx)[] = perf_counter_ns()


def _bench_bounded_straggler() raises:
    var ends = Array[Int, 8](fill=0)
    var ends_ptr = ends.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var ctx = _StragglerCtx(
        ends=ends_ptr,
        straggler_ns=15_000_000,  # 15 ms
        fast_ns=100_000,  # 100 us
    )
    var raw_ctx = (
        Pointer(to=ctx)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    var bounded = BoundedExecutor(max_workers=4)
    var t0 = perf_counter_ns()
    bounded.fork_join[8, _straggler_branch](raw_ctx)
    var total_ns = perf_counter_ns() - t0
    keep(ctx)

    var straggler_end = ends[0]
    var max_fast_end = ends[1]
    for i in range(2, 8):
        if ends[i] > max_fast_end:
            max_fast_end = ends[i]

    assert_true(max_fast_end < straggler_end)
    print(
        "BoundedExecutor(4) [1x15ms straggler + 7x100us fast]: total=",
        _fmt_rate(total_ns, 1),
        " | max_fast_finish=",
        _fmt_rate(max_fast_end - t0, 1),
        " | straggler_finish=",
        _fmt_rate(straggler_end - t0, 1),
        " (zero wave barrier: PASS)",
        sep="",
    )


def main() raises:
    var seq_exec = SequentialExecutor()
    var async_exec = AsyncRTExecutor()
    var ws_exec = WorkStealingExecutor()

    print("=== Mostra Gate 1 Backend Benchmarks ===")
    print("")
    print("--- 1. Fan-Out (2-way / 4-way / 8-way) ---")
    _bench_fanout_2[_tiny_branch[0], _tiny_branch[1]](
        "fanout_2 tiny (~50ns)  ", 200, 2000, seq_exec, async_exec, ws_exec
    )
    _bench_fanout_4[
        _tiny_branch[0], _tiny_branch[1], _tiny_branch[2], _tiny_branch[3]
    ]("fanout_4 tiny (~50ns)  ", 200, 2000, seq_exec, async_exec, ws_exec)
    _bench_fanout_8[
        _tiny_branch[0],
        _tiny_branch[1],
        _tiny_branch[2],
        _tiny_branch[3],
        _tiny_branch[4],
        _tiny_branch[5],
        _tiny_branch[6],
        _tiny_branch[7],
    ]("fanout_8 tiny (~50ns)  ", 200, 2000, seq_exec, async_exec, ws_exec)

    _bench_fanout_2[_medium_branch[0], _medium_branch[1]](
        "fanout_2 medium (~5us) ", 20, 200, seq_exec, async_exec, ws_exec
    )
    _bench_fanout_4[
        _medium_branch[0],
        _medium_branch[1],
        _medium_branch[2],
        _medium_branch[3],
    ]("fanout_4 medium (~5us) ", 20, 200, seq_exec, async_exec, ws_exec)
    _bench_fanout_8[
        _medium_branch[0],
        _medium_branch[1],
        _medium_branch[2],
        _medium_branch[3],
        _medium_branch[4],
        _medium_branch[5],
        _medium_branch[6],
        _medium_branch[7],
    ]("fanout_8 medium (~5us) ", 20, 200, seq_exec, async_exec, ws_exec)

    _bench_fanout_2[_heavy_branch[0], _heavy_branch[1]](
        "fanout_2 heavy (~1ms)  ", 2, 8, seq_exec, async_exec, ws_exec
    )
    _bench_fanout_4[
        _heavy_branch[0],
        _heavy_branch[1],
        _heavy_branch[2],
        _heavy_branch[3],
    ]("fanout_4 heavy (~1ms)  ", 2, 8, seq_exec, async_exec, ws_exec)
    _bench_fanout_8[
        _heavy_branch[0],
        _heavy_branch[1],
        _heavy_branch[2],
        _heavy_branch[3],
        _heavy_branch[4],
        _heavy_branch[5],
        _heavy_branch[6],
        _heavy_branch[7],
    ]("fanout_8 heavy (~1ms)  ", 2, 8, seq_exec, async_exec, ws_exec)

    print("")
    print("--- 2. Nested Tree Fan-Out (Depth 3 & Depth 4, Zero Deadlocks) ---")
    # Depth 3: 8 leaves, root=1 -> sum of (1 + 3*1.5) * 8 = 44
    _bench_nested_depth[3](
        "nested_2way depth=3 (8 leaves)  ",
        500,
        44,
        seq_exec,
        async_exec,
        ws_exec,
    )
    # Depth 4: 16 leaves, root=1 -> sum of (1 + 4*1.5) * 16 = 112
    _bench_nested_depth[4](
        "nested_2way depth=4 (16 leaves) ",
        500,
        112,
        seq_exec,
        async_exec,
        ws_exec,
    )

    print("")
    print("--- 3. Map / parallel_for (64, 10_000, 1_000_000) ---")
    _bench_map[_map_uniform](
        "map_uniform N=64      (g=1)  ",
        64,
        1,
        1000,
        seq_exec,
        async_exec,
        ws_exec,
    )
    _bench_map[_map_skewed](
        "map_skewed  N=64      (g=1)  ",
        64,
        1,
        500,
        seq_exec,
        async_exec,
        ws_exec,
    )
    _bench_map[_map_uniform](
        "map_uniform N=10_000  (g=16) ",
        10_000,
        16,
        50,
        seq_exec,
        async_exec,
        ws_exec,
    )
    _bench_map[_map_skewed](
        "map_skewed  N=10_000  (g=16) ",
        10_000,
        16,
        50,
        seq_exec,
        async_exec,
        ws_exec,
    )
    _bench_map[_map_uniform](
        "map_uniform N=1_000_000 (g=256)",
        1_000_000,
        256,
        3,
        seq_exec,
        async_exec,
        ws_exec,
    )
    _bench_map[_map_skewed](
        "map_skewed  N=1_000_000 (g=256)",
        1_000_000,
        256,
        3,
        seq_exec,
        async_exec,
        ws_exec,
    )

    print("")
    print("--- 4. BoundedExecutor(4) Straggler (Zero Wave Barrier) ---")
    _bench_bounded_straggler()
    print("=== Done ===")
