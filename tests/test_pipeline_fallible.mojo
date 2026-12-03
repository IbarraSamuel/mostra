"""Tests for Mostra v2 fallible (raising) pipelines (`mostra.pipeline.fallible`)."""

from std.atomic import Atomic, Ordering
from std.benchmark import keep
from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from std.time import sleep

from mostra._internal.work_stealing import (
    CancelToken,
    WorkStealingPool,
    current_cancel_token,
)
from mostra.executors import (
    BoundedExecutor,
    SequentialExecutor,
    TracingExecutor,
    WorkStealingExecutor,
)
from mostra.pipeline.fallible import (
    ComposableFallibleStage,
    RaisingFn,
    RaisingParallel,
    raising_group,
)


def parse_strict(raw: String) raises -> Int:
    return Int(raw)


def ensure_positive(x: Int) raises -> Int:
    if x <= 0:
        raise Error(String("expected positive int, got ", x))
    return x


def double_ok(x: Int) raises -> Int:
    return x * 2


def fail_if_even(x: Int) raises -> Int:
    if x % 2 == 0:
        raise Error(String("even not allowed: ", x))
    return x + 1


def fail_if_gt_ten(x: Int) raises -> Int:
    if x > 10:
        raise Error(String("too large: ", x))
    return x * 3


def add_ten_ok(x: Int) raises -> Int:
    return x + 10


def sum_three_raising(v: Tuple[Int, Int, Int]) raises -> Int:
    return v[0] + v[1] + v[2]


def sum_four_raising(v: Tuple[Int, Int, Int, Int]) raises -> Int:
    return v[0] + v[1] + v[2] + v[3]


def sum_nested_raising(
    v: Tuple[Tuple[Int, Int], Tuple[Int, Int]]
) raises -> Int:
    return v[0][0] + v[0][1] + v[1][0] + v[1][1]


def slow_pos(x: Int) raises -> Int:
    sleep(0.005)
    return ensure_positive(x)


def slow_odd(x: Int) raises -> Int:
    sleep(0.005)
    return fail_if_even(x)


def slow_small(x: Int) raises -> Int:
    sleep(0.005)
    return fail_if_gt_ten(x)


struct TrackedValue(Movable):
    """Non-trivial movable/deinitable value tracking live instance count."""

    var value: Int
    var live: Pointer[Atomic[Int64], MutUntrackedOrigin]

    def __init__(
        out self, value: Int, live: Pointer[Atomic[Int64], MutUntrackedOrigin]
    ):
        self.value = value
        self.live = live
        _ = self.live[].fetch_add[ordering=Ordering.relaxed](1)

    def __init__(out self, *, deinit move: Self):
        self.value = move.value
        self.live = move.live

    def __deinit__(deinit self):
        _ = self.live[].fetch_sub[ordering=Ordering.relaxed](1)


struct TrackedBranch(ComposableFallibleStage):
    """Fallible stage producing `TrackedValue` or failing on `should_fail`."""

    comptime I = Int
    comptime O = TrackedValue

    var label: String
    var should_fail: Bool
    var runs: Pointer[Atomic[Int64], MutUntrackedOrigin]
    var live: Pointer[Atomic[Int64], MutUntrackedOrigin]

    def __init__(
        out self,
        label: String,
        should_fail: Bool,
        runs: Pointer[Atomic[Int64], MutUntrackedOrigin],
        live: Pointer[Atomic[Int64], MutUntrackedOrigin],
    ):
        self.label = label
        self.should_fail = should_fail
        self.runs = runs
        self.live = live

    def __call__(self, arg: Int) raises -> TrackedValue:
        _ = self.runs[].fetch_add[ordering=Ordering.relaxed](1)
        if self.should_fail:
            raise Error(String("branch failed: ", self.label))
        return TrackedValue(arg + 1, self.live)


def _check_cancel_branch(x: Int) raises -> Int:
    if case .some(tok) = current_cancel_token():
        if tok[].is_cancelled():
            raise Error("branch observed cancellation")
    return x + 1


def test_raising_sequential_success_and_short_circuit() raises:
    var parse = RaisingFn(parse_strict)
    var pos = RaisingFn(ensure_positive)
    var dbl = RaisingFn(double_ok)

    var pipe = parse | pos | dbl
    assert_equal(pipe("21"), 42)

    with assert_raises():
        _ = pipe("not-an-int")

    with assert_raises(contains="expected positive int, got -5"):
        _ = pipe("-5")


def test_raising_parallel_success_flattening_and_group() raises:
    var pos = RaisingFn(ensure_positive)
    var odd = RaisingFn(fail_if_even)
    var small = RaisingFn(fail_if_gt_ten)
    var sum3 = RaisingFn(sum_three_raising)

    # Full associative flattening: a & (b & c) -> Tuple[Int, Int, Int]
    var right_par = odd & small
    var flat_pipe = (pos & right_par) | sum3
    # x=5 -> (5, 6, 15) -> 26
    assert_equal(flat_pipe(5), 26)

    # Explicit raising_group preserves nested tuples
    var g1 = raising_group(pos & odd)
    var g2 = raising_group(small & pos)
    var sum_nested = RaisingFn(sum_nested_raising)
    var grouped_pipe = (g1 & g2) | sum_nested
    # x=5 -> ((5, 6), (15, 5)) -> 31
    assert_equal(grouped_pipe(5), 31)


def test_raising_parallel_error_propagation() raises:
    var pos = RaisingFn(ensure_positive)
    var odd = RaisingFn(fail_if_even)
    var small = RaisingFn(fail_if_gt_ten)

    var par = pos & odd & small

    # Single branch fails (even, <= 10)
    with assert_raises(contains="even not allowed: 4"):
        _ = par(4)

    # Multiple branches fail (even AND > 10)
    with assert_raises(contains="Parallel stage failures (2)"):
        _ = par(12)


def test_raising_parallel_run_with_all_executors() raises:
    var pos = RaisingFn(ensure_positive)
    var odd = RaisingFn(fail_if_even)
    var small = RaisingFn(fail_if_gt_ten)
    var add10 = RaisingFn(add_ten_ok)
    var sum4 = RaisingFn(sum_four_raising)

    var pipe = (pos & odd & small & add10) | sum4

    var seq_exec = SequentialExecutor()
    var ws_exec = WorkStealingExecutor()
    var bounded_exec = BoundedExecutor(max_workers=2)
    var ws_tracer = TracingExecutor[WorkStealingExecutor](
        WorkStealingExecutor()
    )

    # x=5 -> (5, 6, 15, 15) -> 41
    assert_equal(pipe.run_with(seq_exec, 5), 41)
    assert_equal(pipe.run_with(ws_exec, 5), 41)
    assert_equal(pipe.run_with(bounded_exec, 5), 41)
    assert_equal(pipe.run_with(ws_tracer, 5), 41)
    assert_equal(len(ws_tracer.spans), 5)

    # Sequential tracing runs strictly sequentially without overlap.
    var s1 = RaisingFn(slow_pos)
    var s2 = RaisingFn(slow_odd)
    var s3 = RaisingFn(slow_small)
    var seq_par = s1 & s2 & s3
    var seq_tracer = TracingExecutor[SequentialExecutor](SequentialExecutor())
    var res = seq_par.run_with(seq_tracer, 5)
    assert_equal(res[0], 5)
    assert_equal(res[1], 6)
    assert_equal(res[2], 15)
    assert_equal(len(seq_tracer.spans), 3)
    assert_true(seq_tracer.spans[0].end_ns <= seq_tracer.spans[1].start_ns)
    assert_true(seq_tracer.spans[1].end_ns <= seq_tracer.spans[2].start_ns)

    # Grouped nested RaisingParallel honors SequentialExecutor recursively.
    var g1 = raising_group(pos & odd)
    var g2 = raising_group(small & pos)
    var grouped_pipe = (g1 & g2) | RaisingFn(sum_nested_raising)
    assert_equal(grouped_pipe.run_with(seq_exec, 5), 31)
    assert_equal(grouped_pipe.run_with(ws_exec, 5), 31)


def test_raising_parallel_partial_failure_cleanup() raises:
    var runs = Atomic[Int64](0)
    var live = Atomic[Int64](0)
    var runs_ptr = Pointer(to=runs).unsafe_origin_cast[MutUntrackedOrigin]()
    var live_ptr = Pointer(to=live).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. SequentialExecutor: branch 0 succeeds, branch 1 fails -> branch 2 skipped,
    #    slot 0 destroyed before re-raising.
    var b0_ok = TrackedBranch("b0", False, runs_ptr, live_ptr)
    var b1_fail = TrackedBranch("b1", True, runs_ptr, live_ptr)
    var b2_ok = TrackedBranch("b2", False, runs_ptr, live_ptr)
    var par_one_fail = b0_ok & b1_fail & b2_ok

    var seq_exec = SequentialExecutor()
    with assert_raises(contains="branch failed: b1"):
        _ = par_one_fail.run_with(seq_exec, 10)
    assert_equal(Int(runs.load()), 2)
    assert_equal(Int(live.load()), 0)

    # 2. WorkStealingExecutor: all 3 branches run, slots 0 & 2 destroyed cleanly.
    runs.store(0)
    var ws_exec = WorkStealingExecutor()
    with assert_raises(contains="branch failed: b1"):
        _ = par_one_fail.run_with(ws_exec, 10)
    assert_equal(Int(runs.load()), 3)
    assert_equal(Int(live.load()), 0)

    # 3. BoundedExecutor(2) with 4 branches & 2 failures: slots 0 & 2 destroyed.
    runs.store(0)
    var b3_fail = TrackedBranch("b3", True, runs_ptr, live_ptr)
    var par_two_fail = b0_ok & b1_fail & b2_ok & b3_fail
    var bounded_exec = BoundedExecutor(max_workers=2)
    with assert_raises(contains="Parallel stage failures (2)"):
        _ = par_two_fail.run_with(bounded_exec, 10)
    assert_equal(Int(runs.load()), 4)
    assert_equal(Int(live.load()), 0)

    # 4. TracingExecutor[WorkStealingExecutor] on partial failure still records
    #    all spans and cleans up initialized slots.
    runs.store(0)
    var tracer = TracingExecutor[WorkStealingExecutor](WorkStealingExecutor())
    with assert_raises(contains="branch failed: b1"):
        _ = par_one_fail.run_with(tracer, 10)
    assert_equal(len(tracer.spans), 3)
    assert_equal(Int(live.load()), 0)

    # 5. All-success path constructs and cleanly destroys all slots at scope exit.
    var b1_ok = TrackedBranch("b1_ok", False, runs_ptr, live_ptr)
    var par_ok = b0_ok & b1_ok & b2_ok
    _check_all_ok(par_ok, ws_exec, live_ptr)
    assert_equal(Int(live.load()), 0)


def _check_all_ok[
    o: ImmOrigin,
](
    par_ok: RaisingParallel[origin=o, TrackedBranch, TrackedBranch, TrackedBranch],
    mut ws_exec: WorkStealingExecutor,
    live_ptr: Pointer[Atomic[Int64], MutUntrackedOrigin],
) raises:
    var res = par_ok.run_with(ws_exec, 7)
    assert_equal(Int(live_ptr[].load()), 3)
    assert_equal(res[0].value, 8)
    assert_equal(res[1].value, 8)
    assert_equal(res[2].value, 8)
    keep(res)


def test_raising_single_branch_and_cancel_propagation() raises:
    var single_fail = RaisingParallel(RaisingFn(ensure_positive))
    var single_ok = RaisingParallel(RaisingFn(double_ok))
    var seq_exec = SequentialExecutor()
    var ws_exec = WorkStealingExecutor()

    assert_equal(single_ok.run_with(seq_exec, 6), (12,))
    assert_equal(single_ok.run_with(ws_exec, 6), (12,))
    with assert_raises(contains="expected positive int, got -2"):
        _ = single_fail.run_with(ws_exec, -2)

    # CancelToken supplied to WorkStealingExecutor propagates into branches.
    var tok = CancelToken()
    tok.cancel()
    var cancel_exec = WorkStealingExecutor(
        cancel=Pointer(to=tok)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    var c1 = RaisingFn(_check_cancel_branch)
    var c2 = RaisingFn(_check_cancel_branch)
    var cpar = c1 & c2
    with assert_raises(contains="branch observed cancellation"):
        _ = cpar.run_with(cancel_exec, 1)
    keep(tok)


def main() raises:
    try:
        TestSuite.discover_tests[__functions_in_module()]().run()
    except e:
        WorkStealingPool.shutdown_global_pool()
        raise e^
    WorkStealingPool.shutdown_global_pool()
