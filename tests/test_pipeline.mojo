"""Tests for Mostra v2 runtime value-passing and owned pipelines."""

from std.atomic import Atomic
from std.testing import TestSuite, assert_true, assert_equal
from std.time import monotonic, sleep

from mostra import pipeline
from mostra._internal.work_stealing import WorkStealingPool
from mostra.executors import (
    BoundedExecutor,
    SequentialExecutor,
    TracingExecutor,
    WorkStealingExecutor,
)

comptime RENDEZVOUS_TIMEOUT_NS = 2_000_000_000


struct TimedStage[o1: MutOrigin, o2: MutOrigin](pipeline.ComposableStage):
    comptime I = Int
    comptime O = NoneType

    var start: Pointer[Int, Self.o1]
    var end: Pointer[Int, Self.o2]
    var arrived: Pointer[Atomic[Int64], MutUntrackedOrigin]
    var target: Int64

    def __init__(
        out self,
        ref[Self.o1] s: Int,
        ref[Self.o2] e: Int,
        arrived: Pointer[Atomic[Int64], MutUntrackedOrigin],
        target: Int64 = 2,
    ):
        self.start = Pointer(to=s)
        self.end = Pointer(to=e)
        self.arrived = arrived
        self.target = target

    def __call__(self, v: Int) -> NoneType:
        self.start[] = monotonic()
        _ = self.arrived[].fetch_add(1)
        var deadline = monotonic() + RENDEZVOUS_TIMEOUT_NS
        while (self.arrived[].load() < self.target) and (
            monotonic() < deadline
        ):
            sleep(0.0005)
        if self.arrived[].load() >= self.target:
            sleep(0.001)
        self.end[] = monotonic()
        return None


@fieldwise_init
struct AddOffset(pipeline.ComposableStage, Movable):
    comptime I = Int
    comptime O = Int

    var offset: Int

    def __call__(self, arg: Int) -> Int:
        return arg + self.offset


@fieldwise_init
struct ScaleBy[factor: Int](pipeline.ComposableStage, Movable):
    comptime I = Int
    comptime O = Int

    def __call__(self, arg: Int) -> Int:
        return arg * Self.factor


def int_to_float(v: Int) -> Float32:
    return Float32(v)


def square_int(v: Int) -> Int:
    return v * v


def sum_two(v: Tuple[Int, Int]) -> Int:
    return v[0] + v[1]


def sum_three(v: Tuple[Int, Int, Int]) -> Int:
    return v[0] + v[1] + v[2]


def sum_four(v: Tuple[Int, Int, Int, Int]) -> Int:
    return v[0] + v[1] + v[2] + v[3]


def sum_nested_pairs(v: Tuple[Tuple[Int, Int], Tuple[Int, Int]]) -> Int:
    return v[0][0] + v[0][1] + v[1][0] + v[1][1]


def sum_left_and_pair(v: Tuple[Int, Tuple[Int, Int]]) -> Int:
    return v[0] + v[1][0] + v[1][1]


def noop_unit():
    sleep(0.001)


def test_parallel_overlap_and_unit_fn() raises:
    var s1, e1 = (0, 0)
    var s2, e2 = (0, 0)
    var s3, e3 = (0, 0)
    var arrived = Atomic[Int64](0)
    var arrived_ptr = Pointer(to=arrived).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var p1 = TimedStage(s1, e1, arrived_ptr, 2)
    var p2 = TimedStage(s2, e2, arrived_ptr, 2)
    var p3 = TimedStage(s3, e3, arrived_ptr, 2)

    var graph = p1 & p2 & p3
    _ = graph(0)

    # Require at least one overlapping pair so 2-core runners do not flake on 3-way parallel
    var overlap_12 = s1 < e2 and s2 < e1
    var overlap_23 = s2 < e3 and s3 < e2
    var overlap_13 = s1 < e3 and s3 < e1
    assert_true(overlap_12 or overlap_23 or overlap_13)

    var u1 = pipeline.UnitFn(noop_unit)
    var u2 = pipeline.UnitFn(noop_unit)
    var unit_pipe = u1 | (u1 & u2)
    _ = unit_pipe(None)


def test_full_associative_flattening_and_reusability() raises:
    var a = AddOffset(1)
    var b = ScaleBy[2]()
    var c = AddOffset(3)
    var d = ScaleBy[4]()

    # Left-chained: a & b & c -> Tuple[Int, Int, Int]
    var left_flat = a & b & c
    var l0, l1, l2 = left_flat(5)
    assert_equal(l0, 6)
    assert_equal(l1, 10)
    assert_equal(l2, 8)

    # Right-parenthesized: a & (b & c) -> Tuple[Int, Int, Int] (flat!)
    var bc = b & c
    var right_flat = a & bc
    var r0, r1, r2 = right_flat(5)
    assert_equal(r0, 6)
    assert_equal(r1, 10)
    assert_equal(r2, 8)

    # Parallel & Parallel: (a & b) & (c & d) -> Tuple[Int, Int, Int, Int] (flat!)
    # Notice `ab` and `cd` are NOT consumed and remain reusable.
    var ab = a & b
    var cd = c & d
    var all_flat = ab & cd
    var f0, f1, f2, f3 = all_flat(5)
    assert_equal(f0, 6)
    assert_equal(f1, 10)
    assert_equal(f2, 8)
    assert_equal(f3, 20)

    # Verify `ab` and `cd` still work independently after merging.
    var ab0, ab1 = ab(2)
    assert_equal(ab0, 3)
    assert_equal(ab1, 4)

    var s4 = pipeline.Fn(sum_four)
    var merged = all_flat | s4
    assert_equal(merged(5), 44)


def test_explicit_group_nesting() raises:
    var a = AddOffset(1)
    var b = ScaleBy[2]()
    var c = AddOffset(3)
    var d = ScaleBy[4]()

    var ab = a & b
    var cd = c & d
    var g_ab = pipeline.group(ab)
    var g_cd = pipeline.group(cd)

    # Symmetric explicit nesting: Tuple[Tuple[Int, Int], Tuple[Int, Int]]
    var nested_both = g_ab & g_cd
    var reducer = pipeline.Fn(sum_nested_pairs)
    var pipe_both = nested_both | reducer
    assert_equal(pipe_both(5), 44)

    # Right-only explicit nesting: Tuple[Int, Tuple[Int, Int]]
    var bc = b & c
    var g_bc = pipeline.group(bc)
    var nested_right = a & g_bc
    var r_reducer = pipeline.Fn(sum_left_and_pair)
    var pipe_right = nested_right | r_reducer
    assert_equal(pipe_right(5), 24)


def _make_owned_factory_pipeline(
    offset: Int,
) -> pipeline.OwnedSequence[
    pipeline.OwnedSequence[
        AddOffset,
        pipeline.OwnedParallel[ScaleBy[2], pipeline.Fn[Int, Int], AddOffset],
    ],
    pipeline.Fn[Tuple[Int, Int, Int], Int],
]:
    """Factory function returning a fully owned pipeline by value."""
    var par = (
        pipeline.owned(ScaleBy[2]())
        & (pipeline.owned(pipeline.Fn(square_int)) & AddOffset(offset))
    )
    return (
        pipeline.owned(AddOffset(1))
        | par^
        | pipeline.Fn(sum_three)
    )


def test_owned_factory_pipeline() raises:
    var p = _make_owned_factory_pipeline(10)
    # x=3 -> +1=4 -> (8, 16, 14) -> 38
    assert_equal(p(3), 38)
    # Re-run with another input: x=2 -> +1=3 -> (6, 9, 13) -> 28
    assert_equal(p(2), 28)

    # Also test owned_group for explicit nested tuples.
    var g1 = pipeline.owned_group(pipeline.owned(AddOffset(1)) & ScaleBy[2]())
    var g2 = pipeline.owned_group(pipeline.owned(AddOffset(3)) & ScaleBy[4]())
    var grouped = (g1^ & g2^) | pipeline.Fn(sum_nested_pairs)
    assert_equal(grouped(5), 44)


def test_borrowed_pipeline_run_with_executors() raises:
    var a = AddOffset(1)
    var b = ScaleBy[2]()
    var c = AddOffset(3)
    var d = ScaleBy[4]()
    var merge = pipeline.Fn(sum_four)
    var pipe = (a & b & c & d) | merge

    # Input 5 -> (6, 10, 8, 20) -> 44
    var ws_exec = WorkStealingExecutor()
    var seq_exec = SequentialExecutor()
    var bounded_exec = BoundedExecutor(max_workers=2)
    var bounded_one = BoundedExecutor(max_workers=1)

    assert_equal(pipe.run_with(ws_exec, 5), 44)
    assert_equal(pipeline.run_with(seq_exec, pipe, 5), 44)
    assert_equal(pipe.run_with(bounded_exec, 5), 44)
    assert_equal(pipe.run_with(bounded_one, 5), 44)

    var ws_tracer = TracingExecutor[WorkStealingExecutor](
        WorkStealingExecutor()
    )
    assert_equal(pipe.run_with(ws_tracer, 5), 44)
    assert_equal(len(ws_tracer.spans), 5)

    var seq_tracer = TracingExecutor[SequentialExecutor](SequentialExecutor())
    assert_equal(pipe.run_with(seq_tracer, 5), 44)
    assert_equal(len(seq_tracer.spans), 5)
    assert_true(seq_tracer.spans[0].end_ns <= seq_tracer.spans[1].start_ns)

    var bounded_tracer = TracingExecutor[BoundedExecutor](
        BoundedExecutor(max_workers=2)
    )
    assert_equal(pipe.run_with(bounded_tracer, 5), 44)
    assert_equal(len(bounded_tracer.spans), 5)

    # Verify true concurrent execution with WorkStealingExecutor & TracingExecutor.
    var s1, e1 = (0, 0)
    var s2, e2 = (0, 0)
    var s3, e3 = (0, 0)
    var arrived = Atomic[Int64](0)
    var arrived_ptr = Pointer(to=arrived).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var p1 = TimedStage(s1, e1, arrived_ptr, 2)
    var p2 = TimedStage(s2, e2, arrived_ptr, 2)
    var p3 = TimedStage(s3, e3, arrived_ptr, 2)
    var rendezvous_graph = p1 & p2 & p3

    var r_tracer = TracingExecutor[WorkStealingExecutor](
        WorkStealingExecutor()
    )
    _ = rendezvous_graph.run_with(r_tracer, 0)
    assert_equal(len(r_tracer.spans), 3)
    var overlap_12 = s1 < e2 and s2 < e1
    var overlap_23 = s2 < e3 and s3 < e2
    var overlap_13 = s1 < e3 and s3 < e1
    assert_true(overlap_12 or overlap_23 or overlap_13)


def test_owned_pipeline_run_with_executors() raises:
    var p = _make_owned_factory_pipeline(10)

    var ws_exec = WorkStealingExecutor()
    var seq_exec = SequentialExecutor()
    var bounded_exec = BoundedExecutor(max_workers=2)
    var bounded_one = BoundedExecutor(max_workers=1)

    # x=3 -> +1=4 -> (8, 16, 14) -> 38; x=2 -> +1=3 -> (6, 9, 13) -> 28
    assert_equal(p.run_with(ws_exec, 3), 38)
    assert_equal(p.run_with(seq_exec, 2), 28)
    assert_equal(p.run_with(bounded_exec, 3), 38)
    assert_equal(p.run_with(bounded_one, 2), 28)

    var ws_tracer = TracingExecutor[WorkStealingExecutor](
        WorkStealingExecutor()
    )
    assert_equal(p.run_with(ws_tracer, 3), 38)
    assert_equal(len(ws_tracer.spans), 5)

    var seq_tracer = TracingExecutor[SequentialExecutor](SequentialExecutor())
    assert_equal(p.run_with(seq_tracer, 2), 28)
    assert_equal(len(seq_tracer.spans), 5)

    var bounded_tracer = TracingExecutor[BoundedExecutor](
        BoundedExecutor(max_workers=2)
    )
    assert_equal(p.run_with(bounded_tracer, 3), 38)
    assert_equal(len(bounded_tracer.spans), 5)


def main() raises:
    try:
        TestSuite.discover_tests[__functions_in_module()]().run()
    finally:
        WorkStealingPool.shutdown_global_pool()
