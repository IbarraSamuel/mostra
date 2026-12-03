"""Tests for Mostra v2 stateful mutable pipelines (`mostra.stateful`)."""

from std.atomic import Atomic
from std.benchmark import keep
from std.testing import TestSuite, assert_true, assert_equal
from std.time import monotonic, sleep

from mostra import stateful
from mostra._internal.work_stealing import WorkStealingPool
from mostra.executors import (
    BoundedExecutor,
    SequentialExecutor,
    TracingExecutor,
    WorkStealingExecutor,
)

comptime RENDEZVOUS_TIMEOUT_NS = 2_000_000_000


struct TimedMutStage(stateful.MutStage, Movable):
    var count: Int
    var step: Int
    var start: Int
    var end: Int
    var arrived: Optional[Pointer[Atomic[Int64], MutUntrackedOrigin]]
    var target: Int64

    def __init__(
        out self,
        count: Int = 0,
        step: Int = 1,
        arrived: Optional[Pointer[Atomic[Int64], MutUntrackedOrigin]] = None,
        target: Int64 = 0,
    ):
        self.count = count
        self.step = step
        self.start = 0
        self.end = 0
        self.arrived = arrived
        self.target = target

    def __call__(mut self):
        self.start = monotonic()
        if self.arrived and self.target > 0:
            var ptr = self.arrived.value()
            _ = ptr[].fetch_add(1)
            var deadline = monotonic() + RENDEZVOUS_TIMEOUT_NS
            while (ptr[].load() < self.target) and (monotonic() < deadline):
                sleep(0.0005)
            if ptr[].load() >= self.target:
                sleep(0.001)
        self.count += self.step
        self.end = monotonic()


def test_stateful_flat_parallel_overlap() raises:
    var arrived = Atomic[Int64](0)
    var arrived_ptr = Pointer(to=arrived).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var p1 = TimedMutStage(0, 1, arrived_ptr, 2)
    var p2 = TimedMutStage(0, 2, arrived_ptr, 2)
    var p3 = TimedMutStage(0, 3, arrived_ptr, 2)
    var p4 = TimedMutStage(0, 4, arrived_ptr, 2)

    # Full associative flattening: (p1 & p2) & (p3 & p4) executes in one flat TaskGroup
    var left = p1 & p2
    var right = p3 & p4
    var graph = (left^) & (right^)
    graph()

    assert_equal(p1.count, 1)
    assert_equal(p2.count, 2)
    assert_equal(p3.count, 3)
    assert_equal(p4.count, 4)

    # Require at least one overlapping pair so 2-core runners do not flake on 4-way parallel
    var any_overlap = (
        (p1.start < p2.end and p2.start < p1.end)
        or (p1.start < p3.end and p3.start < p1.end)
        or (p1.start < p4.end and p4.start < p1.end)
        or (p2.start < p3.end and p3.start < p2.end)
        or (p2.start < p4.end and p4.start < p2.end)
        or (p3.start < p4.end and p4.start < p3.end)
    )
    assert_true(any_overlap)


def test_stateful_nested_diamond_with_owned_and_borrowed() raises:
    var b2_arrived = Atomic[Int64](0)
    var b2_ptr = Pointer(to=b2_arrived).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var init = TimedMutStage(0, 1)
    var b1a = TimedMutStage(10, 2)
    var b1b = TimedMutStage(20, 3)
    var b2a = TimedMutStage(0, 4)
    var b2b1 = TimedMutStage(0, 5, b2_ptr, 2)
    var b2b2 = TimedMutStage(0, 6, b2_ptr, 2)
    var b2c = TimedMutStage(0, 7)
    var finalize = TimedMutStage(100, 10)
    var owned_stage = TimedMutStage(0, 99)

    var branch1 = b1a | b1b
    var branch2_par = b2b1 & b2b2
    var branch2 = b2a | (branch2_par^) | b2c
    var mid_par = (branch1^) & (branch2^) & (owned_stage^)
    var graph = init | (mid_par^) | finalize

    graph()

    assert_equal(init.count, 1)
    assert_equal(b1a.count, 12)
    assert_equal(b1b.count, 23)
    assert_equal(b2a.count, 4)
    assert_equal(b2b1.count, 5)
    assert_equal(b2b2.count, 6)
    assert_equal(b2c.count, 7)
    assert_equal(finalize.count, 110)

    # Sequential barrier ordering
    assert_true(init.end <= b1a.start)
    assert_true(init.end <= b2a.start)
    assert_true(b1a.end <= b1b.start)
    assert_true(b2a.end <= b2b1.start)
    assert_true(b2a.end <= b2b2.start)
    assert_true(b2b1.end <= b2c.start)
    assert_true(b2b2.end <= b2c.start)
    assert_true(b1b.end <= finalize.start)
    assert_true(b2c.end <= finalize.start)

    # Parallel overlap
    assert_true(b2b1.start < b2b2.end)
    assert_true(b2b2.start < b2b1.end)

    # Re-run composed graph
    b2_arrived.store(0)
    graph()
    assert_equal(init.count, 2)
    assert_equal(b1b.count, 26)
    assert_equal(finalize.count, 120)


def test_stateful_parallel_run_with_executors() raises:
    # 1. Sequential and single-worker bounded pipelines (no rendezvous barrier)
    var seq_init = TimedMutStage(0, 1)
    var seq_b1 = TimedMutStage(0, 10)
    var seq_b2 = TimedMutStage(0, 20)
    var seq_b3 = TimedMutStage(0, 30)
    var seq_fin = TimedMutStage(0, 100)
    var seq_par = seq_b1 & seq_b2 & seq_b3
    var seq_graph = seq_init | (seq_par^) | seq_fin

    var seq = SequentialExecutor()
    seq_graph.run_with(seq)
    assert_equal(seq_init.count, 1)
    assert_equal(seq_b1.count, 10)
    assert_equal(seq_b2.count, 20)
    assert_equal(seq_b3.count, 30)
    assert_equal(seq_fin.count, 100)
    assert_true(seq_init.end <= seq_b1.start)
    assert_true(seq_b1.end <= seq_b2.start)
    assert_true(seq_b2.end <= seq_b3.start)
    assert_true(seq_b3.end <= seq_fin.start)

    var b_one = BoundedExecutor(1)
    seq_graph.run_with(b_one)
    assert_equal(seq_init.count, 2)
    assert_equal(seq_b1.count, 20)
    assert_equal(seq_b2.count, 40)
    assert_equal(seq_b3.count, 60)
    assert_equal(seq_fin.count, 200)
    assert_true(seq_b1.end <= seq_b2.start)
    assert_true(seq_b2.end <= seq_b3.start)

    var seq_tracer = TracingExecutor[SequentialExecutor](SequentialExecutor())
    seq_graph.run_with(seq_tracer)
    assert_equal(seq_init.count, 3)
    assert_equal(seq_fin.count, 300)
    assert_equal(len(seq_tracer.spans), 5)
    for i in range(4):
        assert_true(
            seq_tracer.spans[i].end_ns <= seq_tracer.spans[i + 1].start_ns
        )

    # 2. Parallel executors (BoundedExecutor(2), WorkStealingExecutor, TracingExecutor)
    var arrived = Atomic[Int64](0)
    var arrived_ptr = Pointer(to=arrived).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var init = TimedMutStage(0, 1)
    var b1 = TimedMutStage(0, 10, arrived_ptr, 2)
    var b2 = TimedMutStage(0, 20, arrived_ptr, 2)
    var b3 = TimedMutStage(0, 30)
    var finalize = TimedMutStage(0, 100)
    var par = b1 & b2 & b3
    var graph = init | (par^) | finalize

    var b_two = BoundedExecutor(2)
    arrived.store(0)
    graph.run_with(b_two)
    assert_equal(init.count, 1)
    assert_equal(b1.count, 10)
    assert_equal(b2.count, 20)
    assert_equal(b3.count, 30)
    assert_equal(finalize.count, 100)

    var ws = WorkStealingExecutor()
    arrived.store(0)
    graph.run_with(ws)
    assert_equal(init.count, 2)
    assert_equal(b1.count, 20)
    assert_equal(b2.count, 40)
    assert_equal(b3.count, 60)
    assert_equal(finalize.count, 200)
    assert_true(b1.start < b2.end)
    assert_true(b2.start < b1.end)

    var ws_tracer = TracingExecutor[WorkStealingExecutor](
        WorkStealingExecutor()
    )
    arrived.store(0)
    graph.run_with(ws_tracer)
    assert_equal(init.count, 3)
    assert_equal(b3.count, 90)
    assert_equal(finalize.count, 300)
    assert_equal(len(ws_tracer.spans), 5)
    assert_true(ws_tracer.total_duration_ns() >= 0)
    keep(arrived)


def main() raises:
    try:
        TestSuite.discover_tests[__functions_in_module()]().run()
    finally:
        WorkStealingPool.shutdown_global_pool()
