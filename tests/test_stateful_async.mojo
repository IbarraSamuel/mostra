"""Tests for Mostra v2 async stateful pipelines (`mostra.stateful.async_stage`)."""

from std.atomic import Atomic
from std.testing import TestSuite, assert_true, assert_equal
from std.time import monotonic, sleep

from mostra.stateful import async_stage

comptime RENDEZVOUS_TIMEOUT_NS = 2_000_000_000


def _wait_rendezvous(
    arrived: Optional[Pointer[Atomic[Int64], MutUntrackedOrigin]], target: Int64
):
    if arrived and target > 0:
        var ptr = arrived.value()
        _ = ptr[].fetch_add(1)
        var deadline = monotonic() + RENDEZVOUS_TIMEOUT_NS
        while (ptr[].load() < target) and (monotonic() < deadline):
            sleep(0.0005)
        if ptr[].load() >= target:
            sleep(0.001)


struct TimedAsyncStage(async_stage.AsyncMutStage, Movable):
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

    def _exec(mut self):
        self.start = monotonic()
        _wait_rendezvous(self.arrived, self.target)
        self.count += self.step
        self.end = monotonic()

    __async def __call__(mut self):
        self._exec()


def test_async_stateful_flat_parallel_and_diamond() raises:
    var b2_arrived = Atomic[Int64](0)
    var b2_ptr = Pointer(to=b2_arrived).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var init = TimedAsyncStage(0, 1)
    var b1a = TimedAsyncStage(10, 2)
    var b1b = TimedAsyncStage(20, 3)
    var b2a = TimedAsyncStage(0, 4)
    var b2b1 = TimedAsyncStage(0, 5, b2_ptr, 2)
    var b2b2 = TimedAsyncStage(0, 6, b2_ptr, 2)
    var finalize = TimedAsyncStage(100, 10)
    var owned_branch = TimedAsyncStage(0, 99)

    var branch1 = b1a | b1b
    var branch2_par = b2b1 & b2b2
    var branch2 = b2a | (branch2_par^)
    var mid_par = (branch1^) & (branch2^) & (owned_branch^)
    var graph = init | (mid_par^) | finalize

    graph.run()

    assert_equal(init.count, 1)
    assert_equal(b1a.count, 12)
    assert_equal(b1b.count, 23)
    assert_equal(b2a.count, 4)
    assert_equal(b2b1.count, 5)
    assert_equal(b2b2.count, 6)
    assert_equal(finalize.count, 110)

    assert_true(init.end <= b1a.start)
    assert_true(init.end <= b2a.start)
    assert_true(b1a.end <= b1b.start)
    assert_true(b2a.end <= b2b1.start)
    assert_true(b2a.end <= b2b2.start)
    assert_true(b1b.end <= finalize.start)
    assert_true(b2b1.end <= finalize.start)
    assert_true(b2b2.end <= finalize.start)

    assert_true(b2b1.start < b2b2.end)
    assert_true(b2b2.start < b2b1.end)

    # Re-run to verify stateful accumulation
    b2_arrived.store(0)
    graph.run()
    assert_equal(init.count, 2)
    assert_equal(b1b.count, 26)
    assert_equal(finalize.count, 120)


def test_async_stateful_associative_parallel_merge() raises:
    var arrived = Atomic[Int64](0)
    var arrived_ptr = Pointer(to=arrived).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var p1 = TimedAsyncStage(0, 1, arrived_ptr, 2)
    var p2 = TimedAsyncStage(0, 2, arrived_ptr, 2)
    var p3 = TimedAsyncStage(0, 3, arrived_ptr, 2)
    var p4 = TimedAsyncStage(0, 4, arrived_ptr, 2)

    var left = p1 & p2
    var right = p3 & p4
    var merged = (left^) & (right^)
    merged.run()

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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
