"""Tests for pluggable executors (`WorkStealingExecutor`, `AsyncRTExecutor`,
`SequentialExecutor`, `BoundedExecutor`, `TracingExecutor`) across runtime,
comptime, and combinator pipelines.
"""

from std.atomic import Atomic
from std.benchmark import keep
from std.testing import TestSuite, assert_equal, assert_false, assert_true
from std.time import monotonic, sleep

from mostra._internal.work_stealing import WorkStealingPool
from mostra.executors import (
    AsyncRTExecutor,
    BoundedExecutor,
    SequentialExecutor,
    TracingExecutor,
    WorkStealingExecutor,
)
from mostra.pipeline import ComposableStage, Fn, owned, run_with
from mostra.pipeline.combinators import (
    OutputSink,
    map_stage,
    stream_map,
    stream_map_with,
)
from mostra.pipeline.compt import F

comptime RENDEZVOUS_TIMEOUT_NS = 2_000_000_000


def _wait_rendezvous(
    arrived: Pointer[Atomic[Int64], MutUntrackedOrigin], target: Int64
):
    _ = arrived[].fetch_add(1)
    var deadline = monotonic() + RENDEZVOUS_TIMEOUT_NS
    while (arrived[].load() < target) and (monotonic() < deadline):
        sleep(0.0005)
    if arrived[].load() >= target:
        sleep(0.001)


struct RendezvousInc(ComposableStage):
    comptime I = Int
    comptime O = Int

    var arrived: Pointer[Atomic[Int64], MutUntrackedOrigin]
    var target: Int64

    def __init__(
        out self,
        arrived: Pointer[Atomic[Int64], MutUntrackedOrigin],
        target: Int64 = 2,
    ):
        self.arrived = arrived
        self.target = target

    def __call__(self, x: Int) -> Int:
        _wait_rendezvous(self.arrived, self.target)
        return x + 1


struct RendezvousDouble(ComposableStage):
    comptime I = Int
    comptime O = Int

    var arrived: Pointer[Atomic[Int64], MutUntrackedOrigin]
    var target: Int64

    def __init__(
        out self,
        arrived: Pointer[Atomic[Int64], MutUntrackedOrigin],
        target: Int64 = 2,
    ):
        self.arrived = arrived
        self.target = target

    def __call__(self, x: Int) -> Int:
        _wait_rendezvous(self.arrived, self.target)
        return x * 2


def _add_one(x: Int) -> Int:
    return x + 1


def _double(x: Int) -> Int:
    return x * 2


def _triple(x: Int) -> Int:
    return x * 3


def _quad(x: Int) -> Int:
    return x * 4


def _sum4(t: Tuple[Int, Int, Int, Int]) -> Int:
    return t[0] + t[1] + t[2] + t[3]


def _slow_inc(x: Int) -> Int:
    sleep(0.01)
    return x + 1


def _slow_double(x: Int) -> Int:
    sleep(0.01)
    return x * 2


def test_runtime_pipeline_all_executors() raises:
    var f1 = Fn(_add_one)
    var f2 = Fn(_double)
    var f3 = Fn(_triple)
    var f4 = Fn(_quad)
    var merge = Fn(_sum4)

    var pipe = (f1 & f2 & f3 & f4) | merge

    var async_exec = AsyncRTExecutor()
    var seq_exec = SequentialExecutor()
    var bounded_exec = BoundedExecutor(max_workers=2)

    # input=3: (4, 6, 9, 12) -> 31
    assert_equal(pipe.run_with(async_exec, 3), 31)
    assert_equal(run_with(seq_exec, pipe, 3), 31)
    assert_equal(pipe.run_with(bounded_exec, 3), 31)


def test_owned_pipeline_executors() raises:
    var pipe = (
        owned(Fn(_add_one))
        & Fn(_double)
        & Fn(_triple)
        & Fn(_quad)
    ) | Fn(_sum4)

    var seq_exec = SequentialExecutor()
    var bounded_exec = BoundedExecutor(max_workers=2)
    var tracer = TracingExecutor()

    assert_equal(pipe.run_with(seq_exec, 2), 21)
    assert_equal(pipe.run_with(bounded_exec, 2), 21)
    assert_equal(pipe.run_with(tracer, 2), 21)
    # 4 parallel branches + 1 merge stage = 5 spans
    assert_equal(len(tracer.spans), 5)


def test_tracing_executor_parallel_and_sequential() raises:
    var arrived = Atomic[Int64](0)
    var arrived_ptr = Pointer(to=arrived).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var s1 = RendezvousInc(arrived_ptr, 2)
    var s2 = RendezvousDouble(arrived_ptr, 2)
    var par = s1 & s2

    var par_tracer = TracingExecutor()
    var res_par = par.run_with(par_tracer, 5)
    assert_equal(res_par[0], 6)
    assert_equal(res_par[1], 10)
    assert_equal(len(par_tracer.spans), 2)
    assert_true(par_tracer.spans[0].duration_ns() > 0)
    assert_true(par_tracer.spans[1].duration_ns() > 0)
    assert_true(par_tracer.total_duration_ns() > 0)
    assert_true(par_tracer.format_report().byte_length() > 0)

    # Parallel branches meet at the rendezvous, guaranteeing wall-clock overlap
    assert_true(par_tracer.spans[0].end_ns > par_tracer.spans[1].start_ns)
    assert_true(par_tracer.spans[1].end_ns > par_tracer.spans[0].start_ns)

    # Sequential tracing runs strictly sequentially (span 0 finishes before span 1 starts)
    var seq_s1 = Fn(_slow_inc)
    var seq_s2 = Fn(_slow_double)
    var seq_par = seq_s1 & seq_s2
    var seq_tracer = TracingExecutor[SequentialExecutor](SequentialExecutor())
    var res_seq = seq_par.run_with(seq_tracer, 5)
    assert_equal(res_seq[0], 6)
    assert_equal(res_seq[1], 10)
    assert_equal(len(seq_tracer.spans), 2)
    assert_true(seq_tracer.spans[0].end_ns <= seq_tracer.spans[1].start_ns)

    seq_tracer.clear()
    assert_equal(len(seq_tracer.spans), 0)


def test_compt_pipeline_executors() raises:
    comptime pipe = (
        F[_add_one] & F[_double] & F[_triple] & F[_quad]
    ) | F[_sum4]

    var seq_exec = SequentialExecutor()
    var bounded_exec = BoundedExecutor(max_workers=2)
    var tracer = TracingExecutor()

    assert_equal(pipe.run_with(seq_exec, 3), 31)
    assert_equal(pipe.run_with(bounded_exec, 3), 31)
    assert_equal(pipe.run_with(tracer, 3), 31)
    assert_equal(len(tracer.spans), 5)


def test_executor_accesses_refinements() raises:
    # BoundedExecutor no-op hooks refine `mut self` to `__accesses(none self)`.
    var bounded = BoundedExecutor(max_workers=4)
    ref limit_ref = bounded.max_workers
    var tok = bounded.on_stage_start("s")
    bounded.on_stage_end("s", tok)
    bounded.record_span("s", 10, 20)
    assert_equal(limit_ref, 4)

    # TracingExecutor.on_stage_start only mutates `inner` and `_inner_tokens`,
    # so existing interior references into `spans` remain valid across it.
    var tracer = TracingExecutor()
    tracer.record_span("first", 100, 250)
    ref first_span = tracer.spans[0]
    var start_tok = tracer.on_stage_start("second")
    assert_equal(first_span.duration_ns(), 150)

    # Conversely, `record_span` only mutates `inner` and `spans`, so interior
    # references into `_inner_tokens` remain valid across it.
    ref tok_ref = tracer._inner_tokens[0]
    tracer.record_span("third", 300, 500)
    assert_equal(tok_ref, 0)
    tracer.on_stage_end("second", start_tok)
    assert_equal(len(tracer.spans), 3)


struct _CollectSink(OutputSink):
    comptime Item = Int
    var items: List[Int]

    def __init__(out self):
        self.items = List[Int]()

    def on_item(mut self, var item: Int):
        self.items.append(item)


def test_work_stealing_executor_pipelines_and_pools() raises:
    assert_true(WorkStealingExecutor.IS_PARALLEL)
    assert_false(WorkStealingExecutor.IS_TRACING)
    assert_false(WorkStealingExecutor.IS_BOUNDED)
    assert_true(WorkStealingExecutor.SUPPORTS_CANCELLATION)

    var ws = WorkStealingExecutor()
    assert_equal(ws.concurrency_limit(), 0)
    assert_false(ws.is_tracing())

    var f1 = Fn(_add_one)
    var f2 = Fn(_double)
    var f3 = Fn(_triple)
    var f4 = Fn(_quad)
    var merge = Fn(_sum4)

    var pipe = (f1 & f2 & f3 & f4) | merge
    assert_equal(pipe.run_with(ws, 3), 31)

    var owned_pipe = (
        owned(Fn(_add_one))
        & Fn(_double)
        & Fn(_triple)
        & Fn(_quad)
    ) | Fn(_sum4)
    assert_equal(owned_pipe.run_with(ws, 2), 21)

    comptime ct_pipe = (
        F[_add_one] & F[_double] & F[_triple] & F[_quad]
    ) | F[_sum4]
    assert_equal(ct_pipe.run_with(ws, 3), 31)

    # Explicit scoped WorkStealingPool(2)
    var scoped_pool = WorkStealingPool(2)
    var ws_scoped = WorkStealingExecutor(
        Pointer(to=scoped_pool).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    assert_equal(pipe.run_with(ws_scoped, 3), 31)
    keep(scoped_pool)

    # Parallel overlap via TracingExecutor[WorkStealingExecutor]
    var arrived = Atomic[Int64](0)
    var arrived_ptr = Pointer(to=arrived).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var s1 = RendezvousInc(arrived_ptr, 2)
    var s2 = RendezvousDouble(arrived_ptr, 2)
    var par = s1 & s2
    var ws_tracer = TracingExecutor[WorkStealingExecutor](
        WorkStealingExecutor()
    )
    var res = par.run_with(ws_tracer, 5)
    keep(arrived)
    assert_equal(res[0], 6)
    assert_equal(res[1], 10)
    assert_equal(len(ws_tracer.spans), 2)
    assert_true(ws_tracer.spans[0].end_ns > ws_tracer.spans[1].start_ns)
    assert_true(ws_tracer.spans[1].end_ns > ws_tracer.spans[0].start_ns)


def test_map_grain_size_and_stream_map_executors() raises:
    var inc = Fn(_add_one)
    var m_grained = map_stage(inc, grain_size=3)
    var m_bounded = map_stage(inc, max_concurrency=2, grain_size=2)
    assert_equal(m_grained.grain_size, 3)
    assert_equal(m_bounded.grain_size, 2)
    assert_equal(m_bounded.max_concurrency, 2)

    var items = List[Int]()
    for i in range(25):
        items.append(i)

    var out_default = m_grained(items)
    var out_bounded = m_bounded(items)
    assert_equal(len(out_default), 25)
    assert_equal(len(out_bounded), 25)
    for i in range(25):
        assert_equal(out_default[i], i + 1)
        assert_equal(out_bounded[i], i + 1)

    var ws = WorkStealingExecutor()
    var b_exec = BoundedExecutor(2)
    var seq = SequentialExecutor()
    var ws_tracer = TracingExecutor[WorkStealingExecutor](
        WorkStealingExecutor()
    )

    var out_ws = m_grained.run_with(ws, items)
    var out_b = m_grained.run_with(b_exec, items)
    var out_seq = m_grained.run_with(seq, items)
    var out_tr = m_bounded.run_with(ws_tracer, items)
    assert_equal(len(ws_tracer.spans), 1)
    for i in range(25):
        assert_equal(out_ws[i], i + 1)
        assert_equal(out_b[i], i + 1)
        assert_equal(out_seq[i], i + 1)
        assert_equal(out_tr[i], i + 1)

    var sink_default = _CollectSink()
    stream_map(inc, items, max_in_flight=4, sink=sink_default)
    var sink_ws = _CollectSink()
    stream_map_with(ws, inc, items, max_in_flight=4, sink=sink_ws)
    var sink_b = _CollectSink()
    stream_map_with(b_exec, inc, items, max_in_flight=4, sink=sink_b)
    var sink_seq = _CollectSink()
    stream_map_with(seq, inc, items, max_in_flight=4, sink=sink_seq)

    assert_equal(len(sink_default.items), 25)
    assert_equal(len(sink_ws.items), 25)
    assert_equal(len(sink_b.items), 25)
    assert_equal(len(sink_seq.items), 25)
    for i in range(25):
        assert_equal(sink_default.items[i], i + 1)
        assert_equal(sink_ws.items[i], i + 1)
        assert_equal(sink_b.items[i], i + 1)
        assert_equal(sink_seq.items[i], i + 1)


def main() raises:
    try:
        TestSuite.discover_tests[__functions_in_module()]().run()
    finally:
        WorkStealingPool.shutdown_global_pool()
