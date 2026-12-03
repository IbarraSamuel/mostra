"""Tests for ClosureStage, RaisingClosureStage, and variadic Spread & Zip."""

from std.atomic import Atomic, Ordering
from std.testing import TestSuite, assert_equal, assert_raises, assert_true
from std.time import perf_counter_ns, sleep

from mostra._internal.work_stealing import WorkStealingPool
from mostra.executors import (
    BoundedExecutor,
    SequentialExecutor,
    TracingExecutor,
    WorkStealingExecutor,
)
from mostra.pipeline import (
    ClosureStage,
    ComposableStage,
    Fn,
    RaisingClosureStage,
    owned,
    raising_stage,
    stage,
)
from mostra.pipeline.combinators import spread, zip_stages
from mostra.pipeline.compt import F, Id, Spread
from mostra.pipeline.fallible import ComposableFallibleStage
from mostra.pipeline.resilience import fallback, recover, retry


comptime _BOX_MAGIC: Int = 0x5AFEC0DE


struct _TrackedCounters:
    var constructed: Atomic[Int64]
    var destroyed: Atomic[Int64]
    var corrupt: Atomic[Int64]

    def __init__(out self):
        self.constructed = Atomic[Int64](0)
        self.destroyed = Atomic[Int64](0)
        self.corrupt = Atomic[Int64](0)


struct _TrackedBox(Movable):
    var magic: Int
    var payload: Int
    var counters: Pointer[_TrackedCounters, MutUntrackedOrigin]

    def __init__(
        out self,
        payload: Int,
        counters: Pointer[_TrackedCounters, MutUntrackedOrigin],
    ):
        self.magic = _BOX_MAGIC
        self.payload = payload
        self.counters = counters
        _ = self.counters[].constructed.fetch_add(1)

    def __init__(out self, *, deinit move: Self):
        self.magic = move.magic
        self.payload = move.payload
        self.counters = move.counters

    def __deinit__(deinit self):
        if self.magic == _BOX_MAGIC:
            _ = self.counters[].destroyed.fetch_add(1)
        else:
            _ = self.counters[].corrupt.fetch_add(1)


struct _MakeBoxStage(ComposableStage, Movable):
    comptime I = Int
    comptime O = _TrackedBox

    var offset: Int
    var counters: Pointer[_TrackedCounters, MutUntrackedOrigin]

    def __init__(
        out self,
        offset: Int,
        counters: Pointer[_TrackedCounters, MutUntrackedOrigin],
    ):
        self.offset = offset
        self.counters = counters

    def __call__(self, arg: Int) -> _TrackedBox:
        return _TrackedBox(arg + self.offset, self.counters)


struct _BumpBoxStage(ComposableStage, Movable):
    comptime I = _TrackedBox
    comptime O = _TrackedBox

    var delta: Int
    var counters: Pointer[_TrackedCounters, MutUntrackedOrigin]

    def __init__(
        out self,
        delta: Int,
        counters: Pointer[_TrackedCounters, MutUntrackedOrigin],
    ):
        self.delta = delta
        self.counters = counters

    def __call__(self, arg: _TrackedBox) -> _TrackedBox:
        return _TrackedBox(arg.payload + self.delta, self.counters)


def _add1(x: Int) -> Int:
    return x + 1


def _mul2(x: Int) -> Int:
    return x * 2


def _neg(x: Int) -> Int:
    return -x


def _to_str(x: Int) -> String:
    return String(x)


def _str_len(s: String) -> Int:
    return s.byte_length()


def _only1(a: Int) -> Int:
    return a * 10


def _add2(a: Int, b: Int) -> Int:
    return a + b


def _sum4(a: Int, b: Int, c: Int, d: Int) -> Int:
    return a + b + c + d


def _sum5(a: Int, b: Int, c: Int, d: Int, e: Int) -> Int:
    return a + b + c + d + e


def _sum6(a: Int, b: Int, c: Int, d: Int, e: Int, f: Int) -> Int:
    return a + b + c + d + e + f


def _sum8(
    a: Int, b: Int, c: Int, d: Int, e: Int, f: Int, g: Int, h: Int
) -> Int:
    return a + b + c + d + e + f + g + h


def _sum9(
    a: Int, b: Int, c: Int, d: Int, e: Int, f: Int, g: Int, h: Int, i: Int
) -> Int:
    return a + b + c + d + e + f + g + h + i


def _format_mixed(a: Int, s: String, f: Float64) -> String:
    return String(a, ":", s, ":", Int(f))


def _sum_3_boxes(a: _TrackedBox, b: _TrackedBox, c: _TrackedBox) -> Int:
    return a.payload + b.payload + c.payload


def _recover_neg(x: Int, msg: String) -> Int:
    return -1000 - x if msg.byte_length() > 0 else 0


def test_capturing_closures_in_seq_and_par() raises:
    var bias = 10
    var factor = 3
    var tag = String("val")

    def add_bias(x: Int) {imm} -> Int:
        return x + bias

    def mul_factor(x: Int) {imm} -> Int:
        return x * factor

    def fmt_pair(p: Tuple[Int, Int]) {imm} -> String:
        return String(tag, "=", p[0] + p[1])

    var s_add = stage(add_bias)
    var s_mul = stage(mul_factor)
    var s_fmt = stage(fmt_pair)

    var seq_pipe = s_add | s_mul
    assert_equal(seq_pipe(5), 45)

    var par_pipe = (s_add & s_mul) | s_fmt
    # x = 4: add_bias(4) = 14, mul_factor(4) = 12 -> "val=26"
    assert_equal(par_pipe(4), "val=26")

    # Works with all executors and owned(...)
    var seq_exec = SequentialExecutor()
    var ws_exec = WorkStealingExecutor()
    var bounded = BoundedExecutor(max_workers=2)
    var tracer = TracingExecutor()

    assert_equal(par_pipe.run_with(seq_exec, 4), "val=26")
    assert_equal(par_pipe.run_with(ws_exec, 4), "val=26")
    assert_equal(par_pipe.run_with(bounded, 4), "val=26")
    assert_equal(par_pipe.run_with(tracer, 4), "val=26")
    assert_equal(len(tracer.spans), 3)

    var owned_pipe = owned(stage(add_bias)) | stage(mul_factor)
    assert_equal(owned_pipe(5), 45)


def test_raising_closure_stage() raises:
    var min_val = 5
    var max_val = 50
    var bonus = 7

    def check_min(x: Int) raises {imm} -> Int:
        if x < min_val:
            raise Error(String("below_min:", x))
        return x + bonus

    def check_max(x: Int) raises {imm} -> Int:
        if x > max_val:
            raise Error(String("above_max:", x))
        return x * 2

    var r_min = raising_stage(check_min)
    var r_max = raising_stage(check_max)

    var r_seq = r_min | r_max
    assert_equal(r_seq(10), 34)
    with assert_raises(contains="below_min:2"):
        _ = r_seq(2)
    with assert_raises(contains="above_max:52"):
        _ = r_seq(45)

    var r_par = r_min & r_max
    var ok_pair = r_par(10)
    assert_equal(ok_pair[0], 17)
    assert_equal(ok_pair[1], 20)

    with assert_raises(contains="below_min:1"):
        _ = r_par(1)
    with assert_raises(contains="above_max:99"):
        _ = r_par(99)

    # Composes cleanly with resilience wrappers
    var safe = recover(r_min, _recover_neg)
    assert_equal(safe(10), 17)
    assert_equal(safe(1), -1001)

    var fb = fallback(r_min, r_max)
    assert_equal(fb(1), 2)

    var retried = retry(r_min, max_attempts=2)
    assert_equal(retried(10), 17)


def test_variadic_runtime_spread() raises:
    var f1 = Fn(_add1)
    var f2 = Fn(_mul2)
    var f3 = Fn(_neg)
    var f_str = Fn(_to_str)

    # 5-argument and 6-argument runtime Spread
    var p5 = (f1 & f2 & f3 & f1 & f2) | spread(_sum5)
    # x = 3 -> (4, 6, -3, 4, 6) -> 17
    assert_equal(p5(3), 17)

    var p6 = (f1 & f2 & f3 & f1 & f2 & f3) | spread(_sum6)
    # x = 3 -> (4, 6, -3, 4, 6, -3) -> 14
    assert_equal(p6(3), 14)

    # Heterogeneous types unpacked by Spread
    def make_f64(x: Int) -> Float64:
        return Float64(x) * 2.5

    var f_f64 = Fn(make_f64)
    var mixed = (f1 & f_str & f_f64) | spread(_format_mixed)
    # x = 4 -> (5, "4", 10.0) -> "5:4:10"
    assert_equal(mixed(4), "5:4:10")

    # Non-copyable Movable & Deinitable arguments in Spread
    var counters = _TrackedCounters()
    var cptr = Pointer(to=counters).unsafe_origin_cast[MutUntrackedOrigin]()
    var b1 = _MakeBoxStage(1, cptr)
    var b2 = _MakeBoxStage(2, cptr)
    var b3 = _MakeBoxStage(3, cptr)
    var box_pipe = (b1 & b2 & b3) | spread(_sum_3_boxes)
    assert_equal(box_pipe(10), 11 + 12 + 13)
    assert_equal(counters.corrupt.load(), 0)
    assert_equal(counters.constructed.load(), counters.destroyed.load())
    assert_equal(counters.constructed.load(), 3)


def test_variadic_compt_spread() raises:
    # Single-element tuple Spread
    comptime p1 = Spread[_only1]
    assert_equal(p1(Tuple(4)), 40)
    comptime c1 = p1.comptime_run[Tuple(4)]
    assert_equal(c1, 40)

    # 4, 5, 6, 8-argument Spread in both runtime and comptime_run
    comptime p4 = (F[_add1] & F[_mul2] & F[_neg] & Id[Int]) | Spread[_sum4]
    comptime c4 = p4.comptime_run[5]
    assert_equal(c4, 6 + 10 - 5 + 5)
    assert_equal(p4(5), c4)

    comptime p5 = (F[_add1] & F[_mul2] & F[_neg] & Id[Int] & F[_add1]) | Spread[
        _sum5
    ]
    comptime c5 = p5.comptime_run[3]
    assert_equal(c5, 4 + 6 - 3 + 3 + 4)
    assert_equal(p5(3), c5)

    comptime p6 = (
        F[_add1] & F[_mul2] & F[_neg] & Id[Int] & F[_add1] & F[_mul2]
    ) | Spread[_sum6]
    comptime c6 = p6.comptime_run[3]
    assert_equal(c6, 4 + 6 - 3 + 3 + 4 + 6)
    assert_equal(p6(3), c6)

    comptime p8 = (
        F[_add1]
        & F[_mul2]
        & F[_neg]
        & Id[Int]
        & F[_add1]
        & F[_mul2]
        & F[_neg]
        & Id[Int]
    ) | Spread[_sum8]
    comptime c8 = p8.comptime_run[2]
    assert_equal(c8, 3 + 4 - 2 + 2 + 3 + 4 - 2 + 2)
    assert_equal(p8(2), c8)

    # 9-argument Spread at runtime (arbitrary arity beyond comptime 8-arg helper)
    comptime p9 = (
        Id[Int]
        & Id[Int]
        & Id[Int]
        & Id[Int]
        & Id[Int]
        & Id[Int]
        & Id[Int]
        & Id[Int]
        & Id[Int]
    ) | Spread[_sum9]
    assert_equal(p9(2), 18)

    # Introspection & TracingExecutor work with variadic compt.Spread
    var tracer = TracingExecutor()
    assert_equal(p6.run_with(tracer, 3), 20)
    assert_equal(len(tracer.spans), 7)
    var mmd = p6.to_mermaid()
    assert_true("flowchart LR" in mmd)


def test_variadic_zip_arities_and_executors() raises:
    var f_add = Fn(_add1)
    var f_mul = Fn(_mul2)
    var f_neg = Fn(_neg)
    var f_len = Fn(_str_len)

    # 2-way Zip
    var z2 = zip_stages(f_add, f_len)
    var r2 = z2((10, String("abcd")))
    assert_equal(r2[0], 11)
    assert_equal(r2[1], 4)

    # 4-way Zip
    var z4 = zip_stages(f_add, f_mul, f_neg, f_len)
    var r4 = z4((1, 2, 3, String("hello")))
    assert_equal(r4[0], 2)
    assert_equal(r4[1], 4)
    assert_equal(r4[2], -3)
    assert_equal(r4[3], 5)

    # 6-way Zip composed into variadic spread
    var z6 = zip_stages(f_add, f_mul, f_neg, f_add, f_mul, f_len)
    var z6_sum = z6 | spread(_sum6)
    # (1+1) + (2*2) + (-3) + (4+1) + (5*2) + len("abc") = 2 + 4 - 3 + 5 + 10 + 3 = 21
    assert_equal(z6_sum((1, 2, 3, 4, 5, String("abc"))), 21)

    var seq = SequentialExecutor()
    var ws = WorkStealingExecutor()
    var bounded = BoundedExecutor(max_workers=2)
    var tracer = TracingExecutor()
    var b_tracer = TracingExecutor[BoundedExecutor](
        BoundedExecutor(max_workers=2)
    )

    assert_equal(z6_sum.run_with(seq, (1, 2, 3, 4, 5, String("abc"))), 21)
    assert_equal(z6_sum.run_with(ws, (1, 2, 3, 4, 5, String("abc"))), 21)
    assert_equal(z6_sum.run_with(bounded, (1, 2, 3, 4, 5, String("abc"))), 21)
    assert_equal(z6_sum.run_with(tracer, (1, 2, 3, 4, 5, String("abc"))), 21)
    assert_equal(len(tracer.spans), 7)
    assert_equal(z6_sum.run_with(b_tracer, (1, 2, 3, 4, 5, String("abc"))), 21)
    assert_equal(len(b_tracer.spans), 7)


def test_variadic_zip_noncopyable_inputs_and_outputs() raises:
    var counters = _TrackedCounters()
    var cptr = Pointer(to=counters).unsafe_origin_cast[MutUntrackedOrigin]()

    var s0 = _BumpBoxStage(10, cptr)
    var s1 = _BumpBoxStage(20, cptr)
    var s2 = _BumpBoxStage(30, cptr)
    var s3 = _BumpBoxStage(40, cptr)

    var z4 = zip_stages(s0, s1, s2, s3)
    var inp = (
        _TrackedBox(1, cptr),
        _TrackedBox(2, cptr),
        _TrackedBox(3, cptr),
        _TrackedBox(4, cptr),
    )
    var out = z4(inp)
    assert_equal(out[0].payload, 11)
    assert_equal(out[1].payload, 22)
    assert_equal(out[2].payload, 33)
    assert_equal(out[3].payload, 44)
    _ = out^

    assert_equal(counters.corrupt.load(), 0)
    assert_equal(counters.constructed.load(), counters.destroyed.load())
    assert_equal(counters.constructed.load(), 8)


struct _FallibleBoxStage(ComposableFallibleStage, Movable):
    comptime I = Int
    comptime O = _TrackedBox

    var branch_id: Int
    var should_fail: Bool
    var counters: Pointer[_TrackedCounters, MutUntrackedOrigin]

    def __init__(
        out self,
        branch_id: Int,
        should_fail: Bool,
        counters: Pointer[_TrackedCounters, MutUntrackedOrigin],
    ):
        self.branch_id = branch_id
        self.should_fail = should_fail
        self.counters = counters

    def __call__(self, arg: Int) raises -> _TrackedBox:
        if self.should_fail:
            raise Error(String("branch_err_", self.branch_id))
        return _TrackedBox(arg + self.branch_id * 100, self.counters)


def test_variadic_zip_arities_2_5_7_move_only_executors() raises:
    var counters = _TrackedCounters()
    var cptr = Pointer(to=counters).unsafe_origin_cast[MutUntrackedOrigin]()

    var s0 = _BumpBoxStage(10, cptr)
    var s1 = _BumpBoxStage(20, cptr)
    var s2 = _BumpBoxStage(30, cptr)
    var s3 = _BumpBoxStage(40, cptr)
    var s4 = _BumpBoxStage(50, cptr)
    var s5 = _BumpBoxStage(60, cptr)
    var s6 = _BumpBoxStage(70, cptr)

    var b1 = BoundedExecutor(1)
    var b2 = BoundedExecutor(2)
    var tr = TracingExecutor()

    var z2 = zip_stages(s0, s1)
    var o2_b1 = z2.run_with(b1, (_TrackedBox(1, cptr), _TrackedBox(2, cptr)))
    assert_equal(o2_b1[0].payload, 11)
    assert_equal(o2_b1[1].payload, 22)
    _ = o2_b1^
    var o2_b2 = z2.run_with(b2, (_TrackedBox(1, cptr), _TrackedBox(2, cptr)))
    assert_equal(o2_b2[0].payload, 11)
    assert_equal(o2_b2[1].payload, 22)
    _ = o2_b2^
    var o2_tr = z2.run_with(tr, (_TrackedBox(1, cptr), _TrackedBox(2, cptr)))
    assert_equal(o2_tr[0].payload, 11)
    assert_equal(o2_tr[1].payload, 22)
    _ = o2_tr^

    var z5 = zip_stages(s0, s1, s2, s3, s4)
    var o5_b1 = z5.run_with(
        b1,
        (
            _TrackedBox(1, cptr),
            _TrackedBox(2, cptr),
            _TrackedBox(3, cptr),
            _TrackedBox(4, cptr),
            _TrackedBox(5, cptr),
        ),
    )
    assert_equal(o5_b1[4].payload, 55)
    _ = o5_b1^
    var o5_b2 = z5.run_with(
        b2,
        (
            _TrackedBox(1, cptr),
            _TrackedBox(2, cptr),
            _TrackedBox(3, cptr),
            _TrackedBox(4, cptr),
            _TrackedBox(5, cptr),
        ),
    )
    assert_equal(o5_b2[4].payload, 55)
    _ = o5_b2^
    var o5_tr = z5.run_with(
        tr,
        (
            _TrackedBox(1, cptr),
            _TrackedBox(2, cptr),
            _TrackedBox(3, cptr),
            _TrackedBox(4, cptr),
            _TrackedBox(5, cptr),
        ),
    )
    assert_equal(o5_tr[4].payload, 55)
    _ = o5_tr^

    var z7 = zip_stages(s0, s1, s2, s3, s4, s5, s6)
    var o7_b1 = z7.run_with(
        b1,
        (
            _TrackedBox(1, cptr),
            _TrackedBox(2, cptr),
            _TrackedBox(3, cptr),
            _TrackedBox(4, cptr),
            _TrackedBox(5, cptr),
            _TrackedBox(6, cptr),
            _TrackedBox(7, cptr),
        ),
    )
    assert_equal(o7_b1[6].payload, 77)
    _ = o7_b1^
    var o7_b2 = z7.run_with(
        b2,
        (
            _TrackedBox(1, cptr),
            _TrackedBox(2, cptr),
            _TrackedBox(3, cptr),
            _TrackedBox(4, cptr),
            _TrackedBox(5, cptr),
            _TrackedBox(6, cptr),
            _TrackedBox(7, cptr),
        ),
    )
    assert_equal(o7_b2[6].payload, 77)
    _ = o7_b2^
    var o7_tr = z7.run_with(
        tr,
        (
            _TrackedBox(1, cptr),
            _TrackedBox(2, cptr),
            _TrackedBox(3, cptr),
            _TrackedBox(4, cptr),
            _TrackedBox(5, cptr),
            _TrackedBox(6, cptr),
            _TrackedBox(7, cptr),
        ),
    )
    assert_equal(o7_tr[6].payload, 77)
    _ = o7_tr^

    assert_equal(len(tr.spans), 2 + 5 + 7)
    assert_equal(counters.corrupt.load(), 0)
    assert_equal(counters.constructed.load(), counters.destroyed.load())
    assert_equal(counters.constructed.load(), 84)


def test_raising_parallel_simultaneous_multi_failure_cleanup() raises:
    var counters = _TrackedCounters()
    var cptr = Pointer(to=counters).unsafe_origin_cast[MutUntrackedOrigin]()

    var r0 = _FallibleBoxStage(0, True, cptr)
    var r1 = _FallibleBoxStage(1, False, cptr)
    var r2 = _FallibleBoxStage(2, True, cptr)
    var r3 = _FallibleBoxStage(3, False, cptr)
    var r4 = _FallibleBoxStage(4, True, cptr)
    var par = r0 & r1 & r2 & r3 & r4

    var ws = WorkStealingExecutor()
    var b2 = BoundedExecutor(2)
    var seq = SequentialExecutor()

    for i in range(5):
        with assert_raises(contains="Parallel stage failures (3):"):
            var out = par.run_with(ws, i)
            _ = out^
        with assert_raises(contains="Parallel stage failures (3):"):
            var out = par.run_with(b2, i)
            _ = out^
        with assert_raises(contains="branch_err_0"):
            var out = par.run_with(seq, i)
            _ = out^

    assert_equal(counters.corrupt.load(), 0)
    assert_equal(counters.constructed.load(), counters.destroyed.load())
    assert_equal(counters.constructed.load(), 20)


def main() raises:
    try:
        TestSuite.discover_tests[__functions_in_module()]().run()
    finally:
        WorkStealingPool.shutdown_global_pool()
