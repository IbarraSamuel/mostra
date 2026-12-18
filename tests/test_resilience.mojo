"""Tests for resilience combinators (`Retry`, `Fallback`, `Timeout`, `Recover`)."""

from std.atomic import Atomic, Ordering
from std.benchmark import keep
from std.memory import OpaquePointer
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)
from std.time import perf_counter_ns, sleep

from mostra._internal.os_sync import OsThread
from mostra._internal.work_stealing import (
    CancelToken,
    WorkStealingPool,
    current_cancel_token,
)
from mostra.executors import (
    SequentialExecutor,
    TracingExecutor,
    WorkStealingExecutor,
)
from mostra.pipeline import Fn
from mostra.pipeline.fallible import ComposableFallibleStage, RaisingFn
from mostra.pipeline.resilience import fallback, recover, retry, timeout


struct FlakyStage(ComposableFallibleStage):
    """Fails the first `fail_count` invocations before succeeding."""

    comptime I = Int
    comptime O = Int

    var fail_count: Int
    var attempts: Pointer[Int, MutUntrackedOrigin]

    def __init__(
        out self, fail_count: Int, attempts: Pointer[Int, MutUntrackedOrigin]
    ):
        self.fail_count = fail_count
        self.attempts = attempts

    def __call__(self, arg: Int) raises -> Int:
        self.attempts[] += 1
        if self.attempts[] <= self.fail_count:
            raise Error(String("transient failure #", self.attempts[]))
        return arg * 10


struct CountedStage(ComposableFallibleStage):
    """Counts invocations and either sleeps/fails or returns `arg + 100`."""

    comptime I = Int
    comptime O = Int

    var calls: Pointer[Int, MutUntrackedOrigin]
    var sleep_secs: Float64
    var should_fail: Bool

    def __init__(
        out self,
        calls: Pointer[Int, MutUntrackedOrigin],
        sleep_secs: Float64 = 0.0,
        should_fail: Bool = False,
    ):
        self.calls = calls
        self.sleep_secs = sleep_secs
        self.should_fail = should_fail

    def __call__(self, arg: Int) raises -> Int:
        self.calls[] += 1
        if self.sleep_secs > 0.0:
            sleep(self.sleep_secs)
        if self.should_fail:
            raise Error("counted stage failed")
        return arg + 100


struct CancellingFailStage(ComposableFallibleStage):
    """Cancels a `CancelToken` on failure and records invocation count."""

    comptime I = Int
    comptime O = Int

    var calls: Pointer[Int, MutUntrackedOrigin]
    var tok: Pointer[CancelToken, MutUntrackedOrigin]

    def __init__(
        out self,
        calls: Pointer[Int, MutUntrackedOrigin],
        tok: Pointer[CancelToken, MutUntrackedOrigin],
    ):
        self.calls = calls
        self.tok = tok

    def __call__(self, arg: Int) raises -> Int:
        self.calls[] += 1
        self.tok[].cancel()
        raise Error("primary failed after cancel")


def _always_fail(x: Int) raises -> Int:
    raise Error(String("permanent boom: ", x))


def _backup_stage(x: Int) raises -> Int:
    return x + 100


def _slow_stage(x: Int) raises -> Int:
    sleep(0.15)
    return x + 1


def _fast_stage(x: Int) raises -> Int:
    return x + 1


def _fast_add_two(x: Int) raises -> Int:
    return x + 2


def _sum_pair(v: Tuple[Int, Int]) raises -> Int:
    return v[0] + v[1]


def _recover_handler(x: Int, err_msg: String) -> Int:
    return -x


def _double(x: Int) -> Int:
    return x * 2


def _cancel_after_delay_thread(
    raw_tok: OpaquePointer[MutUntrackedOrigin],
) abi("C") -> Optional[OpaquePointer[MutUntrackedOrigin]]:
    sleep(0.015)
    var tok = raw_tok.unsafe_bitcast[CancelToken]()
    tok[].cancel()
    return None


def test_retry_succeeds_after_transient_failures() raises:
    var attempts = 0
    var flaky = FlakyStage(
        2, Pointer(to=attempts).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var r = retry(flaky, max_attempts=3, backoff_secs=0.001)
    assert_equal(r(7), 70)
    assert_equal(attempts, 3)


def test_retry_exhausted_raises() raises:
    var attempts = 0
    var flaky = FlakyStage(
        5, Pointer(to=attempts).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var r = retry(flaky, max_attempts=2)
    with assert_raises(contains="transient failure #2"):
        _ = r(7)
    assert_equal(attempts, 2)


def test_fallback_on_error() raises:
    var primary = RaisingFn(_always_fail)
    var backup = RaisingFn(_backup_stage)
    var safe = fallback(primary, backup)

    assert_equal(safe(5), 105)

    # Primary succeeding skips fallback
    var good = RaisingFn(_fast_stage)
    var ok = fallback(good, backup)
    assert_equal(ok(5), 6)


def test_timeout_pass_and_exceed() raises:
    var fast = RaisingFn(_fast_stage)
    var slow = RaisingFn(_slow_stage)

    var guarded_fast = timeout(fast, timeout_secs=5.0)
    assert_equal(guarded_fast(41), 42)
    assert_false(Bool(current_cancel_token()))

    var guarded_slow = timeout(slow, timeout_secs=0.02)
    with assert_raises(contains="timed out"):
        _ = guarded_slow(41)
    assert_false(Bool(current_cancel_token()))


def test_recover_bridges_to_infallible_pipeline() raises:
    var boom = RaisingFn(_always_fail)
    var ok = RaisingFn(_fast_stage)
    var dbl = Fn(_double)

    var recovered_boom = recover(boom, _recover_handler) | dbl
    assert_equal(recovered_boom(5), -10)

    var recovered_ok = recover(ok, _recover_handler) | dbl
    assert_equal(recovered_ok(5), 12)


def test_retry_explicit_cancel_and_sliced_backoff() raises:
    # 1. Pre-cancelled token aborts before first attempt.
    var tok = CancelToken()
    tok.cancel()
    var tok_ptr = (
        Pointer(to=tok)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    var attempts = 0
    var flaky = FlakyStage(
        5, Pointer(to=attempts).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var r_pre = retry(flaky, max_attempts=5, backoff_secs=1.0, cancel=tok_ptr)
    with assert_raises(contains="Stage cancelled"):
        _ = r_pre(7)
    assert_equal(attempts, 0)

    # 2. Mid-sleep cancellation during long backoff aborts in <= ~20ms, not 2s.
    tok.reset()
    attempts = 0
    var r_sleep = retry(
        flaky, max_attempts=10, backoff_secs=2.0, cancel=tok_ptr
    )
    var th = OsThread.spawn(
        _cancel_after_delay_thread,
        Pointer(to=tok)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var t0 = perf_counter_ns()
    with assert_raises(contains="Stage cancelled"):
        _ = r_sleep(7)
    var elapsed_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
    th^.join()
    keep(tok)
    assert_equal(attempts, 1)
    assert_true(elapsed_ms < 500.0)


def test_timeout_propagates_tls_cancel_into_retry_and_fallback() raises:
    # 1. Timeout + Retry: Retry's 1.0s backoff aborts cooperatively on deadline.
    var attempts = 0
    var flaky = FlakyStage(
        20, Pointer(to=attempts).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var r = retry(flaky, max_attempts=20, backoff_secs=1.0)
    var guarded_retry = timeout(r, timeout_secs=0.025)

    var t0 = perf_counter_ns()
    with assert_raises(contains="timed out"):
        _ = guarded_retry(5)
    var elapsed_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
    assert_true(elapsed_ms < 500.0)
    assert_true(attempts < 5)
    assert_false(Bool(current_cancel_token()))

    # 2. Timeout + Fallback: expired deadline prevents Fallback from running secondary.
    var pri_calls = 0
    var sec_calls = 0
    var slow_fail = CountedStage(
        Pointer(to=pri_calls).unsafe_origin_cast[MutUntrackedOrigin](),
        sleep_secs=0.05,
        should_fail=True,
    )
    var backup = CountedStage(
        Pointer(to=sec_calls).unsafe_origin_cast[MutUntrackedOrigin](),
        sleep_secs=0.0,
        should_fail=False,
    )
    var fb = fallback(slow_fail, backup)
    var guarded_fb = timeout(fb, timeout_secs=0.02)
    with assert_raises(contains="timed out"):
        _ = guarded_fb(10)
    assert_equal(pri_calls, 1)
    assert_equal(sec_calls, 0)
    assert_false(Bool(current_cancel_token()))


def test_fallback_explicit_cancel_never_masks() raises:
    var tok = CancelToken()
    var pri_calls = 0
    var sec_calls = 0
    var pri = CancellingFailStage(
        Pointer(to=pri_calls).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=tok).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var sec = CountedStage(
        Pointer(to=sec_calls).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var fb = fallback(
        pri,
        sec,
        cancel=Pointer(to=tok)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin](),
    )
    with assert_raises(contains="Stage cancelled"):
        _ = fb(3)
    assert_equal(pri_calls, 1)
    assert_equal(sec_calls, 0)
    keep(tok)
    assert_false(Bool(current_cancel_token()))


def test_timeout_nested_honors_tighter_outer_token_and_restores_tls() raises:
    var attempts = 0
    var flaky = FlakyStage(
        20, Pointer(to=attempts).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var r = retry(flaky, max_attempts=20, backoff_secs=1.0)
    var inner_to = timeout(r, timeout_secs=5.0)
    var outer_to = timeout(inner_to, timeout_secs=0.025)

    var t0 = perf_counter_ns()
    with assert_raises(contains="timed out"):
        _ = outer_to(9)
    var elapsed_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
    assert_true(elapsed_ms < 500.0)
    assert_true(attempts >= 1)
    assert_true(attempts < 5)
    assert_false(Bool(current_cancel_token()))

    # Non-timeout error also cleanly pops TLS token.
    var boom = RaisingFn(_always_fail)
    var generous_to = timeout(boom, timeout_secs=5.0)
    with assert_raises(contains="permanent boom: 4"):
        _ = generous_to(4)
    assert_false(Bool(current_cancel_token()))


def test_resilience_run_with_executors() raises:
    var f1 = RaisingFn(_fast_stage)
    var f2 = RaisingFn(_fast_add_two)
    var par = (f1 & f2) | RaisingFn(_sum_pair)

    var r_par = retry(par, max_attempts=2)
    var t_par = timeout(r_par, timeout_secs=5.0)
    var rec = recover(t_par, _recover_handler)

    var seq_exec = SequentialExecutor()
    var ws_exec = WorkStealingExecutor()
    var tracer = TracingExecutor[WorkStealingExecutor](WorkStealingExecutor())

    # x=10 -> (11, 12) -> 23
    assert_equal(t_par.run_with(seq_exec, 10), 23)
    assert_equal(t_par.run_with(ws_exec, 10), 23)
    assert_equal(rec.run_with(tracer, 10), 23)
    assert_equal(len(tracer.spans), 3)

    # Fallback.run_with propagates executor into primary/secondary
    var boom_par = (RaisingFn(_always_fail) & f2) | RaisingFn(_sum_pair)
    var fb_par = fallback(boom_par, par)
    assert_equal(fb_par.run_with(ws_exec, 10), 23)
    assert_false(Bool(current_cancel_token()))


def main() raises:
    try:
        TestSuite.discover_tests[__functions_in_module()]().run()
    except e:
        WorkStealingPool.shutdown_global_pool()
        raise e^
    WorkStealingPool.shutdown_global_pool()
