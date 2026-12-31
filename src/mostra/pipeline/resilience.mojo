"""Resilience combinators for fallible Mojo pipelines.

Provides composable fault-tolerance wrappers built on `FallibleStage` with
cooperative `CancelToken` propagation via thread-local storage:

- `Retry`: Retries a failing stage up to `max_attempts` with optional
  exponential backoff in cancellable `<= 5 ms` sleep slices.
- `Fallback`: Runs a secondary fallible stage if the primary stage raises
  (refusing to mask cancellation or timeout errors).
- `Timeout`: Enforces a wall-clock deadline on a fallible stage by installing a
  deadline `CancelToken` into TLS around execution so nested combinators and
  executors abort cooperatively.
- `Recover`: Bridges a `FallibleStage` into a non-raising `ComposableStage`
  via a recovery handler.
"""

from std.benchmark import keep
from std.time import perf_counter_ns, sleep
from std.utils.numerics import isinf, isnan

from .._internal.work_stealing import (
    CancelToken,
    current_cancel_token,
    pop_cancel_token,
    push_cancel_token,
)
from ..executors import Executor
from . import ComposableStage
from .fallible import ComposableFallibleStage, FallibleStage

comptime _MAX_RETRY_DELAY_SECS: Float64 = 86400.0
comptime _MAX_TIMEOUT_SECS: Float64 = 9_223_372_036.0
comptime _CANCEL_SLEEP_SLICE_SECS: Float64 = 0.005


@always_inline
def _is_cancelled(
    explicit: Optional[Pointer[CancelToken, ImmUntrackedOrigin]],
) -> Bool:
    if case .some(tok) = explicit:
        if tok[].is_cancelled():
            return True
    if case .some(tls_tok) = current_cancel_token():
        if tls_tok[].is_cancelled():
            return True
    return False


def _sleep_cancellable(
    delay_secs: Float64,
    cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]],
) raises:
    var remaining = delay_secs
    while remaining > 0.0:
        if _is_cancelled(cancel):
            raise Error("Stage cancelled")
        var slice_secs = (
            remaining if remaining
            < _CANCEL_SLEEP_SLICE_SECS else _CANCEL_SLEEP_SLICE_SECS
        )
        sleep(slice_secs)
        remaining -= slice_secs
    if _is_cancelled(cancel):
        raise Error("Stage cancelled")


struct Retry[origin: ImmOrigin, //, Inner: FallibleStage](
    ComposableFallibleStage
):
    """Retry a fallible stage up to `max_attempts` with optional backoff.

    Checks both any explicit `CancelToken` and the active TLS `CancelToken`
    before each attempt and during sliced backoff sleeps (`<= 5 ms` slices),
    aborting immediately with `Error("Stage cancelled")` when cancelled.

    Parameters:
        origin: Origin of the wrapped fallible stage reference.
        Inner: Fallible stage type to retry.
    """

    comptime I = Self.Inner.I
    """Input type."""
    comptime O = Self.Inner.O
    """Output type."""

    var inner: Pointer[Self.Inner, Self.origin]
    """Pointer to the wrapped fallible stage."""
    var max_attempts: Int
    """Maximum total attempts (clamped to `>= 1`)."""
    var backoff_secs: Float64
    """Initial delay in seconds before the first retry."""
    var backoff_multiplier: Float64
    """Factor multiplying the delay after each failed attempt."""
    var cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]]
    """Optional cooperative cancellation token checked across attempts."""

    def __init__(
        out self,
        ref[Self.origin] inner: Self.Inner,
        max_attempts: Int = 3,
        backoff_secs: Float64 = 0.0,
        backoff_multiplier: Float64 = 2.0,
        cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]] = None,
    ):
        """Initialize a retry wrapper around `inner`.

        Args:
            inner: Fallible stage to retry.
            max_attempts: Maximum number of attempts (`>= 1`).
            backoff_secs: Initial sleep delay before retrying (seconds).
            backoff_multiplier: Exponential multiplier applied between retries.
            cancel: Optional cooperative cancellation token.
        """
        self.inner = Pointer(to=inner)
        self.max_attempts = max_attempts if max_attempts > 0 else 1
        if isnan(backoff_secs) or isinf(backoff_secs) or backoff_secs <= 0.0:
            self.backoff_secs = 0.0
        elif backoff_secs > _MAX_RETRY_DELAY_SECS:
            self.backoff_secs = _MAX_RETRY_DELAY_SECS
        else:
            self.backoff_secs = backoff_secs
        if (
            isnan(backoff_multiplier)
            or isinf(backoff_multiplier)
            or backoff_multiplier <= 0.0
        ):
            self.backoff_multiplier = 1.0
        else:
            self.backoff_multiplier = backoff_multiplier
        self.cancel = cancel

    def __call__(self, arg: Self.I) raises -> Self.O:
        """Execute `inner(arg)`, retrying up to `max_attempts` on failure.

        Args:
            arg: Input argument.

        Returns:
            Result from the first successful attempt.

        Raises:
            Error: `Error("Stage cancelled")` if cancelled, or the error from
                the final failed attempt.
        """
        var delay = self.backoff_secs
        var last_err = String("")
        var install_tls = (
            Bool(self.cancel) and not Bool(current_cancel_token())
        )
        for attempt in range(self.max_attempts):
            if _is_cancelled(self.cancel):
                raise Error("Stage cancelled")
            var prev = current_cancel_token()
            if install_tls:
                prev = push_cancel_token(self.cancel)
            try:
                var res = self.inner[](arg)
                if install_tls:
                    pop_cancel_token(prev)
                return res^
            except e:
                if install_tls:
                    pop_cancel_token(prev)
                if _is_cancelled(self.cancel):
                    raise Error("Stage cancelled")
                last_err = String(e)
                if (
                    attempt + 1 < self.max_attempts
                    and not isnan(delay)
                    and not isinf(delay)
                    and delay > 0.0
                ):
                    _sleep_cancellable(delay, self.cancel)
                    var next_delay = delay * self.backoff_multiplier
                    if (
                        isnan(next_delay)
                        or isinf(next_delay)
                        or next_delay > _MAX_RETRY_DELAY_SECS
                    ):
                        delay = _MAX_RETRY_DELAY_SECS
                    else:
                        delay = next_delay
        raise Error(last_err)

    def run_with[E: Executor](self, mut exec: E, arg: Self.I) raises -> Self.O:
        """Execute `inner.run_with(exec, arg)`, retrying up to `max_attempts`.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and observability.
            arg: Input argument.

        Returns:
            Result from the first successful attempt.

        Raises:
            Error: `Error("Stage cancelled")` if cancelled, or the error from
                the final failed attempt.
        """
        var delay = self.backoff_secs
        var last_err = String("")
        var install_tls = (
            Bool(self.cancel) and not Bool(current_cancel_token())
        )
        for attempt in range(self.max_attempts):
            if _is_cancelled(self.cancel):
                raise Error("Stage cancelled")
            var prev = current_cancel_token()
            if install_tls:
                prev = push_cancel_token(self.cancel)
            try:
                var res = self.inner[].run_with(exec, arg)
                if install_tls:
                    pop_cancel_token(prev)
                return res^
            except e:
                if install_tls:
                    pop_cancel_token(prev)
                if _is_cancelled(self.cancel):
                    raise Error("Stage cancelled")
                last_err = String(e)
                if (
                    attempt + 1 < self.max_attempts
                    and not isnan(delay)
                    and not isinf(delay)
                    and delay > 0.0
                ):
                    _sleep_cancellable(delay, self.cancel)
                    var next_delay = delay * self.backoff_multiplier
                    if (
                        isnan(next_delay)
                        or isinf(next_delay)
                        or next_delay > _MAX_RETRY_DELAY_SECS
                    ):
                        delay = _MAX_RETRY_DELAY_SECS
                    else:
                        delay = next_delay
        raise Error(last_err)


def retry[
    origin: ImmOrigin, //, Inner: FallibleStage
](
    ref[origin] inner: Inner,
    max_attempts: Int = 3,
    backoff_secs: Float64 = 0.0,
    backoff_multiplier: Float64 = 2.0,
    cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]] = None,
) -> Retry[origin=origin, Inner]:
    """Wrap a fallible stage with automatic retry and optional backoff.

    Parameters:
        origin: Origin of `inner`.
        Inner: Fallible stage type.

    Args:
        inner: Fallible stage to wrap.
        max_attempts: Maximum number of attempts (`>= 1`).
        backoff_secs: Initial delay between retries in seconds.
        backoff_multiplier: Exponential backoff factor.
        cancel: Optional cooperative cancellation token.

    Returns:
        A `Retry` stage conforming to `ComposableFallibleStage`.
    """
    return Retry(inner, max_attempts, backoff_secs, backoff_multiplier, cancel)


struct Fallback[
    O1: ImmOrigin,
    O2: ImmOrigin,
    //,
    Primary: FallibleStage,
    Secondary: FallibleStage,
](ComposableFallibleStage):
    """Run `secondary` if `primary` raises a non-cancellation error.

    Checks both any explicit `CancelToken` and the active TLS `CancelToken`
    before invoking `secondary` so cancellation and timeout errors are never
    masked by fallback.

    Parameters:
        O1: Origin of `primary`.
        O2: Origin of `secondary`.
        Primary: Primary fallible stage type.
        Secondary: Fallback fallible stage type with matching `I` and `O`.
    """

    comptime I = Self.Primary.I
    """Input type."""
    comptime O = Self.Primary.O
    """Output type."""

    var primary: Pointer[Self.Primary, Self.O1]
    """Pointer to the primary stage."""
    var secondary: Pointer[Self.Secondary, Self.O2]
    """Pointer to the fallback stage."""
    var cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]]
    """Optional cooperative cancellation token."""

    def __init__(
        out self,
        ref[Self.O1] primary: Self.Primary,
        ref[Self.O2] secondary: Self.Secondary,
        cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]] = None,
    ) where (Self.Primary.I == Self.Secondary.I) and (
        Self.Primary.O == Self.Secondary.O
    ):
        """Initialize with references to primary and fallback stages.

        Args:
            primary: Primary stage tried first.
            secondary: Fallback stage called if `primary` raises.
            cancel: Optional cooperative cancellation token.
        """
        self.primary = Pointer(to=primary)
        self.secondary = Pointer(to=secondary)
        self.cancel = cancel

    def __call__(self, arg: Self.I) raises -> Self.O:
        """Execute `primary(arg)`, falling back to `secondary(arg)` on error.

        Args:
            arg: Input argument.

        Returns:
            Result of `primary` if it succeeds, otherwise result of `secondary`.

        Raises:
            Error: `Error("Stage cancelled")` if cancelled, or any error raised
                by `secondary`.
        """
        if _is_cancelled(self.cancel):
            raise Error("Stage cancelled")
        var install_tls = (
            Bool(self.cancel) and not Bool(current_cancel_token())
        )
        var prev = current_cancel_token()
        if install_tls:
            prev = push_cancel_token(self.cancel)
        try:
            var res = self.primary[](arg)
            if install_tls:
                pop_cancel_token(prev)
            return res^
        except:
            if install_tls:
                pop_cancel_token(prev)
            if _is_cancelled(self.cancel):
                raise Error("Stage cancelled")
            if install_tls:
                prev = push_cancel_token(self.cancel)
                try:
                    var sec_res = rebind_var[Self.O](
                        self.secondary[](rebind[Self.Secondary.I](arg))
                    )
                    pop_cancel_token(prev)
                    return sec_res^
                except sec_err:
                    pop_cancel_token(prev)
                    raise sec_err^
            return rebind_var[Self.O](
                self.secondary[](rebind[Self.Secondary.I](arg))
            )

    def run_with[E: Executor](self, mut exec: E, arg: Self.I) raises -> Self.O:
        """Execute `primary.run_with` and fall back to `secondary.run_with`.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and observability.
            arg: Input argument.

        Returns:
            Result of `primary` if it succeeds, otherwise result of `secondary`.

        Raises:
            Error: `Error("Stage cancelled")` if cancelled, or any error raised
                by `secondary`.
        """
        if _is_cancelled(self.cancel):
            raise Error("Stage cancelled")
        var install_tls = (
            Bool(self.cancel) and not Bool(current_cancel_token())
        )
        var prev = current_cancel_token()
        if install_tls:
            prev = push_cancel_token(self.cancel)
        try:
            var res = self.primary[].run_with(exec, arg)
            if install_tls:
                pop_cancel_token(prev)
            return res^
        except:
            if install_tls:
                pop_cancel_token(prev)
            if _is_cancelled(self.cancel):
                raise Error("Stage cancelled")
            if install_tls:
                prev = push_cancel_token(self.cancel)
                try:
                    var sec_res = rebind_var[Self.O](
                        self.secondary[].run_with(
                            exec, rebind[Self.Secondary.I](arg)
                        )
                    )
                    pop_cancel_token(prev)
                    return sec_res^
                except sec_err:
                    pop_cancel_token(prev)
                    raise sec_err^
            return rebind_var[Self.O](
                self.secondary[].run_with(exec, rebind[Self.Secondary.I](arg))
            )


def fallback[
    O1: ImmOrigin,
    O2: ImmOrigin,
    //,
    Primary: FallibleStage,
    Secondary: FallibleStage,
](
    ref[O1] primary: Primary,
    ref[O2] secondary: Secondary,
    cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]] = None,
) -> Fallback[O1=O1, O2=O2, Primary, Secondary] where (
    Primary.I == Secondary.I
) and (Primary.O == Secondary.O):
    """Create a `Fallback` stage that invokes `secondary` when `primary` fails.

    Parameters:
        O1: Origin of `primary`.
        O2: Origin of `secondary`.
        Primary: Primary fallible stage type.
        Secondary: Fallback fallible stage type.

    Args:
        primary: Stage attempted first.
        secondary: Stage invoked if `primary` raises.
        cancel: Optional cooperative cancellation token.

    Returns:
        A `Fallback` stage conforming to `ComposableFallibleStage`.
    """
    return Fallback(primary, secondary, cancel)


struct Timeout[origin: ImmOrigin, //, Inner: FallibleStage](
    ComposableFallibleStage
):
    """Enforce a wall-clock execution deadline on a fallible stage.

    Constructs a stack `CancelToken.with_deadline_ns(...)` (or honors an
    already-tighter active TLS token) and installs it via TLS
    `push_cancel_token` / `pop_cancel_token` around `inner`, allowing nested
    `Retry`, `Fallback`, and work-stealing stages to abort cooperatively when
    the deadline expires.

    Parameters:
        origin: Origin of `inner`.
        Inner: Wrapped fallible stage type.
    """

    comptime I = Self.Inner.I
    """Input type."""
    comptime O = Self.Inner.O
    """Output type."""

    var inner: Pointer[Self.Inner, Self.origin]
    """Pointer to the wrapped fallible stage."""
    var timeout_ns: Int
    """Maximum allowed duration in nanoseconds."""
    var cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]]
    """Optional external cooperative cancellation token."""

    def __init__(
        out self,
        ref[Self.origin] inner: Self.Inner,
        timeout_secs: Float64,
        cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]] = None,
    ):
        """Initialize a timeout wrapper.

        Args:
            inner: Fallible stage to guard.
            timeout_secs: Deadline in seconds.
            cancel: Optional external cooperative cancellation token.
        """
        self.inner = Pointer(to=inner)
        if isnan(timeout_secs) or timeout_secs <= 0.0:
            self.timeout_ns = 0
        elif isinf(timeout_secs) or timeout_secs >= _MAX_TIMEOUT_SECS:
            self.timeout_ns = Int.max
        else:
            var ns = Int(timeout_secs * 1_000_000_000.0)
            self.timeout_ns = ns if ns > 0 else 0
        self.cancel = cancel

    @always_inline
    def _deadline_for_now(self, start_ns: Int) -> UInt64:
        var start_u = UInt64(start_ns) if start_ns > 0 else UInt64(0)
        var timeout_u = (
            UInt64(self.timeout_ns) if self.timeout_ns > 0 else UInt64(0)
        )
        if timeout_u > UInt64.max - start_u:
            return UInt64.max
        var deadline = start_u + timeout_u
        return deadline if deadline != 0 else UInt64(1)

    def __call__(self, arg: Self.I) raises -> Self.O:
        """Execute `inner(arg)` with cooperative TLS deadline propagation.

        Args:
            arg: Input argument.

        Returns:
            Result of `inner(arg)` when completed within the deadline.

        Raises:
            Error: If `inner` raises, is cancelled, or exceeds `timeout_ns`.
        """
        if _is_cancelled(self.cancel):
            raise Error("Stage cancelled")

        var start_ns = perf_counter_ns()
        var deadline_ns = self._deadline_for_now(start_ns)
        var outer_tok = current_cancel_token()
        var use_outer = False
        if case .some(otok) = outer_tok:
            if otok[]._deadline_ns != 0 and otok[]._deadline_ns <= deadline_ns:
                deadline_ns = otok[]._deadline_ns
                if not self.cancel:
                    use_outer = True
        if case .some(ctok) = self.cancel:
            if ctok[]._deadline_ns != 0 and ctok[]._deadline_ns < deadline_ns:
                deadline_ns = ctok[]._deadline_ns

        var local_tok = CancelToken.with_deadline_ns(deadline_ns)
        var local_ptr = (
            Pointer(to=local_tok)
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        var install_local = not use_outer
        var prev = outer_tok
        if install_local:
            prev = push_cancel_token(local_ptr)

        var out: Self.O
        try:
            out = self.inner[](arg)
        except e:
            if install_local:
                pop_cancel_token(prev)
            keep(local_tok)
            var elapsed_ns = perf_counter_ns() - start_ns
            if elapsed_ns > self.timeout_ns:
                raise Error(
                    String(
                        "Stage timed out after ",
                        elapsed_ns,
                        "ns (limit: ",
                        self.timeout_ns,
                        "ns)",
                    )
                )
            raise e^

        if install_local:
            pop_cancel_token(prev)
        keep(local_tok)
        var elapsed_ns = perf_counter_ns() - start_ns
        if elapsed_ns > self.timeout_ns:
            raise Error(
                String(
                    "Stage timed out after ",
                    elapsed_ns,
                    "ns (limit: ",
                    self.timeout_ns,
                    "ns)",
                )
            )
        return out^

    def run_with[E: Executor](self, mut exec: E, arg: Self.I) raises -> Self.O:
        """Execute `inner.run_with(exec, arg)` with cooperative TLS deadline.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and observability.
            arg: Input argument.

        Returns:
            Result of `inner.run_with(exec, arg)` within the deadline.

        Raises:
            Error: If `inner` raises, is cancelled, or exceeds `timeout_ns`.
        """
        if _is_cancelled(self.cancel):
            raise Error("Stage cancelled")

        var start_ns = perf_counter_ns()
        var deadline_ns = self._deadline_for_now(start_ns)
        var outer_tok = current_cancel_token()
        var use_outer = False
        if case .some(otok) = outer_tok:
            if otok[]._deadline_ns != 0 and otok[]._deadline_ns <= deadline_ns:
                deadline_ns = otok[]._deadline_ns
                if not self.cancel:
                    use_outer = True
        if case .some(ctok) = self.cancel:
            if ctok[]._deadline_ns != 0 and ctok[]._deadline_ns < deadline_ns:
                deadline_ns = ctok[]._deadline_ns

        var local_tok = CancelToken.with_deadline_ns(deadline_ns)
        var local_ptr = (
            Pointer(to=local_tok)
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        var install_local = not use_outer
        var prev = outer_tok
        if install_local:
            prev = push_cancel_token(local_ptr)

        var out: Self.O
        try:
            out = self.inner[].run_with(exec, arg)
        except e:
            if install_local:
                pop_cancel_token(prev)
            keep(local_tok)
            var elapsed_ns = perf_counter_ns() - start_ns
            if elapsed_ns > self.timeout_ns:
                raise Error(
                    String(
                        "Stage timed out after ",
                        elapsed_ns,
                        "ns (limit: ",
                        self.timeout_ns,
                        "ns)",
                    )
                )
            raise e^

        if install_local:
            pop_cancel_token(prev)
        keep(local_tok)
        var elapsed_ns = perf_counter_ns() - start_ns
        if elapsed_ns > self.timeout_ns:
            raise Error(
                String(
                    "Stage timed out after ",
                    elapsed_ns,
                    "ns (limit: ",
                    self.timeout_ns,
                    "ns)",
                )
            )
        return out^


def timeout[
    origin: ImmOrigin, //, Inner: FallibleStage
](
    ref[origin] inner: Inner,
    timeout_secs: Float64,
    cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]] = None,
) -> Timeout[origin=origin, Inner]:
    """Wrap a fallible stage with a wall-clock timeout check.

    Parameters:
        origin: Origin of `inner`.
        Inner: Fallible stage type.

    Args:
        inner: Fallible stage to guard.
        timeout_secs: Maximum allowed duration in seconds.
        cancel: Optional external cooperative cancellation token.

    Returns:
        A `Timeout` stage conforming to `ComposableFallibleStage`.
    """
    return Timeout(inner, timeout_secs, cancel)


struct Recover[origin: ImmOrigin, //, Inner: FallibleStage](ComposableStage):
    """Bridge a `FallibleStage` into a non-raising `ComposableStage`.

    If `inner(arg)` raises, `handler(arg, String(error))` computes a recovery
    output so downstream infallible `|` / `&` stages can compose cleanly.

    Parameters:
        origin: Origin of `inner`.
        Inner: Wrapped fallible stage type.
    """

    comptime I = Self.Inner.I
    """Input type."""
    comptime O = Self.Inner.O
    """Output type."""

    var inner: Pointer[Self.Inner, Self.origin]
    """Pointer to the fallible stage."""
    var handler: def(Self.I, String) thin -> Self.O
    """Recovery handler invoked with `(arg, error_message)` on failure."""

    def __init__(
        out self,
        ref[Self.origin] inner: Self.Inner,
        handler: def(Self.I, String) thin -> Self.O,
    ):
        """Initialize a recovery adapter around `inner`.

        Args:
            inner: Fallible stage to execute.
            handler: Non-raising function producing a fallback value on error.
        """
        self.inner = Pointer(to=inner)
        self.handler = handler

    def __call__(self, arg: Self.I) -> Self.O:
        """Execute `inner(arg)`, calling `handler` if an error is raised.

        Args:
            arg: Input argument.

        Returns:
            Result of `inner(arg)` or `handler(arg, error_message)`.
        """
        try:
            return self.inner[](arg)
        except e:
            return self.handler(arg, String(e))

    def run_with[E: Executor](self, mut exec: E, arg: Self.I) -> Self.O:
        """Execute `inner.run_with(exec, arg)`, calling `handler` on error.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and observability.
            arg: Input argument.

        Returns:
            Result of `inner.run_with(exec, arg)` or `handler(arg, error_message)`.
        """
        try:
            return self.inner[].run_with(exec, arg)
        except e:
            return self.handler(arg, String(e))


def recover[
    origin: ImmOrigin, //, Inner: FallibleStage
](
    ref[origin] inner: Inner,
    handler: def(Inner.I, String) thin -> Inner.O,
) -> Recover[origin=origin, Inner]:
    """Convert a `FallibleStage` into an infallible `ComposableStage` via `handler`.

    Parameters:
        origin: Origin of `inner`.
        Inner: Fallible stage type.

    Args:
        inner: Fallible stage to protect.
        handler: Recovery function `(input, error_message) -> output`.

    Returns:
        A `Recover` stage conforming to `ComposableStage`.
    """
    return Recover(inner, handler)
