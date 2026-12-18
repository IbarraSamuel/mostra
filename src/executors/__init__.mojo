"""Pluggable execution strategies for Mostra pipelines.

Provides the `Executor` trait and concrete execution policies that control
concurrency, work-stealing, cancellation, and observability without changing
pipeline definitions:

- `WorkStealingExecutor`: Lock-free Chase-Lev work-stealing pool with help-first
  nested joins and cooperative `CancelToken` propagation.
- `AsyncRTExecutor`: Parallel execution adapter over `std.runtime._asyncrt.TaskGroup`.
- `SequentialExecutor`: Deterministic single-threaded execution (comptime-safe).
- `BoundedExecutor`: Parallel execution capped at `max_workers` concurrent
  workers using lock-free atomic slot pulling (zero wave barriers).
- `TracingExecutor`: Wraps any `Executor` to capture per-stage latency spans.
"""

from std.atomic import Atomic, Ordering
from std.benchmark import keep
from std.memory import OpaquePointer
from std.time import perf_counter_ns

from .._internal.runtime import TaskGroup, parallelism_level
from .._internal.work_stealing import (
    CancelToken,
    WorkStealingPool,
    current_cancel_token,
    pop_cancel_token,
    push_cancel_token,
)


@fieldwise_init
struct TraceSpan(Copyable, Movable, TrivialRegisterPassable, Writable):
    """Timing span recorded for a single stage execution."""

    var stage: StaticString
    """Human-readable name of the executed stage."""
    var start_ns: Int
    """Monotonic start timestamp in nanoseconds."""
    var end_ns: Int
    """Monotonic end timestamp in nanoseconds."""

    def duration_ns(self) -> Int:
        """Return elapsed duration in nanoseconds.

        Returns:
            Non-negative elapsed time in nanoseconds.
        """
        return self.end_ns - self.start_ns

    def write_to(self, mut writer: Some[Writer]):
        """Format this trace span for display.

        Args:
            writer: Destination writer.
        """
        writer.write(self.stage, ": ", self.duration_ns(), "ns")


trait Executor:
    """Execution strategy controlling parallelism, cancellation, and tracing hooks."""

    comptime IS_PARALLEL: Bool
    """Whether this executor may run branches or ranges concurrently."""
    comptime IS_TRACING: Bool = False
    """Whether this executor collects per-stage timing spans (enables compile-time DCE)."""
    comptime IS_BOUNDED: Bool = False
    """Whether this executor enforces a finite concurrency bound."""
    comptime SUPPORTS_CANCELLATION: Bool = False
    """Whether this executor propagates cooperative `CancelToken` state."""

    def fork_join[
        N: Int,
        branch_fn: def(Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](mut self, ctx: OpaquePointer[MutUntrackedOrigin]):
        """Execute `N` parallel branches `0 .. N-1` and join before returning.

        Parameters:
            N: Compile-time number of branches to execute.
            branch_fn: Thin branch entrypoint taking `(branch_idx, ctx)`.

        Args:
            ctx: Opaque caller-owned context pointer forwarded to `branch_fn`.
        """
        ...

    def parallel_for[
        range_fn: def(Int, Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](
        mut self,
        total: Int,
        grain_size: Int,
        ctx: OpaquePointer[MutUntrackedOrigin],
    ):
        """Execute `[0, total)` across workers in chunks of at least `grain_size`.

        Parameters:
            range_fn: Thin range entrypoint taking `(start, end, ctx)`.

        Args:
            total: Total number of work items in `[0, total)`.
            grain_size: Minimum sub-range size per task (`<= 0` treated as `1`).
            ctx: Opaque caller-owned context pointer forwarded to `range_fn`.
        """
        ...

    def concurrency_limit(self) -> Int:
        """Return the maximum number of concurrent tasks (`0` means unbounded).

        Returns:
            `0` for unbounded concurrency, `1` for sequential, or `N > 1` for
            bounded concurrency of at most `N` concurrent workers.
        """
        ...

    def is_tracing(self) -> Bool:
        """Return whether this executor collects per-stage timing spans.

        Returns:
            `True` if timing spans should be measured and recorded.
        """
        ...

    def on_stage_start(mut self, name: StaticString) -> Int:
        """Hook invoked immediately before executing a stage.

        Args:
            name: Stage label.

        Returns:
            Opaque start token (e.g. start timestamp in nanoseconds).
        """
        ...

    def on_stage_end(mut self, name: StaticString, token: Int):
        """Hook invoked immediately after executing a stage.

        Args:
            name: Stage label.
            token: Token returned by `on_stage_start`.
        """
        ...

    def record_span(mut self, name: StaticString, start_ns: Int, end_ns: Int):
        """Record a pre-measured span (used after parallel `fork_join`).

        Args:
            name: Stage label.
            start_ns: Monotonic start timestamp in nanoseconds.
            end_ns: Monotonic end timestamp in nanoseconds.
        """
        ...


struct WorkStealingExecutor(Executor, Copyable, Movable):
    """Parallel executor backed by `WorkStealingPool` with cooperative cancellation."""

    comptime IS_PARALLEL: Bool = True
    """Executes parallel branches and ranges concurrently."""
    comptime IS_TRACING: Bool = False
    """Disables tracing code paths at compile time."""
    comptime IS_BOUNDED: Bool = False
    """Unbounded pool dispatch using work stealing."""
    comptime SUPPORTS_CANCELLATION: Bool = True
    """Supports cooperative `CancelToken` propagation across workers."""

    var _pool: Optional[Pointer[WorkStealingPool, MutUntrackedOrigin]]
    """Optional explicit pool pointer; `None` selects `WorkStealingPool.global_pool()`."""
    var _cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]]
    """Optional cooperative cancellation token propagated to tasks."""

    def __init__(
        out self,
        pool: Optional[Pointer[WorkStealingPool, MutUntrackedOrigin]] = None,
        cancel: Optional[Pointer[CancelToken, ImmUntrackedOrigin]] = None,
    ):
        """Initialize a work-stealing executor.

        Args:
            pool: Explicit pool pointer, or `None` to use the global pool.
            cancel: Optional cooperative cancellation token.
        """
        self._pool = pool
        self._cancel = cancel

    @inline(.always)
    def _resolve_pool(self) -> Pointer[WorkStealingPool, MutUntrackedOrigin]:
        if case .some(pool_ptr) = self._pool:
            return pool_ptr
        return WorkStealingPool.global_pool()

    def fork_join[
        N: Int,
        branch_fn: def(Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](mut self, ctx: OpaquePointer[MutUntrackedOrigin]):
        """Execute `N` branches via work-stealing fork-join with help-first waiting.

        Parameters:
            N: Compile-time number of branches to execute.
            branch_fn: Thin branch entrypoint taking `(branch_idx, ctx)`.

        Args:
            ctx: Opaque caller-owned context pointer.
        """
        var pool = self._resolve_pool()
        if case .some(tok) = self._cancel:
            var prev = push_cancel_token(tok)
            pool[].fork_join[N, branch_fn](ctx)
            pop_cancel_token(prev)
        else:
            pool[].fork_join[N, branch_fn](ctx)

    def parallel_for[
        range_fn: def(Int, Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](
        mut self,
        total: Int,
        grain_size: Int,
        ctx: OpaquePointer[MutUntrackedOrigin],
    ):
        """Execute `[0, total)` via adaptive binary range-splitting and work stealing.

        Parameters:
            range_fn: Thin range entrypoint taking `(start, end, ctx)`.

        Args:
            total: Total number of work items in `[0, total)`.
            grain_size: Minimum sub-range size per task.
            ctx: Opaque caller-owned context pointer.
        """
        var pool = self._resolve_pool()
        var eff_cancel = self._cancel
        if not eff_cancel:
            eff_cancel = current_cancel_token()
        pool[].parallel_for[range_fn](
            total,
            grain_size,
            ctx,
            cancel=eff_cancel,
            abort_on_cancel=False,
        )

    def concurrency_limit(self) -> Int:
        """Return `0` (unbounded pool concurrency).

        Returns:
            `0`.
        """
        return 0

    def is_tracing(self) -> Bool:
        """Return `False` (no tracing overhead).

        Returns:
            `False`.
        """
        return Self.IS_TRACING

    def on_stage_start(mut self, name: StaticString) -> Int __accesses(
        none self
    ):
        """No-op start hook.

        Args:
            name: Stage label.

        Returns:
            `0`.
        """
        return 0

    def on_stage_end(mut self, name: StaticString, token: Int) __accesses(
        none self
    ):
        """No-op end hook.

        Args:
            name: Stage label.
            token: Unused token.
        """
        pass

    def record_span(
        mut self, name: StaticString, start_ns: Int, end_ns: Int
    ) __accesses(none self):
        """No-op span recorder.

        Args:
            name: Stage label.
            start_ns: Start timestamp.
            end_ns: End timestamp.
        """
        pass


__async def _asyncrt_branch_task[
    branch_fn: def(Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
](idx: Int, ctx: OpaquePointer[MutUntrackedOrigin]):
    branch_fn(idx, ctx)


__async def _asyncrt_range_task[
    range_fn: def(Int, Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
](start: Int, end: Int, ctx: OpaquePointer[MutUntrackedOrigin]):
    range_fn(start, end, ctx)


@fieldwise_init
struct AsyncRTExecutor(Executor, Copyable, Movable, TrivialRegisterPassable):
    """Parallel executor running branches concurrently via `TaskGroup`."""

    comptime IS_PARALLEL: Bool = True
    """Executes parallel branches concurrently."""
    comptime IS_TRACING: Bool = False
    """Disables tracing code paths at compile time."""
    comptime IS_BOUNDED: Bool = False
    """Unbounded concurrency via `TaskGroup`."""
    comptime SUPPORTS_CANCELLATION: Bool = False
    """Does not propagate cooperative cancellation tokens."""

    def fork_join[
        N: Int,
        branch_fn: def(Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](mut self, ctx: OpaquePointer[MutUntrackedOrigin]):
        """Execute `N` branches concurrently via `TaskGroup`.

        Parameters:
            N: Compile-time number of branches to execute.
            branch_fn: Thin branch entrypoint taking `(branch_idx, ctx)`.

        Args:
            ctx: Opaque caller-owned context pointer.
        """
        comptime if N <= 0:
            return
        elif N == 1:
            branch_fn(0, ctx)
        else:
            var tg = TaskGroup()
            comptime for i in range(N - 1):
                tg.create_task(_asyncrt_branch_task[branch_fn](i, ctx))
            branch_fn(N - 1, ctx)
            tg.wait()

    def parallel_for[
        range_fn: def(Int, Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](
        mut self,
        total: Int,
        grain_size: Int,
        ctx: OpaquePointer[MutUntrackedOrigin],
    ):
        """Execute `[0, total)` by coalescing ranges onto `TaskGroup` tasks.

        Parameters:
            range_fn: Thin range entrypoint taking `(start, end, ctx)`.

        Args:
            total: Total number of work items in `[0, total)`.
            grain_size: Minimum sub-range size per task.
            ctx: Opaque caller-owned context pointer.
        """
        if total <= 0:
            return
        var eff_grain = grain_size if grain_size > 0 else 1
        var num_chunks = (total + eff_grain - 1) // eff_grain
        if num_chunks <= 1:
            range_fn(0, total, ctx)
            return
        var workers = parallelism_level()
        if workers <= 1:
            range_fn(0, total, ctx)
            return
        var n_tasks = min(num_chunks, workers)
        var chunk = (total + n_tasks - 1) // n_tasks
        var tg = TaskGroup()
        var start = 0
        var launched = 0
        while start + chunk < total and launched < n_tasks - 1:
            var end = start + chunk
            tg.create_task(_asyncrt_range_task[range_fn](start, end, ctx))
            start = end
            launched += 1
        if start < total:
            range_fn(start, total, ctx)
        tg.wait()

    def concurrency_limit(self) -> Int:
        """Return `0` (unbounded concurrency).

        Returns:
            `0`.
        """
        return 0

    def is_tracing(self) -> Bool:
        """Return `False` (no tracing overhead).

        Returns:
            `False`.
        """
        return Self.IS_TRACING

    def on_stage_start(mut self, name: StaticString) -> Int __accesses(
        none self
    ):
        """No-op start hook.

        Args:
            name: Stage label.

        Returns:
            `0`.
        """
        return 0

    def on_stage_end(mut self, name: StaticString, token: Int) __accesses(
        none self
    ):
        """No-op end hook.

        Args:
            name: Stage label.
            token: Unused token.
        """
        pass

    def record_span(
        mut self, name: StaticString, start_ns: Int, end_ns: Int
    ) __accesses(none self):
        """No-op span recorder.

        Args:
            name: Stage label.
            start_ns: Start timestamp.
            end_ns: End timestamp.
        """
        pass


@fieldwise_init
struct SequentialExecutor(Executor, Copyable, Movable, TrivialRegisterPassable):
    """Deterministic single-threaded executor making no async runtime calls.

    Useful for deterministic debugging, benchmarking parallel speedup against a
    serial baseline, and compile-time evaluation.
    """

    comptime IS_PARALLEL: Bool = False
    """Forces all parallel stages to run sequentially."""
    comptime IS_TRACING: Bool = False
    """Disables tracing code paths at compile time."""
    comptime IS_BOUNDED: Bool = False
    """Sequential execution does not use bounded parallel waves."""
    comptime SUPPORTS_CANCELLATION: Bool = False
    """Does not propagate cooperative cancellation tokens."""

    def fork_join[
        N: Int,
        branch_fn: def(Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](mut self, ctx: OpaquePointer[MutUntrackedOrigin]):
        """Execute `N` branches strictly sequentially in index order.

        Parameters:
            N: Compile-time number of branches to execute.
            branch_fn: Thin branch entrypoint taking `(branch_idx, ctx)`.

        Args:
            ctx: Opaque caller-owned context pointer.
        """
        comptime for i in range(N):
            branch_fn(i, ctx)

    def parallel_for[
        range_fn: def(Int, Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](
        mut self,
        total: Int,
        grain_size: Int,
        ctx: OpaquePointer[MutUntrackedOrigin],
    ):
        """Execute `[0, total)` in a single inline call `range_fn(0, total, ctx)`.

        Parameters:
            range_fn: Thin range entrypoint taking `(start, end, ctx)`.

        Args:
            total: Total number of work items in `[0, total)`.
            grain_size: Unused in sequential execution.
            ctx: Opaque caller-owned context pointer.
        """
        if total <= 0:
            return
        range_fn(0, total, ctx)

    def concurrency_limit(self) -> Int:
        """Return `1` (strictly sequential).

        Returns:
            `1`.
        """
        return 1

    def is_tracing(self) -> Bool:
        """Return `False`.

        Returns:
            `False`.
        """
        return Self.IS_TRACING

    def on_stage_start(mut self, name: StaticString) -> Int __accesses(
        none self
    ):
        """No-op start hook.

        Args:
            name: Stage label.

        Returns:
            `0`.
        """
        return 0

    def on_stage_end(mut self, name: StaticString, token: Int) __accesses(
        none self
    ):
        """No-op end hook.

        Args:
            name: Stage label.
            token: Unused token.
        """
        pass

    def record_span(
        mut self, name: StaticString, start_ns: Int, end_ns: Int
    ) __accesses(none self):
        """No-op span recorder.

        Args:
            name: Stage label.
            start_ns: Start timestamp.
            end_ns: End timestamp.
        """
        pass


@fieldwise_init
struct _BoundedForkJoinCtx(TrivialRegisterPassable):
    var next_branch: Pointer[Atomic[Int32], MutUntrackedOrigin]
    var user_ctx: OpaquePointer[MutUntrackedOrigin]


def _bounded_fork_join_worker[
    N: Int,
    branch_fn: def(Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
](start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]):
    var bounded_ctx = raw_ctx.unsafe_bitcast[_BoundedForkJoinCtx]()[]
    var next_ptr = bounded_ctx.next_branch
    var user_ctx = bounded_ctx.user_ctx
    while True:
        var idx = Int(next_ptr[].fetch_add[ordering=Ordering.relaxed](1))
        if idx >= N:
            break
        branch_fn(idx, user_ctx)


struct BoundedExecutor(Executor, Copyable, Movable, TrivialRegisterPassable):
    """Parallel executor bounding concurrent workers to `max_workers` without wave barriers."""

    comptime IS_PARALLEL: Bool = True
    """Executes branches concurrently up to `max_workers`."""
    comptime IS_TRACING: Bool = False
    """Disables tracing code paths at compile time."""
    comptime IS_BOUNDED: Bool = True
    """Enforces bounded concurrency limits."""
    comptime SUPPORTS_CANCELLATION: Bool = True
    """Propagates cooperative `CancelToken` state across bounded workers."""

    var max_workers: Int
    """Maximum number of workers allowed to execute concurrently."""

    def __init__(out self, max_workers: Int):
        """Initialize a bounded executor with at least 1 worker.

        Args:
            max_workers: Maximum concurrent workers (clamped to `>= 1`).
        """
        self.max_workers = max_workers if max_workers > 0 else 1

    def fork_join[
        N: Int,
        branch_fn: def(Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](mut self, ctx: OpaquePointer[MutUntrackedOrigin]):
        """Execute `N` branches via lock-free atomic slot pulling capped at `max_workers`.

        Workers pull branch indices dynamically from a shared atomic counter
        with zero wave barriers so fast branches never wait behind stragglers.

        Parameters:
            N: Compile-time number of branches to execute.
            branch_fn: Thin branch entrypoint taking `(branch_idx, ctx)`.

        Args:
            ctx: Opaque caller-owned context pointer.
        """
        comptime if N <= 0:
            return
        elif N == 1:
            branch_fn(0, ctx)
            return
        else:
            if self.max_workers <= 1:
                comptime for i in range(N):
                    branch_fn(i, ctx)
                return
            var num_workers = min(self.max_workers, N)
            var next_branch = Atomic[Int32](0)
            var bounded_ctx = _BoundedForkJoinCtx(
                Pointer(to=next_branch).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                ctx,
            )
            var bounded_ctx_ptr = (
                Pointer(to=bounded_ctx)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            WorkStealingPool.global_pool()[].parallel_for[
                _bounded_fork_join_worker[N, branch_fn]
            ](
                num_workers,
                1,
                bounded_ctx_ptr,
                max_workers=num_workers,
                cancel=current_cancel_token(),
                abort_on_cancel=False,
            )
            keep(next_branch)
            keep(bounded_ctx)

    def parallel_for[
        range_fn: def(Int, Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](
        mut self,
        total: Int,
        grain_size: Int,
        ctx: OpaquePointer[MutUntrackedOrigin],
    ):
        """Execute `[0, total)` across at most `max_workers` dynamic workers.

        Parameters:
            range_fn: Thin range entrypoint taking `(start, end, ctx)`.

        Args:
            total: Total number of work items in `[0, total)`.
            grain_size: Minimum sub-range size per task.
            ctx: Opaque caller-owned context pointer.
        """
        if total <= 0:
            return
        if self.max_workers <= 1:
            range_fn(0, total, ctx)
            return
        WorkStealingPool.global_pool()[].parallel_for[range_fn](
            total,
            grain_size,
            ctx,
            max_workers=self.max_workers,
            cancel=current_cancel_token(),
            abort_on_cancel=False,
        )

    def concurrency_limit(self) -> Int:
        """Return the configured maximum concurrent workers.

        Returns:
            Maximum concurrent workers (`>= 1`).
        """
        return self.max_workers

    def is_tracing(self) -> Bool:
        """Return `False`.

        Returns:
            `False`.
        """
        return Self.IS_TRACING

    def on_stage_start(mut self, name: StaticString) -> Int __accesses(
        none self
    ):
        """No-op start hook.

        Args:
            name: Stage label.

        Returns:
            `0`.
        """
        return 0

    def on_stage_end(mut self, name: StaticString, token: Int) __accesses(
        none self
    ):
        """No-op end hook.

        Args:
            name: Stage label.
            token: Unused token.
        """
        pass

    def record_span(
        mut self, name: StaticString, start_ns: Int, end_ns: Int
    ) __accesses(none self):
        """No-op span recorder.

        Args:
            name: Stage label.
            start_ns: Start timestamp.
            end_ns: End timestamp.
        """
        pass


comptime DefaultExecutor = WorkStealingExecutor
"""Default `Executor` policy (`WorkStealingExecutor`) used when no explicit executor is supplied."""


struct TracingExecutor[Inner: Executor & Movable & Deinitable = DefaultExecutor](
    Executor, Movable
):
    """Executor wrapper recording monotonic nanosecond spans for every stage.

    Parameters:
        Inner: Underlying concurrency policy (defaults to `DefaultExecutor`).
    """

    comptime IS_PARALLEL: Bool = Self.Inner.IS_PARALLEL
    """Inherits parallel capability from `Inner`."""
    comptime IS_TRACING: Bool = True
    """Enables per-stage tracing at compile time."""
    comptime IS_BOUNDED: Bool = Self.Inner.IS_BOUNDED
    """Inherits bounded concurrency behavior from `Inner`."""
    comptime SUPPORTS_CANCELLATION: Bool = Self.Inner.SUPPORTS_CANCELLATION
    """Inherits cooperative cancellation support from `Inner`."""

    var inner: Self.Inner
    """Wrapped executor defining concurrency limits."""
    var spans: List[TraceSpan]
    """Collected stage execution spans in completion/recording order."""
    var _inner_tokens: List[Int]
    """Stack of active start tokens returned by `self.inner.on_stage_start`."""

    def __init__(out self, var inner: Self.Inner):
        """Initialize tracing around an explicit inner executor.

        Args:
            inner: Underlying executor policy.
        """
        self.inner = inner^
        self.spans = List[TraceSpan]()
        self._inner_tokens = List[Int]()

    def __init__(out self) where Self.Inner == DefaultExecutor:
        """Initialize tracing using `DefaultExecutor`."""
        self.inner = rebind_var[Self.Inner](DefaultExecutor())
        self.spans = List[TraceSpan]()
        self._inner_tokens = List[Int]()

    def fork_join[
        N: Int,
        branch_fn: def(Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](mut self, ctx: OpaquePointer[MutUntrackedOrigin]):
        """Delegate `fork_join` to the wrapped inner executor.

        Parameters:
            N: Compile-time number of branches to execute.
            branch_fn: Thin branch entrypoint taking `(branch_idx, ctx)`.

        Args:
            ctx: Opaque caller-owned context pointer.
        """
        self.inner.fork_join[N, branch_fn](ctx)

    def parallel_for[
        range_fn: def(Int, Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](
        mut self,
        total: Int,
        grain_size: Int,
        ctx: OpaquePointer[MutUntrackedOrigin],
    ):
        """Delegate `parallel_for` to the wrapped inner executor.

        Parameters:
            range_fn: Thin range entrypoint taking `(start, end, ctx)`.

        Args:
            total: Total number of work items in `[0, total)`.
            grain_size: Minimum sub-range size per task.
            ctx: Opaque caller-owned context pointer.
        """
        self.inner.parallel_for[range_fn](total, grain_size, ctx)

    def concurrency_limit(self) -> Int:
        """Delegate concurrency limit to the inner executor.

        Returns:
            Inner executor's concurrency limit.
        """
        return self.inner.concurrency_limit()

    def is_tracing(self) -> Bool:
        """Return `True` to enable per-branch timestamp capture.

        Returns:
            `True`.
        """
        return Self.IS_TRACING

    def on_stage_start(mut self, name: StaticString) -> Int __accesses(
        mut self.inner, mut self._inner_tokens
    ):
        """Capture start timestamp before stage execution.

        Args:
            name: Stage label.

        Returns:
            Start timestamp in nanoseconds from `perf_counter_ns()`.
        """
        self._inner_tokens.append(self.inner.on_stage_start(name))
        return perf_counter_ns()

    def on_stage_end(mut self, name: StaticString, token: Int):
        """Capture end timestamp and append a `TraceSpan`.

        Args:
            name: Stage label.
            token: Start timestamp returned by `on_stage_start`.
        """
        var end_ns = perf_counter_ns()
        var inner_token = (
            self._inner_tokens.pop() if len(self._inner_tokens) > 0 else 0
        )
        self.inner.on_stage_end(name, inner_token)
        self.spans.append(TraceSpan(name, token, end_ns))

    def record_span(
        mut self, name: StaticString, start_ns: Int, end_ns: Int
    ) __accesses(mut self.inner, mut self.spans):
        """Append a pre-measured span from a parallel branch.

        Args:
            name: Stage label.
            start_ns: Branch start timestamp in nanoseconds.
            end_ns: Branch end timestamp in nanoseconds.
        """
        self.inner.record_span(name, start_ns, end_ns)
        self.spans.append(TraceSpan(name, start_ns, end_ns))

    def clear(mut self):
        """Clear all previously recorded spans and internal token state."""
        self.spans.clear()
        self._inner_tokens.clear()

    def total_duration_ns(self) -> Int:
        """Return the sum of durations across all recorded spans.

        Returns:
            Total recorded stage duration in nanoseconds.
        """
        var total = 0
        for span in self.spans:
            total += span.duration_ns()
        return total

    def format_report(self) -> String:
        """Format recorded spans as a multi-line human-readable summary.

        Returns:
            Newline-separated report of stage names and durations.
        """
        var lines = List[String]()
        for span in self.spans:
            lines.append(String(span))
        return "\n".join(lines)
