"""Optional MAX CPU `DeviceContext` executor backend for Mostra.

Kept outside `src/mostra/` so the core `mostra` package remains strictly `std`-only and
builds cleanly in environments without MAX installed. Import via
`from extras.max_backend import MaxDeviceExecutor` with `-I <project_root>`.

Uses Modular's optional MAX SDK (`max.algorithm`, `max.gpu.host`). Portions of
MAX are governed by the MAX License (https://www.modular.com/legal/max-license)
and the Apache License 2.0 with LLVM Exceptions; see `NOTICE` for details.
"""

from std.memory import OpaquePointer
from max.algorithm import parallelize
from max.gpu.host import DeviceContext
from mostra.executors import Executor


struct MaxDeviceExecutor(Executor, Copyable, Movable):
    """Executor backed by a cached MAX `DeviceContext.CPU` and `max.algorithm.parallelize`."""

    comptime IS_PARALLEL: Bool = True
    """Executes parallel branches and ranges concurrently on MAX's CPU runtime."""
    comptime IS_TRACING: Bool = False
    """Disables tracing code paths at compile time."""
    comptime IS_BOUNDED: Bool = False
    """Unbounded pool dispatch on MAX's CPU DeviceContext."""
    comptime SUPPORTS_CANCELLATION: Bool = False
    """Does not propagate cooperative cancellation tokens."""

    var cpu_ctx: DeviceContext.CPU
    """Cached MAX CPU `DeviceContext` used to dispatch parallel work."""

    def __init__(out self):
        """Initialize with a cached `DeviceContext.cpu()` instance."""
        self.cpu_ctx = DeviceContext.cpu()

    def __init__(out self, cpu_ctx: DeviceContext.CPU):
        """Initialize with an explicit `DeviceContext.CPU` instance.

        Args:
            cpu_ctx: MAX CPU `DeviceContext` to use for dispatch.
        """
        self.cpu_ctx = cpu_ctx

    def fork_join[
        N: Int,
        branch_fn: def(Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](mut self, ctx: OpaquePointer[MutUntrackedOrigin]):
        """Execute `N` parallel branches via `max.algorithm.parallelize`.

        Parameters:
            N: Compile-time number of branches to execute.
            branch_fn: Thin branch entrypoint taking `(branch_idx, ctx)`.

        Args:
            ctx: Opaque caller-owned context pointer forwarded to `branch_fn`.
        """
        comptime if N <= 0:
            return
        elif N == 1:
            branch_fn(0, ctx)
        else:

            def _run_branch(idx: Int) {imm ctx}:
                branch_fn(idx, ctx)

            parallelize(_run_branch, N, N, self.cpu_ctx)

    def parallel_for[
        range_fn: def(Int, Int, OpaquePointer[MutUntrackedOrigin]) thin -> None,
    ](
        mut self,
        total: Int,
        grain_size: Int,
        ctx: OpaquePointer[MutUntrackedOrigin],
    ):
        """Execute `[0, total)` via `max.algorithm.parallelize` on `self.cpu_ctx`.

        Parameters:
            range_fn: Thin range entrypoint taking `(start, end, ctx)`.

        Args:
            total: Total number of work items in `[0, total)`.
            grain_size: Minimum sub-range size per task.
            ctx: Opaque caller-owned context pointer forwarded to `range_fn`.
        """
        if total <= 0:
            return
        var eff_grain = grain_size if grain_size > 0 else 1
        var num_chunks = (total + eff_grain - 1) // eff_grain
        if num_chunks <= 1:
            range_fn(0, total, ctx)
            return

        def _run_chunk(chunk_idx: Int) {imm ctx, imm eff_grain, imm total}:
            var start = chunk_idx * eff_grain
            var end = min(start + eff_grain, total)
            if start < end:
                range_fn(start, end, ctx)

        parallelize(_run_chunk, num_chunks, self.cpu_ctx)

    def concurrency_limit(self) -> Int:
        """Return `0` (unbounded MAX CPU runtime concurrency).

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
