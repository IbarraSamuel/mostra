"""Internal facade isolating Mojo's private async runtime and ownership intrinsics.

Centralizes unstable stdlib imports (`std.runtime._asyncrt`) and low-level
placement initialization helpers so compiler upgrades stay localized here.
"""

from std.runtime import (
    initialize_runtime as _initialize_runtime,
    parallelism_level as _parallelism_level,
)
from std.runtime._asyncrt import TaskGroup as _TaskGroup, _run

comptime TaskGroup = _TaskGroup
"""Re-exported Mojo async runtime `TaskGroup`."""

comptime run_coro = _run
"""Re-exported Mojo async runtime coroutine runner."""

comptime initialize_runtime = _initialize_runtime
"""Re-exported Mojo runtime initializer."""

comptime parallelism_level = _parallelism_level
"""Re-exported Mojo runtime worker parallelism query."""


@always_inline
def uninitialized_storage[T: AnyType](out value: T):
    """Allocate an uninitialized output slot marked initialized for placement writes.

    Safety:
        Callers must initialize every field/element of `value` before reading or
        destroying it.

    Parameters:
        T: Storage type to mark initialized.
    """
    __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(value))
