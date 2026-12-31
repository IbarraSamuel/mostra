"""Closure stage adapters for capturing functions in Mostra pipelines.

Provides `ClosureStage` / `stage(...)` for infallible `ComposableStage`
pipelines and `RaisingClosureStage` / `raising_stage(...)` for fallible
`ComposableFallibleStage` pipelines, allowing `{imm}` capturing Mojo closures
to compose directly with `|` and `&` with zero heap allocation.
"""

from . import ComposableStage
from .fallible import ComposableFallibleStage


struct ClosureStage[
    o: ImmOrigin,
    //,
    In: AnyType,
    Out: Movable & Deinitable,
    F: def(In) -> Out,
](ComposableStage, Movable):
    """Borrowed wrapper turning any capturing closure into a `ComposableStage`.

    Stores an immutable pointer with origin `o` to the caller's closure value,
    supporting `{imm}` captures and plain `def` functions with zero copies or
    heap allocations.

    Parameters:
        o: Origin of the borrowed closure.
        In: Closure input type.
        Out: Closure return type.
        F: Concrete closure or function type conforming to `def(In) -> Out`.
    """

    comptime I = Self.In
    """Input type."""
    comptime O = Self.Out
    """Output type."""

    var func: Pointer[Self.F, Self.o]
    """Immutable pointer to the borrowed closure."""

    def __init__(out self, ref[Self.o] func: Self.F):
        """Initialize a `ClosureStage` borrowing `func`.

        Args:
            func: Reference to the closure or function to invoke.
        """
        self.func = Pointer(to=func)

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        """Invoke the borrowed closure with `arg`.

        Args:
            arg: Input argument.

        Returns:
            Result produced by `self.func[](arg)`.
        """
        return self.func[](arg)


def stage[
    In: AnyType,
    Out: Movable & Deinitable,
    o: ImmOrigin,
](ref[o] func: Some[def(In) -> Out]) -> ClosureStage[
    o=o, In, Out, type_of(func)
]:
    """Lift a capturing Mojo closure into a `ComposableStage`.

    Parameters:
        In: Closure input type.
        Out: Closure output type.
        o: Borrowed origin of `func`.

    Args:
        func: Capturing closure or function conforming to `def(In) -> Out`.

    Returns:
        A `ClosureStage` borrowing `func` that composes with `|` and `&`.
    """
    return ClosureStage[o=o, In, Out, type_of(func)](func)


struct RaisingClosureStage[
    o: ImmOrigin,
    //,
    In: AnyType,
    Out: Movable & Deinitable,
    F: def(In) raises -> Out,
](ComposableFallibleStage, Movable):
    """Borrowed wrapper turning a raising closure into a `ComposableFallibleStage`.

    Stores an immutable pointer with origin `o` to the caller's raising closure,
    supporting `{imm}` captures with zero copies or heap allocations.

    Parameters:
        o: Origin of the borrowed raising closure.
        In: Closure input type.
        Out: Closure return type.
        F: Concrete closure or function type conforming to `def(In) raises -> Out`.
    """

    comptime I = Self.In
    """Input type."""
    comptime O = Self.Out
    """Output type."""

    var func: Pointer[Self.F, Self.o]
    """Immutable pointer to the borrowed raising closure."""

    def __init__(out self, ref[Self.o] func: Self.F):
        """Initialize a `RaisingClosureStage` borrowing `func`.

        Args:
            func: Reference to the raising closure or function to invoke.
        """
        self.func = Pointer(to=func)

    @inline(.always)
    def __call__(self, arg: Self.I) raises -> Self.O:
        """Invoke the borrowed raising closure with `arg`.

        Args:
            arg: Input argument.

        Returns:
            Result produced by `self.func[](arg)`.

        Raises:
            Error: Any error raised by `self.func[]`.
        """
        return self.func[](arg)


def raising_stage[
    In: AnyType,
    Out: Movable & Deinitable,
    o: ImmOrigin,
](ref[o] func: Some[def(In) raises -> Out]) -> RaisingClosureStage[
    o=o, In, Out, type_of(func)
]:
    """Lift a raising capturing Mojo closure into a `ComposableFallibleStage`.

    Parameters:
        In: Closure input type.
        Out: Closure output type.
        o: Borrowed origin of `func`.

    Args:
        func: Capturing raising closure conforming to `def(In) raises -> Out`.

    Returns:
        A `RaisingClosureStage` borrowing `func` that composes with `|` and `&`.
    """
    return RaisingClosureStage[o=o, In, Out, type_of(func)](func)
