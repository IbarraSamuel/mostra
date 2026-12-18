"""Dataflow combinators for runtime Mojo pipelines.

Provides composable building blocks that plug directly into `|` and `&`:

- `Id` / `identity`: Pass-through identity stage (`T -> T`).
- `Select` / `select`: Extract element `Idx` from a `Tuple` (`Tuple[*Ts] -> Ts[Idx]`).
- `Spread` / `spread`: Unpack a `Tuple` into multi-argument functions.
- `Zip` / `zip_stages`: Parallel product (`(I1, I2, ...) -> (O1, O2, ...)`).
- `Map` / `map_stage`: Dynamic parallel map over `List[I] -> List[O]`.
- `Branch` / `branch`: Predicate-driven conditional routing (`on_true` vs `on_false`).
"""

from std.benchmark import keep
from std.builtin.rebind import downcast
from std.builtin.variadics import _create_dynamic_pack
from std.memory import OpaquePointer
from std.reflection import reflect
from std.time import perf_counter_ns

from .._internal.runtime import uninitialized_storage
from ..executors import BoundedExecutor, DefaultExecutor, Executor
from . import ComposableStage, Stage, StageToOut, StageToPtr

comptime _CopyMovStageVal = Copyable & Deinitable


# ===----------------------------------------------------------------------=== #
# Id (Identity Stage)
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct Id[T: _CopyMovStageVal](ComposableStage, Copyable, Movable):
    """Identity stage returning a copy of its input unchanged.

    Parameters:
        T: Value type passed through unchanged.
    """

    comptime I = Self.T
    """Input type."""
    comptime O = Self.T
    """Output type."""

    @always_inline
    def __call__(self, arg: Self.I) -> Self.O:
        """Return a copy of `arg`.

        Args:
            arg: Input value.

        Returns:
            Copy of `arg`.
        """
        return arg.copy()


def identity[T: _CopyMovStageVal]() -> Id[T]:
    """Create an identity stage for type `T`.

    Parameters:
        T: Value type passed through unchanged.

    Returns:
        An `Id[T]` stage conforming to `ComposableStage`.
    """
    return Id[T]()


# ===----------------------------------------------------------------------=== #
# Select (Tuple Element Projection)
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct Select[Idx: Int, *Ts: _CopyMovStageVal](
    ComposableStage, Copyable, Movable
) where (Idx >= 0 and Idx < Ts.length):
    """Extract element `Idx` from a `Tuple[*Ts]`.

    Parameters:
        Idx: Zero-based tuple element index.
        Ts: Tuple element types.
    """

    comptime I = Tuple[*Self.Ts]
    """Tuple input type."""
    comptime O = Self.Ts[Self.Idx]
    """Projected element type."""

    @always_inline
    def __call__(self, arg: Self.I) -> Self.O:
        """Return a copy of `arg[Idx]`.

        Args:
            arg: Input tuple.

        Returns:
            Projected element `arg[Idx]`.
        """
        return arg[Self.Idx].copy()


def select[Idx: Int, *Ts: _CopyMovStageVal]() -> Select[
    Idx, *Ts
] where (Idx >= 0 and Idx < Ts.length):
    """Create a tuple projection stage extracting element `Idx`.

    Parameters:
        Idx: Zero-based tuple element index.
        Ts: Tuple element types.

    Returns:
        A `Select[Idx, *Ts]` stage conforming to `ComposableStage`.
    """
    return Select[Idx, *Ts]()


# ===----------------------------------------------------------------------=== #
# Spread (Tuple Unpacking Adapters)
# ===----------------------------------------------------------------------=== #


@fieldwise_init("implicit")
struct Spread[
    Out: Movable & Deinitable,
    *ArgTypes: Movable & Deinitable,
](ComposableStage, Copyable, Movable):
    """Unpack a `Tuple[*ArgTypes]` into a multi-argument function.

    Parameters:
        Out: Output type.
        ArgTypes: Argument types unpacked from the input tuple.
    """

    comptime I = Tuple[*Self.ArgTypes]
    """Tuple input type unpacked into positional arguments."""
    comptime O = Self.Out
    """Output type."""

    var func: def(*args: *Self.ArgTypes) thin -> Self.Out
    """Wrapped multi-argument function pointer."""

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        """Unpack `arg` and invoke `self.func(*args)`.

        Args:
            arg: Input tuple matching `Self.ArgTypes`.

        Returns:
            Result of calling `self.func` with the unpacked tuple elements.
        """

        def get_ptr[
            idx: Int
        ]() {imm} -> Pointer[Self.ArgTypes[idx], MutUnsafeAnyOrigin]:
            return (
                Pointer(to=arg[idx])
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUnsafeAnyOrigin]()
            )

        var pack = _create_dynamic_pack[Self.ArgTypes](get_ptr)
        var res = self.func(*pack)
        keep(arg)
        return res^


def spread[
    Out: Movable & Deinitable,
    *ArgTypes: Movable & Deinitable,
](func: def(*args: *ArgTypes) thin -> Out) -> Spread[Out, *ArgTypes]:
    """Lift a multi-argument function into a `ComposableStage` taking a `Tuple`.

    Parameters:
        Out: Return type.
        ArgTypes: Argument types accepted by `func`.

    Args:
        func: Multi-argument thin function pointer.

    Returns:
        A `Spread` stage unpacking `Tuple[*ArgTypes]` into `func`.
    """
    return Spread(func)


# ===----------------------------------------------------------------------=== #
# Zip (Parallel Product: (I1, I2, ...) -> (O1, O2, ...))
# ===----------------------------------------------------------------------=== #


comptime _StageInIsMovableDeinit[s: Stage] = conforms_to(
    s.I, Movable
) and conforms_to(s.I, Deinitable)

comptime _AllStageInputsMovableDeinit[
    elems: TypeList[Trait=Stage, _]
] = elems.all[_StageInIsMovableDeinit]()

comptime _StageIn[t: Stage]: Movable & Deinitable = downcast[
    t.I, Movable & Deinitable
]


@fieldwise_init
struct _ZipForkCtx[
    TasksType: AnyType,
    InType: AnyType,
    OutType: AnyType,
    tasks_orig: ImmOrigin,
    in_orig: ImmOrigin,
    out_orig: MutOrigin,
    starts_orig: MutOrigin,
    ends_orig: MutOrigin,
](TrivialRegisterPassable):
    var tasks_ptr: Pointer[Self.TasksType, Self.tasks_orig]
    var in_ptr: Pointer[Self.InType, Self.in_orig]
    var out_ptr: Pointer[Self.OutType, Self.out_orig]
    var starts_ptr: Pointer[Int, Self.starts_orig]
    var ends_ptr: Pointer[Int, Self.ends_orig]


struct Zip[origin: ImmOrigin, //, *stages: Stage](ComposableStage) where (
    stages.length >= 2 and _AllStageInputsMovableDeinit[stages]
):
    """Parallel product executing `stages[i](arg[i])` concurrently for all `i`.

    Supports arbitrary arity `K >= 2` and non-copyable `Movable & Deinitable`
    input/output types via placement initialization and `Executor.fork_join`.

    Parameters:
        origin: Combined origin of all referenced stages.
        stages: Branch stages applied element-wise to the input tuple.
    """

    comptime InElems = Self.stages.Map[_StageIn]()
    """Input types of all branches."""
    comptime ResElems = Self.stages.Map[StageToOut]()
    """Result types of all branches."""
    comptime PtrElems = Self.stages.Map[StageToPtr[Self.origin, _]]()
    """Pointer types to all branch stages."""
    comptime I = Tuple[*Self.InElems]
    """Tuple input `(stages[0].I, ..., stages[K-1].I)`."""
    comptime O = Tuple[*Self.ResElems]
    """Tuple output `(stages[0].O, ..., stages[K-1].O)`."""
    comptime Tasks = Tuple[*Self.PtrElems]
    """Tuple storing pointers to all branch stages."""

    var tasks: Self.Tasks
    """Pointers to all zipped stages."""

    def __init__(
        out self: Zip[origin=callables.origin, *Self.stages],
        *callables: *Self.stages,
    ) where (
        Self.stages.length >= 2 and _AllStageInputsMovableDeinit[Self.stages]
    ):
        """Initialize from variadic stage references.

        Args:
            callables: Variadic references to stages applied to each tuple slot.
        """
        self.tasks = uninitialized_storage[type_of(self.tasks)]()
        comptime for i in range(Self.stages.length):
            comptime ti = type_of(self.tasks[i])
            Pointer(to=self.tasks[i]).unsafe_write(
                rebind_var[ti](Pointer(to=callables[i]))
            )

    @staticmethod
    def _branch_trampoline[
        tasks_orig: ImmOrigin,
        in_orig: ImmOrigin,
        out_orig: MutOrigin,
        starts_orig: MutOrigin,
        ends_orig: MutOrigin,
        tracing: Bool,
    ](idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]):
        var cptr = raw_ctx.unsafe_bitcast[
            _ZipForkCtx[
                Self.Tasks,
                Self.I,
                Self.O,
                tasks_orig,
                in_orig,
                out_orig,
                starts_orig,
                ends_orig,
            ]
        ]()
        comptime N = Self.stages.length
        comptime for i in range(N):
            if idx == i:
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref task_i = rebind[
                    Pointer[Self.stages[i], origin=Self.origin]
                ](cptr[].tasks_ptr[][i])
                ref in_val = rebind[Self.stages[i].I](cptr[].in_ptr[][i])
                var out_elem_ptr = Pointer(to=cptr[].out_ptr[][i])
                comptime if tracing:
                    cptr[].starts_ptr.unsafe_offset(i)[] = perf_counter_ns()
                    out_elem_ptr.unsafe_bitcast[to]().unsafe_write(
                        rebind_var[to](task_i[](in_val))
                    )
                    cptr[].ends_ptr.unsafe_offset(i)[] = perf_counter_ns()
                else:
                    out_elem_ptr.unsafe_bitcast[to]().unsafe_write(
                        rebind_var[to](task_i[](in_val))
                    )
                return

    def __call__(self, arg: Self.I) -> Self.O:
        """Execute all stages concurrently on their respective tuple elements.

        Args:
            arg: Input tuple `(in0, in1, ...)`.

        Returns:
            Output tuple `(stages[0](in0), stages[1](in1), ...)`.
        """
        var exec = DefaultExecutor()
        return self.run_with(exec, arg)

    def run_with[E: Executor](self, mut exec: E, arg: Self.I) -> Self.O:
        """Execute this parallel product using executor `exec`.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and tracing.
            arg: Input tuple `(in0, in1, ...)`.

        Returns:
            Output tuple `(stages[0](in0), stages[1](in1), ...)`.
        """
        var out = uninitialized_storage[Self.O]()
        comptime N = Self.stages.length
        comptime if not E.IS_PARALLEL:
            comptime for i in range(N):
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref task_i = rebind[
                    Pointer[Self.stages[i], origin=Self.origin]
                ](self.tasks[i])
                ref in_val = rebind[Self.stages[i].I](arg[i])
                Pointer(to=out[i]).unsafe_bitcast[to]().unsafe_write(
                    rebind_var[to](task_i[].run_with(exec, in_val))
                )
            return out^
        else:
            comptime if E.IS_BOUNDED:
                if exec.concurrency_limit() == 1:
                    comptime for i in range(N):
                        comptime to = downcast[Self.O.Ts[i], Movable]
                        ref task_i = rebind[
                            Pointer[Self.stages[i], origin=Self.origin]
                        ](self.tasks[i])
                        ref in_val = rebind[Self.stages[i].I](arg[i])
                        Pointer(to=out[i]).unsafe_bitcast[to]().unsafe_write(
                            rebind_var[to](task_i[].run_with(exec, in_val))
                        )
                    return out^

            var tasks_ptr = Pointer(to=self.tasks)
            var in_ptr = Pointer(to=arg)
            var out_ptr = Pointer(to=out)
            comptime if E.IS_TRACING:
                var starts = Array[Int, N](fill=0)
                var ends = Array[Int, N](fill=0)
                var starts_ptr = starts.unsafe_ptr()
                var ends_ptr = ends.unsafe_ptr()
                var ctx = _ZipForkCtx(
                    tasks_ptr, in_ptr, out_ptr, starts_ptr, ends_ptr
                )
                var raw = (
                    Pointer(to=ctx)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                exec.fork_join[
                    N,
                    Self._branch_trampoline[
                        type_of(tasks_ptr).origin,
                        type_of(in_ptr).origin,
                        type_of(out_ptr).origin,
                        type_of(starts_ptr).origin,
                        type_of(ends_ptr).origin,
                        True,
                    ],
                ](raw)
                keep(arg)
                keep(self)
                keep(ctx)
                keep(starts)
                keep(ends)
                comptime for i in range(N):
                    exec.record_span(
                        reflect[Self.stages[i]].name(), starts[i], ends[i]
                    )
                return out^
            else:
                var dummy_s = 0
                var dummy_e = 0
                var s_ptr = Pointer(to=dummy_s)
                var e_ptr = Pointer(to=dummy_e)
                var ctx = _ZipForkCtx(
                    tasks_ptr, in_ptr, out_ptr, s_ptr, e_ptr
                )
                var raw = (
                    Pointer(to=ctx)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                exec.fork_join[
                    N,
                    Self._branch_trampoline[
                        type_of(tasks_ptr).origin,
                        type_of(in_ptr).origin,
                        type_of(out_ptr).origin,
                        type_of(s_ptr).origin,
                        type_of(e_ptr).origin,
                        False,
                    ],
                ](raw)
                keep(arg)
                keep(self)
                keep(ctx)
                return out^


def zip_stages[
    *stages: Stage,
](
    *callables: *stages,
    out final: Zip[origin=callables.origin, *stages],
) where (stages.length >= 2 and _AllStageInputsMovableDeinit[stages]):
    """Create a variadic parallel product stage `(I1, I2, ...) -> (O1, O2, ...)`.

    Parameters:
        stages: Stage types applied to each element of the input tuple.

    Args:
        callables: Two or more stages to execute concurrently.

    Returns:
        A `Zip` stage conforming to `ComposableStage`.
    """
    final = uninitialized_storage[type_of(final)]()
    comptime for i in range(stages.length):
        comptime ti = type_of(final.tasks[i])
        Pointer(to=final.tasks[i]).unsafe_write(
            rebind_var[ti](Pointer(to=callables[i]))
        )


# ===----------------------------------------------------------------------=== #
# Map (Dynamic Parallel Map over List[I] -> List[O])
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _MapCtx[
    origin: ImmOrigin,
    Inner: Stage,
    InElem: _CopyMovStageVal,
    OutElem: _CopyMovStageVal,
](TrivialRegisterPassable):
    var stage_ptr: Pointer[Self.Inner, Self.origin]
    var in_base: Pointer[Self.InElem, ImmUntrackedOrigin]
    var out_base: Pointer[Self.OutElem, MutUntrackedOrigin]


def _map_range_fn[
    origin: ImmOrigin,
    Inner: Stage,
    InElem: _CopyMovStageVal,
    OutElem: _CopyMovStageVal,
](start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]):
    var c = raw_ctx.unsafe_bitcast[
        _MapCtx[origin, Inner, InElem, OutElem]
    ]()[]
    for idx in range(start, end):
        var res = c.stage_ptr[](rebind[Inner.I](c.in_base[unsafe_offset=idx]))
        c.out_base.unsafe_offset(idx).unsafe_write(rebind_var[OutElem](res^))


struct Map[origin: ImmOrigin, //, Inner: Stage](ComposableStage) where (
    conforms_to(Inner.I, Copyable)
    and conforms_to(Inner.I, Movable)
    and conforms_to(Inner.I, Deinitable)
    and conforms_to(Inner.O, Copyable)
    and conforms_to(Inner.O, Movable)
    and conforms_to(Inner.O, Deinitable)
):
    """Dynamic parallel map applying `Inner` to each element of `List[Inner.I]`.

    Preserves input element order in the returned `List[Inner.O]`. Optional
    `max_concurrency` caps concurrent workers (`0` = unbounded) and `grain_size`
    controls the minimum range size dispatched per parallel task.

    Parameters:
        origin: Origin of the wrapped stage reference.
        Inner: Element-wise stage type.
    """

    comptime _ElemIn = downcast[Self.Inner.I, _CopyMovStageVal]
    comptime _ElemOut = downcast[Self.Inner.O, _CopyMovStageVal]
    comptime I = List[Self._ElemIn]
    """Input list type."""
    comptime O = List[Self._ElemOut]
    """Output list type."""

    var inner: Pointer[Self.Inner, Self.origin]
    """Pointer to the per-element stage."""
    var max_concurrency: Int
    """Maximum concurrent workers (`0` = unbounded)."""
    var grain_size: Int
    """Minimum sub-range size per parallel task (clamped to `>= 1`)."""

    def __init__(
        out self,
        ref[Self.origin] inner: Self.Inner,
        max_concurrency: Int = 0,
        grain_size: Int = 1,
    ):
        """Initialize a dynamic parallel map stage.

        Args:
            inner: Stage to execute on every input element.
            max_concurrency: Optional concurrency cap (`0` for unbounded).
            grain_size: Minimum range size per task (`<= 0` treated as `1`).
        """
        self.inner = Pointer(to=inner)
        self.max_concurrency = max_concurrency if max_concurrency > 0 else 0
        self.grain_size = grain_size if grain_size > 0 else 1

    def _run_sequential(self, arg: Self.I) -> Self.O:
        var n = len(arg)
        var out = Self.O(capacity=n)
        for i in range(n):
            var r = self.inner[](rebind[Self.Inner.I](arg[i]))
            out.append(rebind_var[Self._ElemOut](r^))
        return out^

    def _run_parallel[E: Executor](self, mut exec: E, arg: Self.I) -> Self.O:
        var n = len(arg)
        if n == 0:
            return Self.O()
        if n == 1:
            return self._run_sequential(arg)

        var results = Self.O(unsafe_uninit_length=n)
        var in_base = (
            arg.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        var out_base = results.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var ctx = _MapCtx[
            Self.origin, Self.Inner, Self._ElemIn, Self._ElemOut
        ](self.inner, in_base, out_base)
        var raw_ctx = (
            Pointer(to=ctx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        exec.parallel_for[
            _map_range_fn[
                Self.origin, Self.Inner, Self._ElemIn, Self._ElemOut
            ]
        ](n, self.grain_size, raw_ctx)
        keep(arg)
        keep(self)
        keep(ctx)
        return results^

    def __call__(self, arg: Self.I) -> Self.O:
        """Apply `inner` to every element of `arg` concurrently.

        Args:
            arg: Input list of elements.

        Returns:
            Output list of transformed elements in original order.
        """
        var n = len(arg)
        if n == 0:
            return Self.O()
        if self.max_concurrency == 1 or n == 1:
            return self._run_sequential(arg)
        if self.max_concurrency > 0:
            var bounded = BoundedExecutor(self.max_concurrency)
            return self._run_parallel(bounded, arg)
        var exec = DefaultExecutor()
        return self._run_parallel(exec, arg)

    def run_with[E: Executor](self, mut exec: E, arg: Self.I) -> Self.O:
        """Execute this dynamic map using executor `exec`.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and tracing.
            arg: Input list of elements.

        Returns:
            Output list of transformed elements.
        """
        var token = exec.on_stage_start(reflect[Self].name())
        var n = len(arg)
        if n == 0:
            exec.on_stage_end(reflect[Self].name(), token)
            return Self.O()

        comptime if not E.IS_PARALLEL:
            var out = Self.O(capacity=n)
            for i in range(n):
                var r = self.inner[].run_with(
                    exec, rebind[Self.Inner.I](arg[i])
                )
                out.append(rebind_var[Self._ElemOut](r^))
            exec.on_stage_end(reflect[Self].name(), token)
            return out^
        else:
            var exec_limit = exec.concurrency_limit()
            if self.max_concurrency == 1 or exec_limit == 1 or n == 1:
                var res = self._run_sequential(arg)
                exec.on_stage_end(reflect[Self].name(), token)
                return res^
            if self.max_concurrency > 0 and (
                exec_limit == 0 or self.max_concurrency < exec_limit
            ):
                var bounded = BoundedExecutor(self.max_concurrency)
                var res = self._run_parallel(bounded, arg)
                exec.on_stage_end(reflect[Self].name(), token)
                return res^
            var res = self._run_parallel(exec, arg)
            exec.on_stage_end(reflect[Self].name(), token)
            return res^


def map_stage[
    origin: ImmOrigin, //, Inner: Stage
](
    ref[origin] inner: Inner, max_concurrency: Int = 0, grain_size: Int = 1
) -> Map[origin=origin, Inner] where (
    conforms_to(Inner.I, Copyable)
    and conforms_to(Inner.I, Movable)
    and conforms_to(Inner.I, Deinitable)
    and conforms_to(Inner.O, Copyable)
    and conforms_to(Inner.O, Movable)
    and conforms_to(Inner.O, Deinitable)
):
    """Lift a stage `I -> O` into a parallel `Map` stage `List[I] -> List[O]`.

    Parameters:
        origin: Origin of `inner`.
        Inner: Element-wise stage type.

    Args:
        inner: Stage applied to every item.
        max_concurrency: Maximum concurrent workers (`0` = unbounded).
        grain_size: Minimum range size per parallel task (`<= 0` treated as `1`).

    Returns:
        A `Map` stage conforming to `ComposableStage`.
    """
    return Map(inner, max_concurrency, grain_size)


# ===----------------------------------------------------------------------=== #
# Branch (Conditional Routing)
# ===----------------------------------------------------------------------=== #


struct Branch[
    O1: ImmOrigin,
    O2: ImmOrigin,
    //,
    TrueStage: Stage,
    FalseStage: Stage,
](ComposableStage) where (
    TrueStage.I == FalseStage.I and TrueStage.O == FalseStage.O
):
    """Conditional router choosing between `on_true` and `on_false` via `predicate`.

    Parameters:
        O1: Origin of `on_true`.
        O2: Origin of `on_false`.
        TrueStage: Stage executed when `predicate(arg)` returns `True`.
        FalseStage: Stage executed when `predicate(arg)` returns `False`.
    """

    comptime I = Self.TrueStage.I
    """Input type."""
    comptime O = Self.TrueStage.O
    """Output type."""

    var predicate: def(Self.I) thin -> Bool
    """Routing predicate evaluated on the input."""
    var on_true: Pointer[Self.TrueStage, Self.O1]
    """Pointer to the true branch stage."""
    var on_false: Pointer[Self.FalseStage, Self.O2]
    """Pointer to the false branch stage."""

    def __init__(
        out self,
        predicate: def(Self.I) thin -> Bool,
        ref[Self.O1] on_true: Self.TrueStage,
        ref[Self.O2] on_false: Self.FalseStage,
    ):
        """Initialize a conditional branch stage.

        Args:
            predicate: Pure predicate choosing the branch.
            on_true: Stage invoked when `predicate(arg)` is `True`.
            on_false: Stage invoked when `predicate(arg)` is `False`.
        """
        self.predicate = predicate
        self.on_true = Pointer(to=on_true)
        self.on_false = Pointer(to=on_false)

    def __call__(self, arg: Self.I) -> Self.O:
        """Route `arg` to `on_true` or `on_false` based on `predicate(arg)`.

        Args:
            arg: Input argument.

        Returns:
            Output from the selected branch.
        """
        if self.predicate(arg):
            return self.on_true[](arg)
        return rebind_var[Self.O](
            self.on_false[](rebind[Self.FalseStage.I](arg))
        )

    def run_with[E: Executor](self, mut exec: E, arg: Self.I) -> Self.O:
        """Route `arg` to the selected branch and execute it with `exec`.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and tracing.
            arg: Input argument.

        Returns:
            Output from the selected branch.
        """
        if self.predicate(arg):
            return self.on_true[].run_with(exec, arg)
        return rebind_var[Self.O](
            self.on_false[].run_with(exec, rebind[Self.FalseStage.I](arg))
        )


def branch[
    In: AnyType,
    O1: ImmOrigin,
    O2: ImmOrigin,
    //,
    TrueStage: Stage,
    FalseStage: Stage,
](
    predicate: def(In) thin -> Bool,
    ref[O1] on_true: TrueStage,
    ref[O2] on_false: FalseStage,
) -> Branch[O1=O1, O2=O2, TrueStage, FalseStage] where (
    In == TrueStage.I
    and TrueStage.I == FalseStage.I
    and TrueStage.O == FalseStage.O
):
    """Create a conditional `Branch` routing stage.

    Parameters:
        In: Predicate input type (must match `TrueStage.I`).
        O1: Origin of `on_true`.
        O2: Origin of `on_false`.
        TrueStage: Stage executed when `predicate(arg)` is `True`.
        FalseStage: Stage executed when `predicate(arg)` is `False`.

    Args:
        predicate: Function returning `True` or `False` for the input.
        on_true: Stage executed on `True`.
        on_false: Stage executed on `False`.

    Returns:
        A `Branch` stage conforming to `ComposableStage`.
    """
    return Branch(
        rebind[def(TrueStage.I) thin -> Bool](predicate), on_true, on_false
    )


# ===----------------------------------------------------------------------=== #
# Bounded-Memory Streaming Batch Execution
# ===----------------------------------------------------------------------=== #


trait OutputSink:
    """Consumer receiving streamed outputs from `stream_map` in input order."""

    comptime Item: Movable
    """Item type delivered to `on_item`."""

    def on_item(mut self, var item: Self.Item):
        """Consume one produced output item.

        Args:
            item: Produced output item in original input order.
        """
        ...


@fieldwise_init
struct _StreamWindowCtx[
    S: Stage,
    InElem: _CopyMovStageVal,
    OutElem: _CopyMovStageVal,
](TrivialRegisterPassable) where (S.I == InElem and S.O == OutElem):
    var stage_ptr: Pointer[Self.S, ImmUntrackedOrigin]
    var in_base: Pointer[Self.InElem, ImmUntrackedOrigin]
    var slots_base: Pointer[Optional[Self.OutElem], MutUntrackedOrigin]


def _stream_range_fn[
    S: Stage,
    InElem: _CopyMovStageVal,
    OutElem: _CopyMovStageVal,
](start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]) where (
    S.I == InElem and S.O == OutElem
):
    var c = raw_ctx.unsafe_bitcast[
        _StreamWindowCtx[S, InElem, OutElem]
    ]()[]
    for j in range(start, end):
        var res = c.stage_ptr[](rebind[S.I](c.in_base[unsafe_offset=j]))
        c.slots_base.unsafe_offset(j)[] = rebind_var[OutElem](res^)


def stream_map_with[
    E: Executor,
    S: Stage,
    InElem: _CopyMovStageVal,
    OutElem: _CopyMovStageVal,
    Sink: OutputSink,
](
    mut exec: E,
    stage: S,
    items: List[InElem],
    max_in_flight: Int,
    mut sink: Sink,
) where (S.I == InElem and S.O == OutElem and Sink.Item == OutElem):
    """Execute `stage` across `items` in bounded parallel windows using `exec`.

    Parameters:
        E: Executor strategy type.
        S: Element-wise stage type.
        InElem: Input item type (must match `S.I`).
        OutElem: Output item type (must match `S.O`).
        Sink: Consumer type implementing `OutputSink` for `OutElem`.

    Args:
        exec: Executor controlling parallel window execution.
        stage: Stage applied to each input item.
        items: Input items to process.
        max_in_flight: Maximum concurrent tasks per window (`<= 1` runs sequentially).
        sink: Output consumer receiving items in input order.
    """
    var n = len(items)
    if n == 0:
        return

    comptime if not E.IS_PARALLEL:
        for i in range(n):
            var r = stage.run_with(exec, rebind[S.I](items[i]))
            sink.on_item(rebind_var[Sink.Item](r^))
        return
    else:
        if max_in_flight <= 1 or exec.concurrency_limit() == 1 or n == 1:
            for i in range(n):
                var r = stage(rebind[S.I](items[i]))
                sink.on_item(rebind_var[Sink.Item](r^))
            return

        var window = min(max_in_flight, n)
        var stage_ptr = Pointer(to=stage).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        var slots = List[Optional[OutElem]](length=window, fill=None)
        var slots_base = slots.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var items_base = (
            items.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        var offset = 0
        while offset < n:
            var count = min(window, n - offset)
            if count == 1:
                var r = stage(rebind[S.I](items[offset]))
                sink.on_item(rebind_var[Sink.Item](r^))
                offset += 1
                continue
            var ctx = _StreamWindowCtx[S, InElem, OutElem](
                stage_ptr,
                items_base.unsafe_offset(offset),
                slots_base,
            )
            var raw_ctx = (
                Pointer(to=ctx)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            exec.parallel_for[_stream_range_fn[S, InElem, OutElem]](
                count, 1, raw_ctx
            )
            keep(items)
            keep(stage)
            keep(slots)
            keep(ctx)
            for j in range(count):
                if slots[j]:
                    var item = slots[j].unsafe_take()
                    sink.on_item(rebind_var[Sink.Item](item^))
            offset += count


def stream_map[
    S: Stage,
    InElem: _CopyMovStageVal,
    OutElem: _CopyMovStageVal,
    Sink: OutputSink,
](
    stage: S,
    items: List[InElem],
    max_in_flight: Int,
    mut sink: Sink,
) where (S.I == InElem and S.O == OutElem and Sink.Item == OutElem):
    """Execute `stage` across `items` in bounded parallel windows, streaming results to `sink`.

    Unlike `Map`, which buffers all `len(items)` outputs in a single `List`,
    `stream_map` bounds intermediate output memory to `O(max_in_flight)` by
    delivering each completed window to `sink.on_item(...)` in input order
    before starting the next window.

    Parameters:
        S: Element-wise stage type.
        InElem: Input item type (must match `S.I`).
        OutElem: Output item type (must match `S.O`).
        Sink: Consumer type implementing `OutputSink` for `OutElem`.

    Args:
        stage: Stage applied concurrently to each input item.
        items: Input items to process.
        max_in_flight: Maximum concurrent tasks per window (`<= 1` runs sequentially).
        sink: Output consumer receiving items in input order.
    """
    var exec = DefaultExecutor()
    stream_map_with[DefaultExecutor, S, InElem, OutElem, Sink](
        exec, stage, items, max_in_flight, sink
    )

