"""Fallible (raising) runtime pipeline stages with error propagation.

Enables Mojo stages that can `raises` to compose cleanly via `|` and `&`:
- Sequential stages (`|`) short-circuit on the first error and propagate it.
- Parallel stages (`&`, flattened into one `RaisingParallel`) execute through a
  pluggable `Executor`, capture per-branch errors, destroy only initialized
  slots on partial failure, and re-raise after all branches join.
"""

from std.benchmark import keep
from std.builtin.rebind import downcast
from std.memory import OpaquePointer
from std.reflection import reflect
from std.time import perf_counter_ns

from .._internal.runtime import uninitialized_storage
from ..executors import DefaultExecutor, Executor

comptime FallibleToOut[t: FallibleStage] = t.O
"""Extract the output type of a `FallibleStage`.

Parameters:
    t: The `FallibleStage` type.
"""

comptime FallibleToPtr[
    o: ImmOrigin, t: FallibleStage
]: Movable & Deinitable = Pointer[t, origin=o]
"""Convert a `FallibleStage` type to an immutable `Pointer` with origin `o`.

Parameters:
    o: Origin of the pointer.
    t: The `FallibleStage` type.
"""

comptime FallibleInIs[T: AnyType, S: FallibleStage] = T == S.I
"""Check whether a `FallibleStage`'s input type equals `T`.

Parameters:
    T: Expected input type.
    S: Fallible stage to inspect.
"""

comptime AllSameFallibleInput[
    elems: TypeList[Trait=FallibleStage, _]
] = elems.all[FallibleInIs[elems[0].I, _]]()
"""Check whether all fallible stages in `elems` share the same input type.

Parameters:
    elems: List of fallible stages to check.
"""

comptime _concat_fallible_one[
    v1: TypeList[Trait=FallibleStage, _], v2: FallibleStage
] = TypeList._Concat[v1.values, TypeList.Of[Trait=FallibleStage, v2].values]

comptime _concat_fallible_many[
    v1: TypeList[Trait=FallibleStage, _], v2: TypeList[Trait=FallibleStage, _]
] = TypeList._Concat[v1.values, v2.values]


# TODO(MOCO-4470): Keep `FallibleStage` separate from `Stage` until Mojo's
# typed `raises E` allows binding non-raising callers to `E = Never` with zero
# overhead (currently `raises E` makes functions unconditionally raising).
trait FallibleStage:
    """Base trait for runtime pipeline stages that may raise `Error`."""

    comptime I: AnyType
    """Input type."""
    comptime O: Movable & Deinitable
    """Output type."""
    comptime _IS_PARALLEL: Bool = False
    """Internal marker distinguishing flat `RaisingParallel` stages."""

    def __call__(self, arg: Self.I) raises -> Self.O:
        """Execute this stage on `arg`, raising on failure.

        Args:
            arg: Input argument.

        Returns:
            Computed stage result.

        Raises:
            Error: If the stage fails.
        """
        ...

    def run_with[E: Executor](self, mut exec: E, arg: Self.I) raises -> Self.O:
        """Execute this stage using a pluggable `Executor`.

        Default implementation wraps `self(arg)` with `exec`'s start/end hooks.
        Composite stages (`RaisingSequence`, `RaisingParallel`, `RaisingGroup`,
        etc.) override this to propagate `exec` into child stages.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and observability.
            arg: Input argument.

        Returns:
            Computed stage result.

        Raises:
            Error: Any error raised by `self(arg)`.
        """
        var name = reflect[Self].name()
        var token = exec.on_stage_start(name)
        try:
            var res = self(arg)
            exec.on_stage_end(name, token)
            return res^
        except e:
            exec.on_stage_end(name, token)
            raise e^


trait ComposableFallibleStage(FallibleStage):
    """Mixin trait providing `|` and `&` operators for raising stages."""

    def __or__[
        so: ImmOrigin,
        oo: ImmOrigin,
        Other: FallibleStage,
    ](ref[so] self, ref[oo] other: Other) -> RaisingSequence[
        O1=so, O2=oo, T1=Self, T2=Other
    ]:
        """Pipe `self` into `other` sequentially, short-circuiting on error.

        Parameters:
            so: Origin of `self`.
            oo: Origin of `other`.
            Other: Next fallible stage type.

        Args:
            other: Next stage to execute.

        Returns:
            A `RaisingSequence` executing `self` then `other`.
        """
        comptime assert Self.O == Other.I
        return {self, other}

    def __and__[
        so: ImmOrigin,
        oo: ImmOrigin,
        Other: ComposableFallibleStage,
    ](ref[so] self, ref[oo] other: Other) -> RaisingParallel[
        origin=origin_of(so, oo), Self, Other
    ]:
        """Execute `self` and `other` concurrently on the same input.

        Parameters:
            so: Origin of `self`.
            oo: Origin of `other`.
            Other: Parallel fallible stage type.

        Args:
            other: Parallel stage.

        Returns:
            A `RaisingParallel` executing both concurrently.
        """
        comptime assert AllSameFallibleInput[
            TypeList.Of[Trait=FallibleStage, Self, Other]()
        ]
        return {self, other}

    def __and__[
        so: ImmOrigin,
        po: ImmOrigin,
        *other_elems: FallibleStage,
    ](
        ref[so] self,
        other: RaisingParallel[origin=po, *other_elems],
        out final: RaisingParallel[
            origin=origin_of(so, po),
            *_concat_fallible_many[
                TypeList.Of[Trait=FallibleStage, Self](), other_elems
            ](),
        ],
    ):
        """Combine `self` with a right-hand `RaisingParallel`, flattening associatively.

        Parameters:
            so: Origin of `self`.
            po: Origin of the right-hand `RaisingParallel` stage's referenced tasks.
            other_elems: Stages inside the right-hand `RaisingParallel` stage.

        Args:
            other: Right-hand `RaisingParallel` stage.

        Returns:
            A flat `RaisingParallel` stage containing `self` followed by `other_elems`.
        """
        comptime assert AllSameFallibleInput[
            _concat_fallible_many[
                TypeList.Of[Trait=FallibleStage, Self](), other_elems
            ]()
        ]
        final = uninitialized_storage[type_of(final)]()
        comptime t0 = type_of(final.tasks[0])
        Pointer(to=final.tasks[0]).unsafe_write(
            rebind_var[t0](Pointer(to=self))
        )
        comptime for i in range(other_elems.length):
            var ptr = rebind[Pointer[other_elems[i], po]](other.tasks[i])
            comptime ti = type_of(final.tasks[i + 1])
            Pointer(to=final.tasks[i + 1]).unsafe_write(rebind_var[ti](ptr))


struct RaisingSequence[
    O1: ImmOrigin,
    O2: ImmOrigin,
    T1: FallibleStage,
    T2: FallibleStage,
](ComposableFallibleStage):
    """Sequential composition of two raising stages.

    Parameters:
        O1: Origin of first stage.
        O2: Origin of second stage.
        T1: First fallible stage type.
        T2: Second fallible stage type.
    """

    comptime I = Self.T1.I
    """Input type of the first stage."""
    comptime O = Self.T2.O
    """Output type of the second stage."""

    var t1: Pointer[Self.T1, Self.O1]
    """Pointer to the first stage."""
    var t2: Pointer[Self.T2, Self.O2]
    """Pointer to the second stage."""

    def __init__(
        out self, ref[Self.O1] t1: Self.T1, ref[Self.O2] t2: Self.T2
    ) where Self.T1.O == Self.T2.I:
        """Initialize with references to both fallible stages.

        Args:
            t1: Reference to first stage.
            t2: Reference to second stage.
        """
        self.t1 = Pointer(to=t1)
        self.t2 = Pointer(to=t2)

    def __call__(self, arg: Self.I) raises -> Self.O:
        """Execute both stages sequentially, propagating any raised error.

        Args:
            arg: Input argument.

        Returns:
            Result of `t2`.

        Raises:
            Error: If either `t1` or `t2` fails.
        """
        var mid = self.t1[](arg)
        return self.t2[](rebind[Self.T2.I](mid))

    def run_with[E: Executor](self, mut exec: E, arg: Self.I) raises -> Self.O:
        """Execute both stages sequentially using `exec`.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and observability.
            arg: Input argument.

        Returns:
            Result of `t2`.

        Raises:
            Error: If either `t1` or `t2` fails.
        """
        var mid = self.t1[].run_with(exec, arg)
        return self.t2[].run_with(exec, rebind[Self.T2.I](mid))


struct RaisingGroup[origin: ImmOrigin, //, Inner: FallibleStage](
    ComposableFallibleStage
):
    """Opaque wrapper preventing `&` from flattening an inner `RaisingParallel`.

    Parameters:
        origin: Origin of the wrapped stage reference.
        Inner: Wrapped fallible stage type.
    """

    comptime I = Self.Inner.I
    """Input type."""
    comptime O = Self.Inner.O
    """Output type."""

    var inner: Pointer[Self.Inner, Self.origin]
    """Pointer to the wrapped stage."""

    def __init__(out self, ref[Self.origin] inner: Self.Inner):
        """Initialize around `inner`.

        Args:
            inner: Fallible stage to keep grouped.
        """
        self.inner = Pointer(to=inner)

    def __call__(self, arg: Self.I) raises -> Self.O:
        """Execute the wrapped fallible stage.

        Args:
            arg: Input argument.

        Returns:
            Output of the wrapped stage.

        Raises:
            Error: If the wrapped stage fails.
        """
        return self.inner[](arg)

    def run_with[E: Executor](self, mut exec: E, arg: Self.I) raises -> Self.O:
        """Execute the wrapped fallible stage using `exec`.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and observability.
            arg: Input argument.

        Returns:
            Output of the wrapped stage.

        Raises:
            Error: If the wrapped stage fails.
        """
        return self.inner[].run_with(exec, arg)


def raising_group[
    origin: ImmOrigin, //, Inner: FallibleStage
](ref[origin] inner: Inner) -> RaisingGroup[origin=origin, Inner]:
    """Wrap a fallible stage as an opaque group to preserve nested tuples.

    Parameters:
        origin: Origin of `inner`.
        Inner: Wrapped fallible stage type.

    Args:
        inner: Stage to wrap.

    Returns:
        Opaque `RaisingGroup` stage.
    """
    return {inner}


@fieldwise_init
struct _RaisingParallelCtx[
    TasksT: AnyType,
    InT: AnyType,
    OutT: AnyType,
](Copyable, Movable, TrivialRegisterPassable):
    var tasks_ptr: Pointer[Self.TasksT, ImmUntrackedOrigin]
    var in_ptr: Pointer[Self.InT, ImmUntrackedOrigin]
    var out_ptr: Pointer[Self.OutT, MutUntrackedOrigin]
    var errors_ptr: Pointer[Optional[String], MutUntrackedOrigin]
    var starts_ptr: Pointer[Int, MutUntrackedOrigin]
    var ends_ptr: Pointer[Int, MutUntrackedOrigin]


struct RaisingParallel[
    origin: ImmOrigin,
    //,
    *elements: FallibleStage,
](FallibleStage):
    """Flat parallel execution of raising stages with error propagation.

    Executes all branches concurrently via an `Executor`, captures any branch
    errors into per-branch slots, destroys only initialized slots on partial
    failure, and raises after all branches join if any branch failed.

    Parameters:
        origin: Combined origin of all referenced stages.
        elements: Fallible stage types to execute concurrently.
    """

    comptime I = Self.elements[0].I
    """Common input type."""
    comptime _IS_PARALLEL: Bool = True
    """Marks `RaisingParallel` for associative flattening."""
    comptime ResElems = Self.elements.Map[FallibleToOut]()
    """Result types of all branches."""
    comptime PtrElems = Self.elements.Map[FallibleToPtr[Self.origin, _]]()
    """Pointer types to all branch stages."""
    comptime O = Tuple[*Self.ResElems]
    """Flat tuple output type."""
    comptime Tasks = Tuple[*Self.PtrElems]
    """Tuple storing stage pointers."""

    var tasks: Self.Tasks
    """Pointers to all parallel fallible stages."""

    def __init__(
        out self: RaisingParallel[origin=callables.origin, *Self.elements],
        *callables: *Self.elements,
    ) where AllSameFallibleInput[Self.elements]:
        """Initialize from variadic fallible stage references.

        Args:
            callables: Variadic references to fallible stages.
        """
        self.tasks = uninitialized_storage[type_of(self.tasks)]()
        comptime for i in range(Self.elements.length):
            comptime ti = type_of(self.tasks[i])
            Pointer(to=self.tasks[i]).unsafe_write(
                rebind_var[ti](Pointer(to=callables[i]))
            )

    @staticmethod
    def _branch_trampoline[
        is_tracing: Bool,
    ](branch_idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]):
        var ctx = raw_ctx.unsafe_bitcast[
            _RaisingParallelCtx[Self.Tasks, Self.I, Self.O]
        ]()[]
        comptime N = Self.elements.length
        comptime for i in range(N):
            if branch_idx == i:
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref task_i = rebind[
                    Pointer[Self.elements[i], origin=Self.origin]
                ](ctx.tasks_ptr[][i])
                ref in_val = rebind[Self.elements[i].I](ctx.in_ptr[])
                var out_slot = Pointer(to=ctx.out_ptr[][i]).unsafe_bitcast[
                    to
                ]()
                var err_slot = ctx.errors_ptr.unsafe_offset(i)
                comptime if is_tracing:
                    var t0 = perf_counter_ns()
                    try:
                        out_slot.unsafe_write(
                            rebind_var[to](task_i[](in_val))
                        )
                    except e:
                        err_slot[] = String(e)
                    var t1 = perf_counter_ns()
                    ctx.starts_ptr.unsafe_offset(i)[] = t0
                    ctx.ends_ptr.unsafe_offset(i)[] = t1
                else:
                    try:
                        out_slot.unsafe_write(
                            rebind_var[to](task_i[](in_val))
                        )
                    except e:
                        err_slot[] = String(e)
                return

    def __call__(self, v: Self.I) raises -> Self.O:
        """Execute all branches concurrently and propagate any branch failures.

        Args:
            v: Input value broadcast to all branches.

        Returns:
            Flat tuple of branch outputs if every branch succeeds.

        Raises:
            Error: The error from a single failed branch, or a combined summary
                if multiple branches fail.
        """
        var exec = DefaultExecutor()
        return self.run_with(exec, v)

    def run_with[E: Executor](self, mut exec: E, v: Self.I) raises -> Self.O:
        """Execute all branches using executor `exec` with partial-failure cleanup.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and observability.
            v: Input value broadcast to all branches.

        Returns:
            Flat tuple of branch outputs if every branch succeeds.

        Raises:
            Error: The error from a single failed branch, or a combined summary
                if multiple branches fail.
        """
        comptime N = Self.elements.length
        var _out_tp = uninitialized_storage[Self.O]()

        comptime if N == 1:
            comptime to = downcast[Self.O.Ts[0], Movable]
            ref task_0 = rebind[Pointer[Self.elements[0], origin=Self.origin]](
                self.tasks[0]
            )
            ref in_val = rebind[Self.elements[0].I](v)
            try:
                Pointer(to=_out_tp[0]).unsafe_bitcast[to]().unsafe_write(
                    rebind_var[to](task_0[].run_with(exec, in_val))
                )
            except e:
                __mlir_op.`lit.ownership.mark_destroyed`(
                    __get_mvalue_as_litref(_out_tp)
                )
                raise e^
            return _out_tp^

        comptime if not E.IS_PARALLEL:
            comptime for i in range(N):
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref task_i = rebind[
                    Pointer[Self.elements[i], origin=Self.origin]
                ](self.tasks[i])
                ref in_value = rebind[Self.elements[i].I](v)
                try:
                    Pointer(to=_out_tp[i]).unsafe_bitcast[to]().unsafe_write(
                        rebind_var[to](task_i[].run_with(exec, in_value))
                    )
                except e:
                    # Destroy slots 0 .. i-1 that were already initialized.
                    comptime for j in range(i):
                        comptime td = downcast[Self.O.Ts[j], Deinitable]
                        Pointer(to=_out_tp[j]).unsafe_bitcast[
                            td
                        ]().unsafe_deinit_pointee()
                    __mlir_op.`lit.ownership.mark_destroyed`(
                        __get_mvalue_as_litref(_out_tp)
                    )
                    raise e^
            return _out_tp^

        var errors = Array[Optional[String], N](fill=None)
        var tasks_ptr = Pointer(to=self.tasks).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        var in_ptr = Pointer(to=v).unsafe_origin_cast[ImmUntrackedOrigin]()
        var out_ptr = Pointer(to=_out_tp).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var errors_ptr = errors.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        comptime if E.IS_TRACING:
            var starts = Array[Int, N](fill=0)
            var ends = Array[Int, N](fill=0)
            var branch_ctx = _RaisingParallelCtx[Self.Tasks, Self.I, Self.O](
                tasks_ptr=tasks_ptr,
                in_ptr=in_ptr,
                out_ptr=out_ptr,
                errors_ptr=errors_ptr,
                starts_ptr=starts.unsafe_ptr().unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                ends_ptr=ends.unsafe_ptr().unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
            )
            exec.fork_join[N, Self._branch_trampoline[True]](
                Pointer(to=branch_ctx)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            keep(branch_ctx)
            keep(starts)
            keep(ends)
            comptime for i in range(N):
                exec.record_span(
                    reflect[Self.elements[i]].name(),
                    starts[i],
                    ends[i],
                )
        else:
            var dummy_ts = 0
            var dummy_ts_ptr = Pointer(to=dummy_ts).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var branch_ctx = _RaisingParallelCtx[Self.Tasks, Self.I, Self.O](
                tasks_ptr=tasks_ptr,
                in_ptr=in_ptr,
                out_ptr=out_ptr,
                errors_ptr=errors_ptr,
                starts_ptr=dummy_ts_ptr,
                ends_ptr=dummy_ts_ptr,
            )
            exec.fork_join[N, Self._branch_trampoline[False]](
                Pointer(to=branch_ctx)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            keep(branch_ctx)
            keep(dummy_ts)

        keep(self.tasks)
        _ = Pointer(to=v)

        var error_count = 0
        for i in range(N):
            if errors[i]:
                error_count += 1

        if error_count > 0:
            var messages = List[String](capacity=error_count)
            for i in range(N):
                if case .some(msg) = errors[i]:
                    messages.append(msg)
            # Destroy only slots that succeeded; skip uninitialized slots from failed branches.
            comptime for i in range(N):
                if not errors[i]:
                    comptime td = downcast[Self.O.Ts[i], Deinitable]
                    Pointer(to=_out_tp[i]).unsafe_bitcast[
                        td
                    ]().unsafe_deinit_pointee()
            __mlir_op.`lit.ownership.mark_destroyed`(
                __get_mvalue_as_litref(_out_tp)
            )
            if len(messages) == 1:
                raise Error(messages[0])
            raise Error(
                String(
                    "Parallel stage failures (",
                    len(messages),
                    "): ",
                    "; ".join(messages),
                )
            )

        return _out_tp^

    def __or__[
        so: ImmOrigin,
        oo: ImmOrigin,
        Other: FallibleStage,
    ](ref[so] self, ref[oo] other: Other) -> RaisingSequence[
        O1=so, O2=oo, T1=Self, T2=Other
    ] where Self.O == Other.I:
        """Pipe this parallel stage's tuple output into `other`.

        Parameters:
            so: Origin of `self`.
            oo: Origin of `other`.
            Other: Next fallible stage type.

        Args:
            other: Next stage accepting `Self.O`.

        Returns:
            A `RaisingSequence` combining `self` and `other`.
        """
        return {self, other}

    def __and__[
        oo: ImmOrigin, Other: FallibleStage
    ](
        self,
        ref[oo] other: Other,
        out final: RaisingParallel[
            origin=origin_of(Self.origin, oo),
            *_concat_fallible_one[Self.elements, Other](),
        ],
    ) where (not Other._IS_PARALLEL) and AllSameFallibleInput[
        _concat_fallible_one[Self.elements, Other]()
    ]:
        """Append another fallible stage to this parallel group.

        Parameters:
            oo: Origin of `other`.
            Other: Stage type to append.

        Args:
            other: Stage to execute concurrently.

        Returns:
            A flat `RaisingParallel` stage with `other` appended.
        """
        final = uninitialized_storage[type_of(final)]()
        comptime for i in range(Self.elements.length):
            var ptr = rebind[Pointer[Self.elements[i], Self.origin]](
                self.tasks[i]
            )
            comptime ti = type_of(final.tasks[i])
            Pointer(to=final.tasks[i]).unsafe_write(rebind_var[ti](ptr))
        comptime last_t = type_of(final.tasks[Self.elements.length])
        Pointer(to=final.tasks[Self.elements.length]).unsafe_write(
            rebind_var[last_t](Pointer(to=other))
        )

    def __and__[
        po: ImmOrigin, *other_elems: FallibleStage
    ](
        self,
        other: RaisingParallel[origin=po, *other_elems],
        out final: RaisingParallel[
            origin=origin_of(Self.origin, po),
            *_concat_fallible_many[Self.elements, other_elems](),
        ],
    ) where AllSameFallibleInput[
        _concat_fallible_many[Self.elements, other_elems]()
    ]:
        """Merge another `RaisingParallel` group into this one associatively.

        Parameters:
            po: Origin of the right-hand `RaisingParallel` stage's referenced tasks.
            other_elems: Stages inside the right-hand `RaisingParallel` stage.

        Args:
            other: Right-hand `RaisingParallel` stage to merge with.

        Returns:
            A flat `RaisingParallel` stage containing all branches from both groups.
        """
        final = uninitialized_storage[type_of(final)]()
        comptime for i in range(Self.elements.length):
            var ptr = rebind[Pointer[Self.elements[i], Self.origin]](
                self.tasks[i]
            )
            comptime ti = type_of(final.tasks[i])
            Pointer(to=final.tasks[i]).unsafe_write(rebind_var[ti](ptr))
        comptime for j in range(other_elems.length):
            var ptr = rebind[Pointer[other_elems[j], po]](other.tasks[j])
            comptime tj = type_of(final.tasks[Self.elements.length + j])
            Pointer(to=final.tasks[Self.elements.length + j]).unsafe_write(
                rebind_var[tj](ptr)
            )


@fieldwise_init("implicit")
struct RaisingFn[In: AnyType, Out: Movable & Deinitable](
    ComposableFallibleStage, Movable, Copyable
):
    """Wrapper turning a raising thin function into a `ComposableFallibleStage`.

    Parameters:
        In: Function input type.
        Out: Function return type.
    """

    comptime I = Self.In
    """Input type."""
    comptime O = Self.Out
    """Output type."""

    var func: def(Self.In) raises thin -> Self.Out
    """Wrapped raising function pointer."""

    def __call__(self, arg: Self.I) raises -> Self.O:
        """Invoke the wrapped raising function with `arg`.

        Args:
            arg: Input argument.

        Returns:
            Result of `self.func(arg)`.

        Raises:
            Error: Any error raised by `self.func`.
        """
        return self.func(arg)
