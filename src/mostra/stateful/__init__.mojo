"""In-place mutable stateful task pipelines using unified `|` and `&` operators.

Consolidates legacy `mostra.void.mutable` into a single variadic representation
where chained `&` fan-outs flatten into one parallel fork-join group via the
active `Executor`.
"""

from std.benchmark import keep
from std.memory import OpaquePointer
from std.reflection import reflect
from std.time import perf_counter_ns

from ..executors import DefaultExecutor, Executor

comptime _MovableMut = _MutCall & Movable & Deinitable

comptime _concat_mut_one[
    v1: TypeList[Trait=_MovableMut, _], v2: _MovableMut
] = TypeList._Concat[v1.values, TypeList.Of[Trait=_MovableMut, v2].values]

comptime _concat_mut_many[
    v1: TypeList[Trait=_MovableMut, _], v2: TypeList[Trait=_MovableMut, _]
] = TypeList._Concat[v1.values, v2.values]


trait _MutCall:
    """Internal base trait for mutable callables."""

    comptime _IS_PARALLEL: Bool = False
    """Internal marker distinguishing flat `Parallel` stages."""

    def __call__(mut self):
        ...

    def run_with[E: Executor](mut self, mut exec: E):
        """Execute this mutable stage using a pluggable `Executor`.

        Default implementation wraps `self.__call__()` with `exec`'s start/end
        hooks. Composite stages (`Series`, `Parallel`) override this to
        propagate `exec` into child stages.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and tracing.
        """
        var token = exec.on_stage_start(reflect[Self].name())
        self.__call__()
        exec.on_stage_end(reflect[Self].name(), token)


trait MutStage(_MutCall):
    """Trait for stateful in-place mutable stages supporting `|` and `&`."""

    def __or__[
        s: MutOrigin, o: MutOrigin, //
    ](ref[s] self, ref[o] other: Some[_MutCall]) -> Series[
        _MutTaskRef[origin=s, Self], _MutTaskRef[origin=o, type_of(other)]
    ]:
        """Sequence two borrowed mutable stages (`self | other`).

        Parameters:
            s: Origin of `self`.
            o: Origin of `other`.

        Args:
            other: Next mutable stage.

        Returns:
            A `Series` executing `self` then `other`.
        """
        return Series(
            Tuple(_MutTaskRef(self), _MutTaskRef(other))
        )

    def __or__[
        s: MutOrigin, //
    ](ref[s] self, var other: Some[_MovableMut]) -> Series[
        _MutTaskRef[origin=s, Self], type_of(other)
    ]:
        """Sequence a borrowed mutable stage with an owned stage.

        Parameters:
            s: Origin of `self`.

        Args:
            other: Owned next stage.

        Returns:
            A `Series` executing `self` then `other`.
        """
        return Series(Tuple(_MutTaskRef(self), other^))

    def __and__[
        s: MutOrigin, o: MutOrigin, //
    ](ref[s] self, ref[o] other: Some[_MutCall]) -> Parallel[
        _MutTaskRef[origin=s, Self], _MutTaskRef[origin=o, type_of(other)]
    ]:
        """Combine two borrowed mutable stages in parallel (`self & other`).

        Parameters:
            s: Origin of `self`.
            o: Origin of `other`.

        Args:
            other: Parallel mutable stage.

        Returns:
            A flat `Parallel` executing both concurrently.
        """
        return Parallel(Tuple(_MutTaskRef(self), _MutTaskRef(other)))

    def __and__[
        s: MutOrigin, //
    ](ref[s] self, var other: Some[_MovableMut]) -> Parallel[
        _MutTaskRef[origin=s, Self], type_of(other)
    ]:
        """Combine a borrowed mutable stage with an owned stage in parallel.

        Parameters:
            s: Origin of `self`.

        Args:
            other: Owned parallel stage.

        Returns:
            A flat `Parallel` executing both concurrently.
        """
        return Parallel(Tuple(_MutTaskRef(self), other^))

    def __and__[
        s: MutOrigin, //, *other_ts: _MovableMut
    ](ref[s] self, var other: Parallel[*other_ts]) -> Parallel[
        *_concat_mut_many[
            TypeList.Of[Trait=_MovableMut, _MutTaskRef[origin=s, Self]](),
            other_ts,
        ]()
    ]:
        """Combine a borrowed stage with a right-hand `Parallel`, flattening into one parallel group.

        Parameters:
            s: Origin of `self`.
            other_ts: Stages inside the right-hand `Parallel`.

        Args:
            other: Owned right-hand `Parallel` stage.

        Returns:
            A single flat `Parallel` stage.
        """
        comptime Res = Parallel[
            *_concat_mut_many[
                TypeList.Of[Trait=_MovableMut, _MutTaskRef[origin=s, Self]](),
                other_ts,
            ]()
        ]
        return Res(
            rebind_var[Tuple[*Res.Ts]](
                Tuple(_MutTaskRef(self)).concat(other^._into_tasks())
            )
        )


struct _MutTaskRef[origin: MutOrigin, //, T: _MutCall](
    Movable, TrivialRegisterPassable, _MutCall
):
    var inner: Pointer[Self.T, Self.origin]

    def __init__(out self, ref[Self.origin] inner: Self.T):
        self.inner = Pointer(to=inner)

    def __call__(mut self):
        self.inner[]()

    def run_with[E: Executor](mut self, mut exec: E):
        self.inner[].run_with(exec)


struct Series[*Ts: _MovableMut](_MutCall, Movable):
    """Flattened sequential pipeline of borrowed or owned mutable stages.

    Parameters:
        Ts: Types of stages in execution order.
    """

    var tasks: Tuple[*Self.Ts]
    """Tuple storing stage references or owned stage values."""

    def __init__(out self, var tasks: Tuple[*Self.Ts]):
        """Initialize the `Series` from a tuple of stages.

        Args:
            tasks: Stages to execute in sequence.
        """
        self.tasks = tasks^

    def __call__(mut self):
        """Execute all stages sequentially in order."""
        comptime for i in range(Self.Ts.length):
            self.tasks[i].__call__()

    def run_with[E: Executor](mut self, mut exec: E):
        """Execute all stages sequentially using `exec`.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and tracing.
        """
        comptime for i in range(Self.Ts.length):
            self.tasks[i].run_with(exec)

    def __or__[
        o: MutOrigin, //
    ](deinit self, ref[o] other: Some[_MutCall]) -> Series[
        *_concat_mut_one[Self.Ts, _MutTaskRef[origin=o, type_of(other)]]()
    ]:
        """Append a borrowed stage to this sequential pipeline.

        Parameters:
            o: Origin of `other`.

        Args:
            other: Next borrowed mutable stage.

        Returns:
            Flattened `Series` with `other` appended.
        """
        comptime Res = Series[
            *_concat_mut_one[Self.Ts, _MutTaskRef[origin=o, type_of(other)]]()
        ]
        return Res(
            rebind_var[Tuple[*Res.Ts]](
                self.tasks^.concat(Tuple(_MutTaskRef(other)))
            )
        )

    def __or__(
        deinit self, var other: Some[_MovableMut]
    ) -> Series[*_concat_mut_one[Self.Ts, type_of(other)]()]:
        """Append an owned stage to this sequential pipeline.

        Args:
            other: Owned next stage.

        Returns:
            Flattened `Series` with `other` appended.
        """
        comptime Res = Series[*_concat_mut_one[Self.Ts, type_of(other)]()]
        return Res(rebind_var[Tuple[*Res.Ts]](self.tasks^.concat(Tuple(other^))))

    def __and__[
        o: MutOrigin, //
    ](deinit self, ref[o] other: Some[_MutCall]) -> Parallel[
        Self, _MutTaskRef[origin=o, type_of(other)]
    ]:
        """Run this sequential pipeline in parallel with a borrowed stage.

        Parameters:
            o: Origin of `other`.

        Args:
            other: Parallel borrowed mutable stage.

        Returns:
            A `Parallel` executing both concurrently.
        """
        return Parallel(Tuple(self^, _MutTaskRef(other)))

    def __and__[
        Other: _MovableMut, //
    ](deinit self, var other: Other) -> Parallel[Self, Other] where (
        not Other._IS_PARALLEL
    ):
        """Run this sequential pipeline in parallel with an owned stage.

        Parameters:
            Other: Owned parallel stage type.

        Args:
            other: Owned parallel stage.

        Returns:
            A `Parallel` executing both concurrently.
        """
        return Parallel(Tuple(self^, other^))

    def __and__[
        *other_ts: _MovableMut
    ](deinit self, var other: Parallel[*other_ts]) -> Parallel[
        *_concat_mut_many[TypeList.Of[Trait=_MovableMut, Self](), other_ts]()
    ]:
        """Run this sequential pipeline alongside a `Parallel` group in one parallel barrier.

        Parameters:
            other_ts: Stages inside the right-hand `Parallel`.

        Args:
            other: Right-hand `Parallel` stage.

        Returns:
            A single flat `Parallel` stage.
        """
        comptime Res = Parallel[
            *_concat_mut_many[
                TypeList.Of[Trait=_MovableMut, Self](), other_ts
            ]()
        ]
        return Res(
            rebind_var[Tuple[*Res.Ts]](
                Tuple(self^).concat(other^._into_tasks())
            )
        )


@fieldwise_init
struct _MutParallelCtx[
    Ts: TypeList[Trait=_MovableMut, _],
    IS_TRACING: Bool,
](Copyable, Movable):
    var tasks_ptr: Pointer[Tuple[*Self.Ts], MutUntrackedOrigin]
    var starts_ptr: Optional[Pointer[Int, MutUntrackedOrigin]]
    var ends_ptr: Optional[Pointer[Int, MutUntrackedOrigin]]


def _mut_branch_trampoline[
    Ts: TypeList[Trait=_MovableMut, _],
    IS_TRACING: Bool,
](branch_idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]):
    var c = raw_ctx.unsafe_bitcast[_MutParallelCtx[Ts, IS_TRACING]]()
    comptime for i in range(Ts.length):
        if branch_idx == i:
            comptime if IS_TRACING:
                c[].starts_ptr.value().unsafe_offset(i)[] = perf_counter_ns()
            c[].tasks_ptr[][i].__call__()
            comptime if IS_TRACING:
                c[].ends_ptr.value().unsafe_offset(i)[] = perf_counter_ns()
            return


struct Parallel[*Ts: _MovableMut](_MutCall, Movable):
    """Flattened parallel pipeline executing all mutable stages in one fork-join group.

    Chaining `a & b & c & d` or `(a & b) & (c & d)` merges all branches into a
    single flat `Parallel` stage, avoiding nested thread-pool contention.

    Parameters:
        Ts: Types of stages executed concurrently.
    """

    comptime _IS_PARALLEL: Bool = True
    """Marks `Parallel` for associative flattening."""

    var tasks: Tuple[*Self.Ts]
    """Tuple storing stage references or owned stage values."""

    def __init__(out self, var tasks: Tuple[*Self.Ts]):
        """Initialize the `Parallel` group from a tuple of stages.

        Args:
            tasks: Stages to execute concurrently.
        """
        self.tasks = tasks^

    def _into_tasks(deinit self) -> Tuple[*Self.Ts]:
        return self.tasks^

    def __call__(mut self):
        """Execute all mutable stages concurrently using `DefaultExecutor`."""
        var exec = DefaultExecutor()
        self.run_with(exec)

    def run_with[E: Executor](mut self, mut exec: E):
        """Execute all mutable stages according to executor `exec`.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and tracing.
        """
        comptime N = Self.Ts.length
        comptime if not E.IS_PARALLEL:
            comptime for i in range(N):
                self.tasks[i].run_with(exec)
            return
        else:
            comptime if E.IS_BOUNDED:
                if exec.concurrency_limit() == 1:
                    comptime for i in range(N):
                        self.tasks[i].run_with(exec)
                    return

            comptime if N == 1:
                comptime if E.IS_TRACING:
                    self.tasks[0].run_with(exec)
                else:
                    self.tasks[0].__call__()
                return

            var tasks_ptr = Pointer(to=self.tasks).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            comptime if E.IS_TRACING:
                var starts = Array[Int, N](fill=0)
                var ends = Array[Int, N](fill=0)
                var ctx = _MutParallelCtx[Self.Ts, True](
                    tasks_ptr,
                    starts.unsafe_ptr().unsafe_origin_cast[
                        MutUntrackedOrigin
                    ](),
                    ends.unsafe_ptr().unsafe_origin_cast[
                        MutUntrackedOrigin
                    ](),
                )
                var raw = (
                    Pointer(to=ctx)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                exec.fork_join[N, _mut_branch_trampoline[Self.Ts, True]](raw)
                keep(ctx)
                keep(starts)
                keep(ends)
                comptime for i in range(N):
                    exec.record_span(
                        reflect[Self.Ts[i]].name(), starts[i], ends[i]
                    )
            else:
                var ctx = _MutParallelCtx[Self.Ts, False](
                    tasks_ptr,
                    Optional[Pointer[Int, MutUntrackedOrigin]](),
                    Optional[Pointer[Int, MutUntrackedOrigin]](),
                )
                var raw = (
                    Pointer(to=ctx)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                exec.fork_join[N, _mut_branch_trampoline[Self.Ts, False]](raw)
                keep(ctx)

    def __and__[
        o: MutOrigin, //
    ](deinit self, ref[o] other: Some[_MutCall]) -> Parallel[
        *_concat_mut_one[Self.Ts, _MutTaskRef[origin=o, type_of(other)]]()
    ]:
        """Append a borrowed mutable stage into this flat `Parallel` group.

        Parameters:
            o: Origin of `other`.

        Args:
            other: Borrowed mutable stage to run concurrently.

        Returns:
            Flat `Parallel` with `other` appended.
        """
        comptime Res = Parallel[
            *_concat_mut_one[Self.Ts, _MutTaskRef[origin=o, type_of(other)]]()
        ]
        return Res(
            rebind_var[Tuple[*Res.Ts]](
                self.tasks^.concat(Tuple(_MutTaskRef(other)))
            )
        )

    def __and__[
        Other: _MovableMut, //
    ](deinit self, var other: Other) -> Parallel[
        *_concat_mut_one[Self.Ts, Other]()
    ] where (not Other._IS_PARALLEL):
        """Append an owned mutable stage into this flat `Parallel` group.

        Parameters:
            Other: Owned mutable stage type.

        Args:
            other: Owned mutable stage to run concurrently.

        Returns:
            Flat `Parallel` with `other` appended.
        """
        comptime Res = Parallel[*_concat_mut_one[Self.Ts, Other]()]
        return Res(rebind_var[Tuple[*Res.Ts]](self.tasks^.concat(Tuple(other^))))

    def __and__[
        *other_ts: _MovableMut
    ](deinit self, var other: Parallel[*other_ts]) -> Parallel[
        *_concat_mut_many[Self.Ts, other_ts]()
    ]:
        """Merge another `Parallel` group into this one in a single flat parallel group.

        Parameters:
            other_ts: Stages inside the right-hand `Parallel`.

        Args:
            other: Right-hand `Parallel` stage to merge.

        Returns:
            Single flat `Parallel` containing all branches from both groups.
        """
        comptime Res = Parallel[*_concat_mut_many[Self.Ts, other_ts]()]
        return Res(
            rebind_var[Tuple[*Res.Ts]](
                self.tasks^.concat(other^._into_tasks())
            )
        )

    def __or__[
        o: MutOrigin, //
    ](deinit self, ref[o] other: Some[_MutCall]) -> Series[
        Self, _MutTaskRef[origin=o, type_of(other)]
    ]:
        """Sequence a borrowed stage after this parallel barrier.

        Parameters:
            o: Origin of `other`.

        Args:
            other: Next borrowed mutable stage.

        Returns:
            A `Series` running `self` then `other`.
        """
        return Series(Tuple(self^, _MutTaskRef(other)))

    def __or__(
        deinit self, var other: Some[_MovableMut]
    ) -> Series[Self, type_of(other)]:
        """Sequence an owned stage after this parallel barrier.

        Args:
            other: Owned next stage.

        Returns:
            A `Series` running `self` then `other`.
        """
        return Series(Tuple(self^, other^))
