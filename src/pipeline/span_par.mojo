"""Cache-tiled, register-fused SIMD parallel span stages.

Provides `SimdKernel`, `FusedSimd`, `fused_simd`, `ParSpanStage`, `par_span`,
and ergonomic elementwise kernels (`ScaleSimd`, `BiasSimd`, `LinearSimd`,
`ClampSimd`, `CastSimd`, `SimdFn`) for zero-intermediate-allocation
data-parallel execution over contiguous `Span` / `MutSpan` buffers and
`List[Scalar[...]]` pipelines.

Consecutive `SimdKernel` stages compose via `|` or `fused_simd(...)` into
`FusedSimd`, evaluating the entire chain in SIMD registers inside each
`tile_size` cache tile via `std.algorithm.vectorize` and `Executor.parallel_for`.
"""

from std.algorithm import vectorize
from std.benchmark import keep
from std.collections import ImmSpan, MutSpan, Span
from std.math import ceildiv
from std.memory import OpaquePointer
from std.reflection import reflect
from std.sys.info import simd_width_of

from .__init__ import ComposableStage, Stage
from ..executors import DefaultExecutor, Executor


trait SimdKernel:
    """Stateless or value-carrying elementwise SIMD kernel."""

    comptime dtype: DType
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.dtype
    """Output scalar element `DType` (defaults to `Self.dtype`)."""

    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Transform a SIMD vector of `width` elements in registers.

        Parameters:
            width: SIMD vector lane count.

        Args:
            v: Input SIMD vector of `Self.dtype`.

        Returns:
            Transformed SIMD vector of `Self.out_dtype`.
        """
        ...


@fieldwise_init
struct FusedSimd[
    K1: SimdKernel & Copyable & Deinitable,
    K2: SimdKernel & Copyable & Deinitable,
](Copyable, Movable, SimdKernel) where K1.out_dtype == K2.dtype:
    """Register-fused composition of two `SimdKernel` stages (`k1 | k2`).

    Evaluates `k2.apply(k1.apply(v))` directly in SIMD registers with zero
    intermediate memory allocations or extra memory passes.

    Parameters:
        K1: Upstream `SimdKernel` type.
        K2: Downstream `SimdKernel` type whose `dtype` matches `K1.out_dtype`.
    """

    comptime dtype: DType = Self.K1.dtype
    """Input element `DType` inherited from `K1`."""
    comptime out_dtype: DType = Self.K2.out_dtype
    """Output element `DType` inherited from `K2`."""

    var k1: Self.K1
    """Upstream SIMD kernel."""
    var k2: Self.K2
    """Downstream SIMD kernel."""

    @always_inline
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Apply `k1` then `k2` in SIMD registers.

        Parameters:
            width: SIMD vector lane count.

        Args:
            v: Input SIMD vector.

        Returns:
            Output SIMD vector produced by `k2(k1(v))`.
        """
        var mid = self.k1.apply[width](v)
        return self.k2.apply[width](rebind[SIMD[Self.K2.dtype, width]](mid))

    def __or__[
        K3: SimdKernel & Copyable & Deinitable
    ](self, other: K3) -> FusedSimd[
        Self, K3
    ] where Self.out_dtype == K3.dtype:
        """Fuse another `SimdKernel` after this fused chain in SIMD registers.

        Parameters:
            K3: Downstream `SimdKernel` type accepting `Self.out_dtype`.

        Args:
            other: Downstream kernel to evaluate after `self`.

        Returns:
            A `FusedSimd[Self, K3]` evaluating `other(self(v))` in registers.
        """
        return FusedSimd[Self, K3](self.copy(), other.copy())


def fused_simd[
    K1: SimdKernel & Copyable & Deinitable,
    K2: SimdKernel & Copyable & Deinitable,
](k1: K1, k2: K2) -> FusedSimd[K1, K2] where K1.out_dtype == K2.dtype:
    """Compose two `SimdKernel` instances into a register-fused `FusedSimd`.

    Parameters:
        K1: Upstream `SimdKernel` type.
        K2: Downstream `SimdKernel` type whose `dtype` matches `K1.out_dtype`.

    Args:
        k1: Upstream SIMD kernel.
        k2: Downstream SIMD kernel.

    Returns:
        A `FusedSimd[K1, K2]` evaluating `k2(k1(v))` in registers.
    """
    return FusedSimd[K1, K2](k1.copy(), k2.copy())


@fieldwise_init
struct ScaleSimd[dt: DType](
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise multiplicative scaling kernel (`v * scale`).

    Parameters:
        dt: Scalar element `DType`.
    """

    comptime dtype: DType = Self.dt
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.dt
    """Output scalar element `DType`."""

    var scale: Scalar[Self.dt]
    """Multiplicative scale factor."""

    @always_inline
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Multiply each lane of `v` by `self.scale`.

        Parameters:
            width: SIMD vector lane count.

        Args:
            v: Input SIMD vector.

        Returns:
            Scaled SIMD vector `v * self.scale`.
        """
        return v * self.scale

    def __or__[
        K2: SimdKernel & Copyable & Deinitable
    ](self, other: K2) -> FusedSimd[
        Self, K2
    ] where Self.out_dtype == K2.dtype:
        """Fuse `self` followed by `other` in SIMD registers.

        Parameters:
            K2: Downstream `SimdKernel` type accepting `Self.out_dtype`.

        Args:
            other: Downstream kernel to apply after `self`.

        Returns:
            A `FusedSimd[Self, K2]` evaluating `other(self(v))` in registers.
        """
        return FusedSimd[Self, K2](self, other.copy())


@fieldwise_init
struct BiasSimd[dt: DType](
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise additive bias kernel (`v + bias`).

    Parameters:
        dt: Scalar element `DType`.
    """

    comptime dtype: DType = Self.dt
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.dt
    """Output scalar element `DType`."""

    var bias: Scalar[Self.dt]
    """Additive bias offset."""

    @always_inline
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Add `self.bias` to each lane of `v`.

        Parameters:
            width: SIMD vector lane count.

        Args:
            v: Input SIMD vector.

        Returns:
            Shifted SIMD vector `v + self.bias`.
        """
        return v + self.bias

    def __or__[
        K2: SimdKernel & Copyable & Deinitable
    ](self, other: K2) -> FusedSimd[
        Self, K2
    ] where Self.out_dtype == K2.dtype:
        """Fuse `self` followed by `other` in SIMD registers.

        Parameters:
            K2: Downstream `SimdKernel` type accepting `Self.out_dtype`.

        Args:
            other: Downstream kernel to apply after `self`.

        Returns:
            A `FusedSimd[Self, K2]` evaluating `other(self(v))` in registers.
        """
        return FusedSimd[Self, K2](self, other.copy())


@fieldwise_init
struct LinearSimd[dt: DType](
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise affine linear kernel (`v * scale + bias`).

    Parameters:
        dt: Scalar element `DType`.
    """

    comptime dtype: DType = Self.dt
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.dt
    """Output scalar element `DType`."""

    var scale: Scalar[Self.dt]
    """Multiplicative scale factor."""
    var bias: Scalar[Self.dt]
    """Additive bias offset."""

    @always_inline
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Compute `v * self.scale + self.bias` elementwise.

        Parameters:
            width: SIMD vector lane count.

        Args:
            v: Input SIMD vector.

        Returns:
            Affine-transformed SIMD vector.
        """
        return v * self.scale + self.bias

    def __or__[
        K2: SimdKernel & Copyable & Deinitable
    ](self, other: K2) -> FusedSimd[
        Self, K2
    ] where Self.out_dtype == K2.dtype:
        """Fuse `self` followed by `other` in SIMD registers.

        Parameters:
            K2: Downstream `SimdKernel` type accepting `Self.out_dtype`.

        Args:
            other: Downstream kernel to apply after `self`.

        Returns:
            A `FusedSimd[Self, K2]` evaluating `other(self(v))` in registers.
        """
        return FusedSimd[Self, K2](self, other.copy())


@fieldwise_init
struct ClampSimd[dt: DType](
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise clamping kernel (`v.clamp(lo, hi)`).

    Parameters:
        dt: Scalar element `DType`.
    """

    comptime dtype: DType = Self.dt
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.dt
    """Output scalar element `DType`."""

    var lo: Scalar[Self.dt]
    """Inclusive lower clamp bound."""
    var hi: Scalar[Self.dt]
    """Inclusive upper clamp bound."""

    @always_inline
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Clamp each lane of `v` to `[self.lo, self.hi]`.

        Parameters:
            width: SIMD vector lane count.

        Args:
            v: Input SIMD vector.

        Returns:
            Clamped SIMD vector.
        """
        return v.clamp(self.lo, self.hi)

    def __or__[
        K2: SimdKernel & Copyable & Deinitable
    ](self, other: K2) -> FusedSimd[
        Self, K2
    ] where Self.out_dtype == K2.dtype:
        """Fuse `self` followed by `other` in SIMD registers.

        Parameters:
            K2: Downstream `SimdKernel` type accepting `Self.out_dtype`.

        Args:
            other: Downstream kernel to apply after `self`.

        Returns:
            A `FusedSimd[Self, K2]` evaluating `other(self(v))` in registers.
        """
        return FusedSimd[Self, K2](self, other.copy())


@fieldwise_init
struct CastSimd[in_dt: DType, out_dt: DType](
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise type-casting kernel (`v.cast[out_dt]()`).

    Parameters:
        in_dt: Input scalar element `DType`.
        out_dt: Output scalar element `DType`.
    """

    comptime dtype: DType = Self.in_dt
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.out_dt
    """Output scalar element `DType`."""

    @always_inline
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Cast each lane of `v` from `in_dt` to `out_dt`.

        Parameters:
            width: SIMD vector lane count.

        Args:
            v: Input SIMD vector.

        Returns:
            Cast SIMD vector of `Self.out_dtype`.
        """
        return v.cast[Self.out_dtype]()

    def __or__[
        K2: SimdKernel & Copyable & Deinitable
    ](self, other: K2) -> FusedSimd[
        Self, K2
    ] where Self.out_dtype == K2.dtype:
        """Fuse `self` followed by `other` in SIMD registers.

        Parameters:
            K2: Downstream `SimdKernel` type accepting `Self.out_dtype`.

        Args:
            other: Downstream kernel to apply after `self`.

        Returns:
            A `FusedSimd[Self, K2]` evaluating `other(self(v))` in registers.
        """
        return FusedSimd[Self, K2](self, other.copy())


@fieldwise_init
struct SimdFn[
    in_dt: DType,
    out_dt: DType = in_dt,
    //,
    func: def[width: Int](SIMD[in_dt, width]) thin -> SIMD[out_dt, width],
](Copyable, Movable, SimdKernel, TrivialRegisterPassable):
    """Stateless wrapper lifting a parameterized SIMD function into a `SimdKernel`.

    Parameters:
        in_dt: Input scalar element `DType`.
        out_dt: Output scalar element `DType` (defaults to `in_dt`).
        func: Compile-time parameterized SIMD transformation function.
    """

    comptime dtype: DType = Self.in_dt
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.out_dt
    """Output scalar element `DType`."""

    @always_inline
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Invoke `func[width](v)`.

        Parameters:
            width: SIMD vector lane count.

        Args:
            v: Input SIMD vector.

        Returns:
            Transformed SIMD vector returned by `func`.
        """
        return Self.func[width](v)

    def __or__[
        K2: SimdKernel & Copyable & Deinitable
    ](self, other: K2) -> FusedSimd[
        Self, K2
    ] where Self.out_dtype == K2.dtype:
        """Fuse `self` followed by `other` in SIMD registers.

        Parameters:
            K2: Downstream `SimdKernel` type accepting `Self.out_dtype`.

        Args:
            other: Downstream kernel to apply after `self`.

        Returns:
            A `FusedSimd[Self, K2]` evaluating `other(self(v))` in registers.
        """
        return FusedSimd[Self, K2](self, other.copy())


@fieldwise_init
struct _SpanParCtx[K: SimdKernel & Copyable & Deinitable](
    TrivialRegisterPassable
):
    var kernel_ptr: Pointer[Self.K, ImmUntrackedOrigin]
    var in_base: Pointer[Scalar[Self.K.dtype], ImmUntrackedOrigin]
    var out_base: Pointer[Scalar[Self.K.out_dtype], MutUntrackedOrigin]
    var total_len: Int
    var tile_size: Int


def _span_tile_range_fn[
    K: SimdKernel & Copyable & Deinitable
](tile_start: Int, tile_end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]):
    var ctx = raw_ctx.unsafe_bitcast[_SpanParCtx[K]]()[]
    var k_ptr = ctx.kernel_ptr
    var in_base = ctx.in_base
    var out_base = ctx.out_base
    var n = ctx.total_len
    var tile_sz = ctx.tile_size
    comptime simd_w = simd_width_of[K.dtype]()

    for tile_idx in range(tile_start, tile_end):
        var elem_start = tile_idx * tile_sz
        var elem_end = min(elem_start + tile_sz, n)
        var tile_len = elem_end - elem_start
        var tile_in = in_base.unsafe_offset(elem_start)
        var tile_out = out_base.unsafe_offset(elem_start)

        @always_inline
        def vec_body[
            width: Int
        ](idx: Int) {imm k_ptr, imm tile_in, imm tile_out}:
            var v = tile_in.unsafe_load[width=width](idx)
            tile_out.unsafe_store(idx, k_ptr[].apply[width](v))

        vectorize[simd_w](tile_len, vec_body)


struct ParSpanStage[K: SimdKernel & Copyable & Deinitable](
    ComposableStage, Copyable, Movable
):
    """Cache-tiled, SIMD-vectorized data-parallel pipeline stage.

    Partitions `[0, n)` into `tile_size` tiles dispatched across `Executor.parallel_for`
    and executes `std.algorithm.vectorize[simd_width_of[K.dtype]()]` inside each
    tile. Supports zero-copy `Span` / `MutSpan` execution (`apply_spans`,
    `run_spans_with`) as well as `ComposableStage` (`|` and `&`) over
    `List[Scalar[K.dtype]] -> List[Scalar[K.out_dtype]]`.

    Parameters:
        K: Elementwise `SimdKernel` type.
    """

    comptime I = List[Scalar[Self.K.dtype]]
    """Input list type for `ComposableStage` pipelines."""
    comptime O = List[Scalar[Self.K.out_dtype]]
    """Output list type for `ComposableStage` pipelines."""

    var kernel: Self.K
    """Elementwise SIMD kernel evaluated across every tile."""
    var tile_size: Int
    """Maximum number of elements per cache-resident tile."""

    def __init__(out self, var kernel: Self.K, tile_size: Int = 4096):
        """Initialize a `ParSpanStage` with `kernel` and `tile_size`.

        Args:
            kernel: Elementwise SIMD kernel to move into this stage.
            tile_size: Maximum elements per tile (`<= 0` defaults to `4096`).
        """
        self.kernel = kernel^
        self.tile_size = tile_size if tile_size > 0 else 4096

    def apply_spans(
        self,
        inp: ImmSpan[Scalar[Self.K.dtype], _],
        outp: MutSpan[Scalar[Self.K.out_dtype], _],
    ):
        """Apply `self.kernel` from `inp` into `outp` using `DefaultExecutor`.

        Zero-copy: reads directly from `inp` and writes directly into `outp`
        without intermediate allocations.

        Args:
            inp: Read-only input span.
            outp: Pre-allocated mutable output span of equal length.
        """
        var exec = DefaultExecutor()
        self.run_spans_with(exec, inp, outp)

    def run_spans_with[
        E: Executor
    ](
        self,
        mut exec: E,
        inp: ImmSpan[Scalar[Self.K.dtype], _],
        outp: MutSpan[Scalar[Self.K.out_dtype], _],
    ):
        """Apply `self.kernel` from `inp` into `outp` using executor `exec`.

        Respects `E.IS_PARALLEL`, `E.IS_BOUNDED`, and `E.IS_TRACING` at compile
        time, dispatching `tile_size` tiles over `exec.parallel_for` and running
        `vectorize[simd_width_of[K.dtype]()]` inside each tile.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and tracing.
            inp: Read-only input span.
            outp: Pre-allocated mutable output span of equal length.
        """
        assert (
            len(inp) == len(outp)
        ), "Input and output spans must have equal length"

        var token = 0
        comptime if E.IS_TRACING:
            token = exec.on_stage_start(reflect[Self].name())

        var n = len(inp)
        if n == 0:
            comptime if E.IS_TRACING:
                exec.on_stage_end(reflect[Self].name(), token)
            return

        var eff_tile = self.tile_size if self.tile_size > 0 else 4096
        var num_tiles = ceildiv(n, eff_tile)
        var k_ptr = Pointer(to=self.kernel).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        var in_base = inp.unsafe_ptr().unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        var out_base = outp.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var ctx = _SpanParCtx[Self.K](k_ptr, in_base, out_base, n, eff_tile)
        var raw_ctx = (
            Pointer(to=ctx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

        comptime if not E.IS_PARALLEL:
            _span_tile_range_fn[Self.K](0, num_tiles, raw_ctx)
        else:
            var run_inline = num_tiles <= 1
            comptime if E.IS_BOUNDED:
                if exec.concurrency_limit() <= 1:
                    run_inline = True
            if run_inline:
                _span_tile_range_fn[Self.K](0, num_tiles, raw_ctx)
            else:
                exec.parallel_for[_span_tile_range_fn[Self.K]](
                    num_tiles, 1, raw_ctx
                )

        keep(inp)
        keep(outp)
        keep(self)
        keep(ctx)

        comptime if E.IS_TRACING:
            exec.on_stage_end(reflect[Self].name(), token)

    def __call__(self, arg: Self.I) -> Self.O:
        """Execute this stage on a `List` input using `DefaultExecutor`.

        Args:
            arg: Input list of scalars.

        Returns:
            Newly allocated `List` containing the transformed elements.
        """
        var exec = DefaultExecutor()
        return self.run_with(exec, arg)

    def run_with[E: Executor](self, mut exec: E, arg: Self.I) -> Self.O:
        """Execute this stage on a `List` input using executor `exec`.

        Allocates a single uninitialized output `List` and executes
        `run_spans_with` across its backing span.

        Parameters:
            E: Executor strategy type.

        Args:
            exec: Executor controlling concurrency and tracing.
            arg: Input list of scalars.

        Returns:
            Newly allocated `List` containing the transformed elements.
        """
        var n = len(arg)
        if n == 0:
            comptime if E.IS_TRACING:
                var token = exec.on_stage_start(reflect[Self].name())
                exec.on_stage_end(reflect[Self].name(), token)
            return Self.O()
        var out = Self.O(unsafe_uninit_length=n)
        self.run_spans_with(exec, Span(arg), MutSpan(out))
        keep(arg)
        return out^


def par_span[
    K: SimdKernel & Copyable & Deinitable
](var kernel: K, tile_size: Int = 4096) -> ParSpanStage[K]:
    """Create a `ParSpanStage` wrapping `kernel` with cache-tile size `tile_size`.

    Parameters:
        K: Elementwise `SimdKernel` type.

    Args:
        kernel: Kernel instance to move into the stage.
        tile_size: Maximum elements per cache tile (default `4096`).

    Returns:
        A `ParSpanStage[K]` conforming to `ComposableStage`.
    """
    return ParSpanStage[K](kernel^, tile_size=tile_size)
