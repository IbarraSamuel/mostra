"""Tile-fused SIMD and multi-core CPU evaluators for Arrow/Buffer native chains.

Provides single-pass, cache-tiled (`_ARROW_TILE_SIZE = 4096`), SIMD-vectorized
evaluators for contiguous `Float64`, `Float32`, and `Int64` input buffers over
sequences of `_OP_ARROW_FLOAT_LINEAR`, `_OP_ARROW_FLOAT_POLY`, and
`_OP_ARROW_INT_LINEAR` ops without intermediate buffer allocations or copies.
"""

from std.algorithm import vectorize
from std.atomic import Atomic, Ordering
from std.benchmark import keep
from std.math import ceildiv, max, min
from std.memory import OpaquePointer
from std.sys.info import simd_width_of

from .._internal.work_stealing import WorkStealingPool
from ._py_capi import (
    _NATIVE_STATUS_OVERFLOW,
    _NativeOp,
    _OP_ARROW_FLOAT_LINEAR,
    _OP_ARROW_FLOAT_POLY,
    _OP_ARROW_INT_LINEAR,
)

comptime _ARROW_TILE_SIZE: Int = 4096
"""Maximum number of elements per cache-resident Arrow SIMD tile."""

comptime _ARROW_PAR_THRESHOLD: Int = 16384
"""Minimum element count before dispatching tiles across `WorkStealingPool`."""


@always_inline
def _is_arrow_float_simd_op(op_kind: Int32) -> Bool:
    return (
        op_kind == _OP_ARROW_FLOAT_LINEAR or op_kind == _OP_ARROW_FLOAT_POLY
    )


def eval_arrow_ops_simd_supported(
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    op_start: Int,
    op_end: Int,
) -> Bool:
    """Return whether `[op_start, op_end)` can run via a single fused SIMD chain.

    Returns `True` when the slice is empty or all ops in `[op_start, op_end)`
    are pure CPU Arrow `Int64` linear ops (`_OP_ARROW_INT_LINEAR`), all ops are
    pure CPU Arrow `Float64` ops (`_OP_ARROW_FLOAT_LINEAR` /
    `_OP_ARROW_FLOAT_POLY`), or a prefix of `_OP_ARROW_INT_LINEAR` ops is
    followed exclusively by `Float64` Arrow ops.

    Args:
        ops_base: Pointer to contiguous `_NativeOp` array.
        op_start: Inclusive starting op index.
        op_end: Exclusive ending op index.

    Returns:
        `True` if the op range is supported by the SIMD Arrow evaluators.
    """
    if op_end <= op_start:
        return True
    var seen_float = False
    for i in range(op_start, op_end):
        var kind = ops_base[unsafe_offset=i].op_kind
        if kind == _OP_ARROW_INT_LINEAR:
            if seen_float:
                return False
        elif _is_arrow_float_simd_op(kind):
            seen_float = True
        else:
            return False
    return True


@always_inline
def _apply_float_chain_simd[
    width: Int
](
    var v: SIMD[DType.float64, width],
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    op_start: Int,
    op_end: Int,
) -> SIMD[DType.float64, width]:
    for op_idx in range(op_start, op_end):
        var op = ops_base[unsafe_offset=op_idx]
        if op.op_kind == _OP_ARROW_FLOAT_LINEAR:
            v = op.f_p0 * v + op.f_p1
        else:
            v = (op.f_p2 * v + op.f_p1) * v + op.f_p0
    return v


@fieldwise_init
struct _FloatChainCtx[in_dtype: DType](TrivialRegisterPassable):
    var ops_base: Pointer[_NativeOp, ImmUntrackedOrigin]
    var op_start: Int
    var op_end: Int
    var in_base: Pointer[Scalar[Self.in_dtype], ImmUntrackedOrigin]
    var out_base: Pointer[Float64, MutUntrackedOrigin]
    var total_len: Int


def _float_chain_tile_range_fn[
    in_dtype: DType
](tile_start: Int, tile_end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]):
    var ctx = raw_ctx.unsafe_bitcast[_FloatChainCtx[in_dtype]]()[]
    var ops_base = ctx.ops_base
    var op_start = ctx.op_start
    var op_end = ctx.op_end
    var in_base = ctx.in_base
    var out_base = ctx.out_base
    var n = ctx.total_len
    var num_ops = op_end - op_start
    comptime simd_w = simd_width_of[DType.float64]()

    if num_ops <= 0:
        for tile_idx in range(tile_start, tile_end):
            var elem_start = tile_idx * _ARROW_TILE_SIZE
            var elem_end = min(elem_start + _ARROW_TILE_SIZE, n)
            var tile_len = elem_end - elem_start
            var tile_in = in_base.unsafe_offset(elem_start)
            var tile_out = out_base.unsafe_offset(elem_start)

            @always_inline
            def vec_copy[
                width: Int
            ](idx: Int) {imm tile_in, imm tile_out}:
                var v_raw = tile_in.unsafe_load[width=width](idx)
                comptime if in_dtype == DType.float64:
                    tile_out.unsafe_store(
                        idx, rebind[SIMD[DType.float64, width]](v_raw)
                    )
                else:
                    tile_out.unsafe_store(idx, v_raw.cast[DType.float64]())

            vectorize[simd_w](tile_len, vec_copy)
        return

    if num_ops == 1:
        var op0 = ops_base[unsafe_offset=op_start]
        if op0.op_kind == _OP_ARROW_FLOAT_LINEAR:
            var s = op0.f_p0
            var b = op0.f_p1
            for tile_idx in range(tile_start, tile_end):
                var elem_start = tile_idx * _ARROW_TILE_SIZE
                var elem_end = min(elem_start + _ARROW_TILE_SIZE, n)
                var tile_len = elem_end - elem_start
                var tile_in = in_base.unsafe_offset(elem_start)
                var tile_out = out_base.unsafe_offset(elem_start)

                @always_inline
                def vec_lin1[
                    width: Int
                ](idx: Int) {imm tile_in, imm tile_out, imm s, imm b}:
                    var v_raw = tile_in.unsafe_load[width=width](idx)
                    var v: SIMD[DType.float64, width]
                    comptime if in_dtype == DType.float64:
                        v = rebind[SIMD[DType.float64, width]](v_raw)
                    else:
                        v = v_raw.cast[DType.float64]()
                    tile_out.unsafe_store(idx, s * v + b)

                vectorize[simd_w](tile_len, vec_lin1)
            return

        var c0 = op0.f_p0
        var c1 = op0.f_p1
        var c2 = op0.f_p2
        for tile_idx in range(tile_start, tile_end):
            var elem_start = tile_idx * _ARROW_TILE_SIZE
            var elem_end = min(elem_start + _ARROW_TILE_SIZE, n)
            var tile_len = elem_end - elem_start
            var tile_in = in_base.unsafe_offset(elem_start)
            var tile_out = out_base.unsafe_offset(elem_start)

            @always_inline
            def vec_poly1[
                width: Int
            ](idx: Int) {imm tile_in, imm tile_out, imm c0, imm c1, imm c2}:
                var v_raw = tile_in.unsafe_load[width=width](idx)
                var v: SIMD[DType.float64, width]
                comptime if in_dtype == DType.float64:
                    v = rebind[SIMD[DType.float64, width]](v_raw)
                else:
                    v = v_raw.cast[DType.float64]()
                tile_out.unsafe_store(idx, (c2 * v + c1) * v + c0)

            vectorize[simd_w](tile_len, vec_poly1)
        return

    for tile_idx in range(tile_start, tile_end):
        var elem_start = tile_idx * _ARROW_TILE_SIZE
        var elem_end = min(elem_start + _ARROW_TILE_SIZE, n)
        var tile_len = elem_end - elem_start
        var tile_in = in_base.unsafe_offset(elem_start)
        var tile_out = out_base.unsafe_offset(elem_start)

        @always_inline
        def vec_chain[
            width: Int
        ](
            idx: Int
        ) {imm tile_in, imm tile_out, imm ops_base, imm op_start, imm op_end}:
            var v_raw = tile_in.unsafe_load[width=width](idx)
            var v: SIMD[DType.float64, width]
            comptime if in_dtype == DType.float64:
                v = rebind[SIMD[DType.float64, width]](v_raw)
            else:
                v = v_raw.cast[DType.float64]()
            tile_out.unsafe_store(
                idx, _apply_float_chain_simd(v, ops_base, op_start, op_end)
            )

        vectorize[simd_w](tile_len, vec_chain)


def _eval_float_chain_impl[
    in_dtype: DType
](
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    op_start: Int,
    op_end: Int,
    in_ptr: Pointer[Scalar[in_dtype], ImmUntrackedOrigin],
    n: Int,
) -> List[Float64]:
    if n <= 0:
        return List[Float64]()
    var out = List[Float64](unsafe_uninit_length=n)
    var out_ptr = out.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var num_tiles = ceildiv(n, _ARROW_TILE_SIZE)
    var ctx = _FloatChainCtx[in_dtype](
        ops_base=ops_base,
        op_start=op_start,
        op_end=op_end,
        in_base=in_ptr,
        out_base=out_ptr,
        total_len=n,
    )
    var raw_ctx = (
        Pointer(to=ctx)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    if n >= _ARROW_PAR_THRESHOLD and num_tiles > 1:
        WorkStealingPool.global_pool()[].parallel_for[
            _float_chain_tile_range_fn[in_dtype]
        ](num_tiles, 1, raw_ctx)
    else:
        _float_chain_tile_range_fn[in_dtype](0, num_tiles, raw_ctx)
    keep(ctx)
    keep(out)
    return out^


def eval_arrow_float_chain_simd(
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    op_start: Int,
    op_end: Int,
    in_ptr: Pointer[Float64, ImmUntrackedOrigin],
    n: Int,
) -> List[Float64]:
    """Evaluate a fused chain of Arrow `Float64` ops over `in_ptr[0..n)` in SIMD.

    Allocates a single uninitialized `List[Float64]` and evaluates all ops in
    `[op_start, op_end)` in registers inside cache-resident `_ARROW_TILE_SIZE`
    tiles, dispatching across `WorkStealingPool.global_pool()` when
    `n >= _ARROW_PAR_THRESHOLD`.

    Args:
        ops_base: Pointer to contiguous `_NativeOp` array (`_OP_ARROW_FLOAT_*`).
        op_start: Inclusive starting op index.
        op_end: Exclusive ending op index.
        in_ptr: Borrowed contiguous `Float64` input pointer.
        n: Number of elements to process.

    Returns:
        Newly allocated `List[Float64]` containing the transformed values.
    """
    return _eval_float_chain_impl[DType.float64](
        ops_base, op_start, op_end, in_ptr, n
    )


def eval_arrow_int_to_float_chain_simd(
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    op_start: Int,
    op_end: Int,
    in_ptr: Pointer[Int64, ImmUntrackedOrigin],
    n: Int,
) -> List[Float64]:
    """Widen `Int64` inputs to `Float64` in registers and evaluate a fused float chain.

    Loads `Int64` elements directly from `in_ptr`, casts to `Float64` in SIMD
    registers, and evaluates `[op_start, op_end)` in a single pass with zero
    intermediate buffer copies.

    Args:
        ops_base: Pointer to contiguous `_NativeOp` array (`_OP_ARROW_FLOAT_*`).
        op_start: Inclusive starting op index.
        op_end: Exclusive ending op index.
        in_ptr: Borrowed contiguous `Int64` input pointer.
        n: Number of elements to process.

    Returns:
        Newly allocated `List[Float64]` containing the transformed values.
    """
    return _eval_float_chain_impl[DType.int64](
        ops_base, op_start, op_end, in_ptr, n
    )


def eval_arrow_f32_to_float_chain_simd(
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    op_start: Int,
    op_end: Int,
    in_ptr: Pointer[Float32, ImmUntrackedOrigin],
    n: Int,
) -> List[Float64]:
    """Widen `Float32` inputs to `Float64` in registers and evaluate a fused float chain.

    Loads `Float32` elements directly from `in_ptr`, widens to `Float64` in
    SIMD registers, and evaluates `[op_start, op_end)` in a single pass with
    zero intermediate buffer copies.

    Args:
        ops_base: Pointer to contiguous `_NativeOp` array (`_OP_ARROW_FLOAT_*`).
        op_start: Inclusive starting op index.
        op_end: Exclusive ending op index.
        in_ptr: Borrowed contiguous `Float32` input pointer.
        n: Number of elements to process.

    Returns:
        Newly allocated `List[Float64]` containing the transformed values.
    """
    return _eval_float_chain_impl[DType.float32](
        ops_base, op_start, op_end, in_ptr, n
    )


@fieldwise_init
struct _IntChainCtx(TrivialRegisterPassable):
    var ops_base: Pointer[_NativeOp, ImmUntrackedOrigin]
    var op_start: Int
    var op_end: Int
    var in_base: Pointer[Int64, ImmUntrackedOrigin]
    var out_base: Pointer[Int64, MutUntrackedOrigin]
    var total_len: Int
    var status_ptr: Pointer[Atomic[Int32], MutUntrackedOrigin]


@always_inline
def _tile_int_minmax(
    tile_in: Pointer[Int64, ImmUntrackedOrigin], tile_len: Int
) -> Tuple[Int64, Int64]:
    comptime simd_w = simd_width_of[DType.int64]()
    var vec_min = SIMD[DType.int64, simd_w](Int64.max)
    var vec_max = SIMD[DType.int64, simd_w](Int64.min)
    var tail_min = Int64.max
    var tail_max = Int64.min

    @always_inline
    def minmax_body[
        width: Int
    ](idx: Int) {imm tile_in, mut vec_min, mut vec_max, mut tail_min, mut tail_max}:
        var v = tile_in.unsafe_load[width=width](idx)
        comptime if width == simd_w:
            vec_min = min(vec_min, rebind[SIMD[DType.int64, simd_w]](v))
            vec_max = max(vec_max, rebind[SIMD[DType.int64, simd_w]](v))
        else:
            tail_min = min(tail_min, v.reduce_min())
            tail_max = max(tail_max, v.reduce_max())

    vectorize[simd_w](tile_len, minmax_body)
    return (min(vec_min.reduce_min(), tail_min), max(vec_max.reduce_max(), tail_max))


@always_inline
def _check_int_chain_bounds(
    x_min: Int64,
    x_max: Int64,
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    op_start: Int,
    op_end: Int,
) -> Bool:
    """Propagate exact `[cur_min, cur_max]` per op in `Int128` to detect `Int64` overflow."""
    var cur_min = Int128(x_min)
    var cur_max = Int128(x_max)
    var min_i64 = Int128(Int64.min)
    var max_i64 = Int128(Int64.max)

    for op_idx in range(op_start, op_end):
        var op = ops_base[unsafe_offset=op_idx]
        var scale = Int128(op.i_p0)
        var bias = Int128(op.i_p1)
        var a = scale * cur_min + bias
        var b = scale * cur_max + bias
        if a < min_i64 or a > max_i64 or b < min_i64 or b > max_i64:
            return False
        cur_min = a if a < b else b
        cur_max = a if a > b else b
    return True


def _int_chain_tile_range_fn(
    tile_start: Int, tile_end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var ctx = raw_ctx.unsafe_bitcast[_IntChainCtx]()[]
    var ops_base = ctx.ops_base
    var op_start = ctx.op_start
    var op_end = ctx.op_end
    var in_base = ctx.in_base
    var out_base = ctx.out_base
    var n = ctx.total_len
    var status_ptr = ctx.status_ptr
    var num_ops = op_end - op_start
    comptime simd_w = simd_width_of[DType.int64]()

    if num_ops <= 0:
        for tile_idx in range(tile_start, tile_end):
            var elem_start = tile_idx * _ARROW_TILE_SIZE
            var elem_end = min(elem_start + _ARROW_TILE_SIZE, n)
            var tile_len = elem_end - elem_start
            var tile_in = in_base.unsafe_offset(elem_start)
            var tile_out = out_base.unsafe_offset(elem_start)

            @always_inline
            def vec_copy[width: Int](idx: Int) {imm tile_in, imm tile_out}:
                tile_out.unsafe_store(idx, tile_in.unsafe_load[width=width](idx))

            vectorize[simd_w](tile_len, vec_copy)
        return

    for tile_idx in range(tile_start, tile_end):
        if status_ptr[].load[ordering=Ordering.relaxed]() != 0:
            return

        var elem_start = tile_idx * _ARROW_TILE_SIZE
        var elem_end = min(elem_start + _ARROW_TILE_SIZE, n)
        var tile_len = elem_end - elem_start
        var tile_in = in_base.unsafe_offset(elem_start)
        var tile_out = out_base.unsafe_offset(elem_start)

        var minmax = _tile_int_minmax(tile_in, tile_len)
        if not _check_int_chain_bounds(
            minmax[0], minmax[1], ops_base, op_start, op_end
        ):
            var expected: Int32 = 0
            _ = status_ptr[].compare_exchange[
                success_ordering=Ordering.release,
                failure_ordering=Ordering.relaxed,
            ](expected, _NATIVE_STATUS_OVERFLOW)
            return

        if num_ops == 1:
            var op0 = ops_base[unsafe_offset=op_start]
            var s = op0.i_p0
            var b = op0.i_p1

            @always_inline
            def vec_int1[
                width: Int
            ](idx: Int) {imm tile_in, imm tile_out, imm s, imm b}:
                var v = tile_in.unsafe_load[width=width](idx)
                tile_out.unsafe_store(idx, v * s + b)

            vectorize[simd_w](tile_len, vec_int1)
        else:

            @always_inline
            def vec_int_chain[
                width: Int
            ](
                idx: Int
            ) {imm tile_in, imm tile_out, imm ops_base, imm op_start, imm op_end}:
                var v = tile_in.unsafe_load[width=width](idx)
                for op_idx in range(op_start, op_end):
                    var op = ops_base[unsafe_offset=op_idx]
                    v = v * op.i_p0 + op.i_p1
                tile_out.unsafe_store(idx, v)

            vectorize[simd_w](tile_len, vec_int_chain)


def eval_arrow_int_chain_simd(
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    op_start: Int,
    op_end: Int,
    in_ptr: Pointer[Int64, ImmUntrackedOrigin],
    n: Int,
    out_status: Pointer[Int32, MutUntrackedOrigin],
) -> List[Int64]:
    """Evaluate a fused chain of Arrow `Int64` linear ops with exact `Int128` overflow checks.

    For each `_ARROW_TILE_SIZE` cache tile, computes exact `[x_min, x_max]` in
    `Int64` SIMD, then propagates `[cur_min, cur_max]` per op in `Int128` across
    `[op_start, op_end)` (triggering `_NATIVE_STATUS_OVERFLOW` immediately if any
    intermediate op overflows `Int64`, even before a `scale == 0` op). When safe,
    evaluates the entire chain in `Int64` SIMD registers in a single pass.

    Args:
        ops_base: Pointer to contiguous `_NativeOp` array (`_OP_ARROW_INT_LINEAR`).
        op_start: Inclusive starting op index.
        op_end: Exclusive ending op index.
        in_ptr: Borrowed contiguous `Int64` input pointer.
        n: Number of elements to process.
        out_status: Output status pointer set to `0` on success or
            `_NATIVE_STATUS_OVERFLOW` (`-4`) on `Int64` overflow.

    Returns:
        Newly allocated `List[Int64]` on success, or an empty `List[Int64]` on
        overflow or `n <= 0`.
    """
    if n <= 0:
        out_status[] = 0
        return List[Int64]()

    var out = List[Int64](unsafe_uninit_length=n)
    var out_ptr = out.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var status = Atomic[Int32](0)
    var status_ptr = Pointer(to=status).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var num_tiles = ceildiv(n, _ARROW_TILE_SIZE)

    var ctx = _IntChainCtx(
        ops_base=ops_base,
        op_start=op_start,
        op_end=op_end,
        in_base=in_ptr,
        out_base=out_ptr,
        total_len=n,
        status_ptr=status_ptr,
    )
    var raw_ctx = (
        Pointer(to=ctx)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    if n >= _ARROW_PAR_THRESHOLD and num_tiles > 1:
        WorkStealingPool.global_pool()[].parallel_for[
            _int_chain_tile_range_fn
        ](num_tiles, 1, raw_ctx)
    else:
        _int_chain_tile_range_fn(0, num_tiles, raw_ctx)

    keep(ctx)
    keep(out)
    var final_status = status.load[ordering=Ordering.acquire]()
    out_status[] = final_status
    if final_status != 0:
        return List[Int64]()
    return out^
