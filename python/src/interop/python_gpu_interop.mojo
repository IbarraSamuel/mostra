"""MAX GPU-accelerated Python interoperability extension entrypoint for `mojo_mostra`.

Uses Modular's optional MAX SDK (`max.gpu`, `max.gpu.host`). Portions of MAX are
governed by the MAX License (https://www.modular.com/legal/max-license) and the
Apache License 2.0 with LLVM Exceptions; see `NOTICE` for details.
"""

from std.algorithm import vectorize
from std.atomic import Atomic, Ordering
from std.benchmark import keep
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.ffi import _Global
from std.math import ceildiv, max, min
from std.memory import Layout, ThinAllocation, alloc, dealloc, unsafe_destroy_n
from std.python import PythonObject
from std.sys import has_accelerator
from std.sys.info import CompilationTarget, simd_width_of
from std.utils.static_tuple import StaticTuple
from max.gpu import global_idx
from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    DeviceFunction,
    DeviceGraph,
    DeviceGraphBuilder,
    DeviceGraphCache,
    HostBuffer,
)
from src._internal.os_sync import OsMutex
from src.interop._py_buffer_dlpack import kDLCUDA, kDLMetal, kDLROCM
from src.interop.python_interop import (
    _GPU_BLOCK_SIZE,
    _NATIVE_STATUS_OVERFLOW,
    _OP_ARROW_FLOAT_LINEAR,
    _OP_ARROW_FLOAT_POLY,
    _OP_ARROW_INT_LINEAR,
    _DevCopyToHostFn,
    _DevReleaseFn,
    _DevRetainFn,
    _GpuDeviceBufferDesc,
    _GpuDlpackChainFn,
    _init_mojo_mostra_module,
    _NativeOp,
    _register_gpu_backend,
)


comptime _GPU_FUSED_MAX_OPS: Int = 16
comptime _GPU_INIT_CAP: Int = 1024
comptime _GPU_MAX_POOL_SLOTS: Int = 32
comptime _GPU_MAX_GRAPH_CACHE: Int = 256
comptime _F64_SIMD_W: Int = simd_width_of[DType.float64]()
comptime _I64_SIMD_W: Int = simd_width_of[DType.int64]()


# ===----------------------------------------------------------------------=== #
# Register / Constant Op-Table & Fused GPU Kernels
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _GpuOpDesc[dtype: DType](
    Copyable, Defaultable, DevicePassable, Movable, TrivialRegisterPassable
):
    """Single elementwise GPU op descriptor passed inside `_GpuOpTable`."""

    var op_kind: Int32
    var _pad: Int32
    var p0: Scalar[Self.dtype]
    var p1: Scalar[Self.dtype]
    var p2: Scalar[Self.dtype]

    comptime device_type: AnyType = Self

    def __init__(out self):
        self.op_kind = _OP_ARROW_FLOAT_LINEAR
        self._pad = 0
        self.p0 = 1
        self.p1 = 0
        self.p2 = 0

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)


@fieldwise_init
struct _GpuOpTable[dtype: DType](
    Copyable, Defaultable, DevicePassable, Movable, TrivialRegisterPassable
):
    """Fixed-capacity register/constant table of up to 16 fused GPU ops."""

    var count: Int32
    var _pad: Int32
    var ops: StaticTuple[_GpuOpDesc[Self.dtype], _GPU_FUSED_MAX_OPS]

    comptime device_type: AnyType = Self

    def __init__(out self):
        self.count = 0
        self._pad = 0
        self.ops = StaticTuple[_GpuOpDesc[Self.dtype], _GPU_FUSED_MAX_OPS](
            _GpuOpDesc[Self.dtype]()
        )

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        encoder.encode(self, target)


def _gpu_arrow_f32_fused_kernel(
    inp: Pointer[Float32, ImmUntrackedOrigin],
    output: Pointer[Float32, MutUntrackedOrigin],
    table: _GpuOpTable[DType.float32],
    n: Int64,
):
    """Execute up to 16 fused `Float32` linear/poly ops in 1 global read + 1 global write."""
    var tid = global_idx.x
    if tid < Int(n):
        var x = inp[unsafe_offset=tid]
        var cnt = Int(table.count)
        for i in range(cnt):
            var op = table.ops[i]
            if op.op_kind == _OP_ARROW_FLOAT_LINEAR:
                x = op.p0 * x + op.p1
            else:
                x = (op.p2 * x + op.p1) * x + op.p0
        output[unsafe_offset=tid] = x


def _gpu_arrow_f64_fused_kernel(
    inp: Pointer[Float64, ImmUntrackedOrigin],
    output: Pointer[Float64, MutUntrackedOrigin],
    table: _GpuOpTable[DType.float64],
    n: Int64,
):
    """Execute up to 16 fused `Float64` linear/poly ops in 1 global read + 1 global write."""
    var tid = global_idx.x
    if tid < Int(n):
        var x = inp[unsafe_offset=tid]
        var cnt = Int(table.count)
        for i in range(cnt):
            var op = table.ops[i]
            if op.op_kind == _OP_ARROW_FLOAT_LINEAR:
                x = op.p0 * x + op.p1
            else:
                x = (op.p2 * x + op.p1) * x + op.p0
        output[unsafe_offset=tid] = x


def _gpu_arrow_i64_linear_kernel(
    inp: Pointer[Int64, ImmUntrackedOrigin],
    output: Pointer[Int64, MutUntrackedOrigin],
    scale: Int64,
    bias: Int64,
    n: Int64,
):
    """Execute an `Int64` linear affine stage on GPU."""
    var tid = global_idx.x
    if tid < Int(n):
        output[unsafe_offset=tid] = inp[unsafe_offset=tid] * scale + bias


def _gpu_arrow_i64_linear_checked_kernel(
    inp: Pointer[Int64, ImmUntrackedOrigin],
    output: Pointer[Int64, MutUntrackedOrigin],
    scale: Int64,
    bias: Int64,
    valid_lo: Int64,
    valid_hi: Int64,
    overflow_flag: Pointer[Int32, MutUntrackedOrigin],
    n: Int64,
):
    """Execute an `Int64` linear stage on GPU with exact bounds-based overflow detection."""
    var tid = global_idx.x
    if tid < Int(n):
        var x = inp[unsafe_offset=tid]
        if x < valid_lo or x > valid_hi:
            overflow_flag[unsafe_offset=0] = Int32(1)
        else:
            output[unsafe_offset=tid] = x * scale + bias


# ===----------------------------------------------------------------------=== #
# SIMD Host Staging & Exact Int64 Overflow Validation Helpers
# ===----------------------------------------------------------------------=== #


@always_inline
def _simd_f64_to_f32(
    src: Pointer[Float64, ImmUntrackedOrigin],
    dst: Pointer[Float32, MutUntrackedOrigin],
    n: Int,
):
    """Convert `n` contiguous `Float64` values to `Float32` using SIMD vectorization."""

    @always_inline
    def _conv[width: Int](idx: Int) {imm src, imm dst}:
        dst.unsafe_store(
            idx, src.unsafe_load[width=width](idx).cast[DType.float32]()
        )

    vectorize[_F64_SIMD_W](n, _conv)


@always_inline
def _simd_f32_to_f64(
    src: Pointer[Float32, ImmUntrackedOrigin],
    dst: Pointer[Float64, MutUntrackedOrigin],
    n: Int,
):
    """Widen `n` contiguous `Float32` values to `Float64` using SIMD vectorization."""

    @always_inline
    def _conv[width: Int](idx: Int) {imm src, imm dst}:
        dst.unsafe_store(
            idx, src.unsafe_load[width=width](idx).cast[DType.float64]()
        )

    vectorize[_F64_SIMD_W](n, _conv)


def _has_int64_linear_overflow(
    ptr: Pointer[Int64, ImmUntrackedOrigin], n: Int, scale: Int64, bias: Int64
) -> Bool:
    """Validate `scale * x + bias` across `n` `Int64` values in SIMD min/max + `Int128`."""
    if n <= 0 or scale == 0:
        return False
    var min_vec = SIMD[DType.int64, _I64_SIMD_W](Int64.max)
    var max_vec = SIMD[DType.int64, _I64_SIMD_W](Int64.min)
    var vec_end = (n // _I64_SIMD_W) * _I64_SIMD_W
    var idx = 0
    while idx < vec_end:
        var v = ptr.unsafe_load[width=_I64_SIMD_W](idx)
        min_vec = min(min_vec, v)
        max_vec = max(max_vec, v)
        idx += _I64_SIMD_W
    var x_min = min_vec.reduce_min()
    var x_max = max_vec.reduce_max()
    while idx < n:
        var x = ptr[unsafe_offset=idx]
        if x < x_min:
            x_min = x
        if x > x_max:
            x_max = x
        idx += 1
    var a = Int128(scale) * Int128(x_min) + Int128(bias)
    var b = Int128(scale) * Int128(x_max) + Int128(bias)
    return (
        a < Int128(Int64.min)
        or a > Int128(Int64.max)
        or b < Int128(Int64.min)
        or b > Int128(Int64.max)
    )


@always_inline
def _div_ceil_nonneg_i128(num: Int128, den: Int128) -> Int128:
    return (num + den - 1) // den


def _compute_int64_valid_bounds(
    scale: Int64, bias: Int64
) -> Tuple[Bool, Bool, Int64, Int64]:
    """Compute exact `(always_ok, always_overflow, valid_lo, valid_hi)` for `scale * x + bias`."""
    if scale == 0:
        return (True, False, Int64.min, Int64.max)
    var min_prod = Int128(Int64.min) - Int128(bias)
    var max_prod = Int128(Int64.max) - Int128(bias)
    var lo_bound: Int128
    var hi_bound: Int128
    var s: Int128
    if scale > 0:
        s = Int128(scale)
        lo_bound = min_prod
        hi_bound = max_prod
    else:
        s = -Int128(scale)
        lo_bound = -max_prod
        hi_bound = -min_prod

    var lo_128 = (
        _div_ceil_nonneg_i128(lo_bound, s) if lo_bound >= 0 else -(
            (-lo_bound) // s
        )
    )
    var hi_128 = (
        hi_bound // s if hi_bound >= 0 else -_div_ceil_nonneg_i128(
            -hi_bound, s
        )
    )

    if (
        lo_128 > hi_128
        or lo_128 > Int128(Int64.max)
        or hi_128 < Int128(Int64.min)
    ):
        return (False, True, Int64(0), Int64(-1))

    var valid_lo = Int64(max(lo_128, Int128(Int64.min)))
    var valid_hi = Int64(min(hi_128, Int128(Int64.max)))
    var always_ok = valid_lo == Int64.min and valid_hi == Int64.max
    return (always_ok, False, valid_lo, valid_hi)


# ===----------------------------------------------------------------------=== #
# Thread-Safe Process-Wide Cached GPU State, Pool & DeviceGraph Cache
# ===----------------------------------------------------------------------=== #


struct _MutexGuard:
    """Exception-safe RAII scope guard acquiring and releasing an `OsMutex`."""

    var _mtx: Pointer[OsMutex, MutUntrackedOrigin]

    def __init__(out self, mut mtx: OsMutex):
        self._mtx = Pointer(to=mtx).unsafe_origin_cast[MutUntrackedOrigin]()

    def __enter__(mut self):
        self._mtx[].lock()

    def __exit__(mut self):
        self._mtx[].unlock()


struct _GpuScratchSlot(Movable):
    """Reusable per-caller GPU device and pinned host scratch buffer slot."""

    var slot_ctx: Optional[DeviceContext[]]
    var f32_fused_fn: Optional[_F32FusedFn]
    var f64_fused_fn: Optional[_F64FusedFn]
    var i64_linear_fn: Optional[_I64LinearFn]
    var i64_linear_checked_fn: Optional[_I64LinearCheckedFn]

    var d_a_f32: Optional[DeviceBuffer[DType.float32]]
    var d_b_f32: Optional[DeviceBuffer[DType.float32]]
    var cap_f32: Int

    var d_a_f64: Optional[DeviceBuffer[DType.float64]]
    var d_b_f64: Optional[DeviceBuffer[DType.float64]]
    var cap_f64: Int

    var d_a_i64: Optional[DeviceBuffer[DType.int64]]
    var d_b_i64: Optional[DeviceBuffer[DType.int64]]
    var cap_i64: Int

    var h_f32_a: Optional[HostBuffer[DType.float32]]
    var h_f32_b: Optional[HostBuffer[DType.float32]]
    var cap_h_f32: Int

    var d_flag_i32: Optional[DeviceBuffer[DType.int32]]

    def __init__(out self):
        self.slot_ctx = None
        self.f32_fused_fn = None
        self.f64_fused_fn = None
        self.i64_linear_fn = None
        self.i64_linear_checked_fn = None
        self.d_a_f32 = None
        self.d_b_f32 = None
        self.cap_f32 = 0
        self.d_a_f64 = None
        self.d_b_f64 = None
        self.cap_f64 = 0
        self.d_a_i64 = None
        self.d_b_i64 = None
        self.cap_i64 = 0
        self.h_f32_a = None
        self.h_f32_b = None
        self.cap_h_f32 = 0
        self.d_flag_i32 = None

    def __init__(out self, ctx: DeviceContext[]):
        self.slot_ctx = ctx
        self.f32_fused_fn = None
        self.f64_fused_fn = None
        self.i64_linear_fn = None
        self.i64_linear_checked_fn = None
        self.d_a_f32 = None
        self.d_b_f32 = None
        self.cap_f32 = 0
        self.d_a_f64 = None
        self.d_b_f64 = None
        self.cap_f64 = 0
        self.d_a_i64 = None
        self.d_b_i64 = None
        self.cap_i64 = 0
        self.h_f32_a = None
        self.h_f32_b = None
        self.cap_h_f32 = 0
        self.d_flag_i32 = None

    def get_ctx(mut self) raises -> DeviceContext[]:
        if case .some(c) = self.slot_ctx:
            return c
        var c = DeviceContext()
        self.slot_ctx = c
        return c

    def get_f32_fused_fn(mut self, ctx: DeviceContext[]) raises -> _F32FusedFn:
        if case .some(fn_cached) = self.f32_fused_fn:
            return fn_cached
        var compiled = rebind[_F32FusedFn](
            ctx.compile_function[_gpu_arrow_f32_fused_kernel]()
        )
        self.f32_fused_fn = compiled
        return compiled

    def get_f64_fused_fn(mut self, ctx: DeviceContext[]) raises -> _F64FusedFn:
        if case .some(fn_cached) = self.f64_fused_fn:
            return fn_cached
        var compiled = rebind[_F64FusedFn](
            ctx.compile_function[_gpu_arrow_f64_fused_kernel]()
        )
        self.f64_fused_fn = compiled
        return compiled

    def get_i64_linear_fn(
        mut self, ctx: DeviceContext[]
    ) raises -> _I64LinearFn:
        if case .some(fn_cached) = self.i64_linear_fn:
            return fn_cached
        var compiled = rebind[_I64LinearFn](
            ctx.compile_function[_gpu_arrow_i64_linear_kernel]()
        )
        self.i64_linear_fn = compiled
        return compiled

    def get_i64_linear_checked_fn(
        mut self, ctx: DeviceContext[]
    ) raises -> _I64LinearCheckedFn:
        if case .some(fn_cached) = self.i64_linear_checked_fn:
            return fn_cached
        var compiled = rebind[_I64LinearCheckedFn](
            ctx.compile_function[_gpu_arrow_i64_linear_checked_kernel]()
        )
        self.i64_linear_checked_fn = compiled
        return compiled

    @staticmethod
    @always_inline
    def _next_cap(cur: Int, needed: Int) -> Int:
        var cap = cur if cur >= _GPU_INIT_CAP else _GPU_INIT_CAP
        while cap < needed:
            if cap > (Int.max // 2):
                return needed
            cap *= 2
        return cap

    def ensure_f32(mut self, ctx: DeviceContext[], n: Int) raises:
        if n <= self.cap_f32 and self.d_a_f32 and self.d_b_f32:
            return
        self.d_a_f32 = None
        self.d_b_f32 = None
        var new_cap = Self._next_cap(self.cap_f32, n)
        self.d_a_f32 = ctx.enqueue_create_buffer[DType.float32](new_cap)
        self.d_b_f32 = ctx.enqueue_create_buffer[DType.float32](new_cap)
        self.cap_f32 = new_cap

    def ensure_f64(mut self, ctx: DeviceContext[], n: Int) raises:
        if n <= self.cap_f64 and self.d_a_f64 and self.d_b_f64:
            return
        self.d_a_f64 = None
        self.d_b_f64 = None
        var new_cap = Self._next_cap(self.cap_f64, n)
        self.d_a_f64 = ctx.enqueue_create_buffer[DType.float64](new_cap)
        self.d_b_f64 = ctx.enqueue_create_buffer[DType.float64](new_cap)
        self.cap_f64 = new_cap

    def ensure_i64(mut self, ctx: DeviceContext[], n: Int) raises:
        if n <= self.cap_i64 and self.d_a_i64 and self.d_b_i64:
            return
        self.d_a_i64 = None
        self.d_b_i64 = None
        var new_cap = Self._next_cap(self.cap_i64, n)
        self.d_a_i64 = ctx.enqueue_create_buffer[DType.int64](new_cap)
        self.d_b_i64 = ctx.enqueue_create_buffer[DType.int64](new_cap)
        self.cap_i64 = new_cap

    def ensure_h_f32(mut self, ctx: DeviceContext[], n: Int) raises:
        if n <= self.cap_h_f32 and self.h_f32_a and self.h_f32_b:
            return
        self.h_f32_a = None
        self.h_f32_b = None
        var new_cap = Self._next_cap(self.cap_h_f32, n)
        self.h_f32_a = ctx.enqueue_create_host_buffer[DType.float32](new_cap)
        self.h_f32_b = ctx.enqueue_create_host_buffer[DType.float32](new_cap)
        self.cap_h_f32 = new_cap

    def ensure_flag_i32(
        mut self, ctx: DeviceContext[]
    ) raises -> DeviceBuffer[DType.int32]:
        if not self.d_flag_i32:
            self.d_flag_i32 = ctx.enqueue_create_buffer[DType.int32](1)
        return self.d_flag_i32.value()


comptime _F32FusedFn = DeviceFunction[
    _gpu_arrow_f32_fused_kernel,
    DeviceContext[].MaxPlugin.FunctionWrapper,
    target=DeviceContext[].target,
    compile_options=DeviceContext[].target.default_compile_options(),
]
comptime _F64FusedFn = DeviceFunction[
    _gpu_arrow_f64_fused_kernel,
    DeviceContext[].MaxPlugin.FunctionWrapper,
    target=DeviceContext[].target,
    compile_options=DeviceContext[].target.default_compile_options(),
]
comptime _I64LinearFn = DeviceFunction[
    _gpu_arrow_i64_linear_kernel,
    DeviceContext[].MaxPlugin.FunctionWrapper,
    target=DeviceContext[].target,
    compile_options=DeviceContext[].target.default_compile_options(),
]
comptime _I64LinearCheckedFn = DeviceFunction[
    _gpu_arrow_i64_linear_checked_kernel,
    DeviceContext[].MaxPlugin.FunctionWrapper,
    target=DeviceContext[].target,
    compile_options=DeviceContext[].target.default_compile_options(),
]


struct _GpuRuntimeState(Movable):
    """Process-wide cached MAX `DeviceContext`, scratch pool, and graph cache."""

    var ctx_lock: OsMutex
    var pool_lock: OsMutex
    var graph_lock: OsMutex
    var ctx_init_attempted: Bool
    var ctx: Optional[DeviceContext[]]
    var root_slot_handed_out: Bool
    var free_slots: List[_GpuScratchSlot]
    var graph_cache: DeviceGraphCache
    var graph_cache_count: Int

    def __init__(out self):
        self.ctx_lock = OsMutex(deferred=True)
        self.pool_lock = OsMutex(deferred=True)
        self.graph_lock = OsMutex(deferred=True)
        self.ctx_init_attempted = False
        self.ctx = None
        self.root_slot_handed_out = False
        self.free_slots = List[_GpuScratchSlot]()
        self.graph_cache = DeviceGraphCache()
        self.graph_cache_count = 0

    def init_locks(mut self):
        self.ctx_lock.init()
        self.pool_lock.init()
        self.graph_lock.init()

    def get_context(mut self) -> Optional[DeviceContext[]]:
        if self.ctx_init_attempted:
            return self.ctx
        with _MutexGuard(self.ctx_lock):
            if not self.ctx_init_attempted:
                try:
                    self.ctx = DeviceContext()
                except:
                    self.ctx = None
                self.ctx_init_attempted = True
            return self.ctx

    def checkout_slot(mut self) -> _GpuScratchSlot:
        var seed_root = False
        with _MutexGuard(self.pool_lock):
            if len(self.free_slots) > 0:
                return self.free_slots.pop()
            if not self.root_slot_handed_out:
                self.root_slot_handed_out = True
                seed_root = True
        if seed_root:
            if case .some(root_ctx) = self.get_context():
                return _GpuScratchSlot(root_ctx)
        return _GpuScratchSlot()

    def checkin_slot(mut self, var slot: _GpuScratchSlot):
        with _MutexGuard(self.pool_lock):
            if len(self.free_slots) < _GPU_MAX_POOL_SLOTS:
                self.free_slots.append(slot^)


struct _ScratchSlotGuard(Movable):
    """RAII / context-manager guard guaranteeing `_GpuScratchSlot` return on exit."""

    var state_ptr: Pointer[_GpuRuntimeState, MutUntrackedOrigin]
    var _slot: Optional[_GpuScratchSlot]

    def __init__(
        out self, state_ptr: Pointer[_GpuRuntimeState, MutUntrackedOrigin]
    ):
        self.state_ptr = state_ptr
        self._slot = state_ptr[].checkout_slot()

    def __init__(out self, *, deinit move: Self):
        self.state_ptr = move.state_ptr
        self._slot = move._slot^

    def __enter__(mut self):
        pass

    def __exit__(mut self):
        if self._slot:
            var s = self._slot.take()
            self.state_ptr[].checkin_slot(s^)

    def __deinit__(deinit self):
        if self._slot:
            var s = self._slot.take()
            self.state_ptr[].checkin_slot(s^)


struct _GpuRuntimeHandle(Movable):
    """Stable heap handle ensuring `OsMutex` inside `_GpuRuntimeState` never moves."""

    var ptr: Pointer[_GpuRuntimeState, MutUntrackedOrigin]

    def __init__(out self):
        var a = alloc(Layout[_GpuRuntimeState].single())
        self.ptr = a^.unsafe_leak().unsafe_origin_cast[MutUntrackedOrigin]()
        self.ptr.unsafe_write(_GpuRuntimeState())
        self.ptr[].init_locks()


def _init_gpu_runtime_handle() -> _GpuRuntimeHandle:
    return _GpuRuntimeHandle()


comptime _GPU_RUNTIME = _Global[
    StorageType=_GpuRuntimeHandle,
    "MOSTRA_GPU_RUNTIME_STATE",
    _init_gpu_runtime_handle,
]


def _get_gpu_runtime() -> Optional[
    Pointer[_GpuRuntimeState, MutUntrackedOrigin]
]:
    try:
        return _GPU_RUNTIME.get_or_create_ptr()[].ptr
    except:
        return None


# ===----------------------------------------------------------------------=== #
# Device-Resident Owner Ref-Counting & Copy-to-Host C-ABI Callbacks
# ===----------------------------------------------------------------------=== #


struct _GpuDeviceOwner(Movable):
    """Atomic ref-counted owner keeping a `DeviceBuffer` alive for device `ArrowBuffer`s."""

    var refcount: Atomic[Int64]
    var buf_f32: Optional[DeviceBuffer[DType.float32]]
    var buf_f64: Optional[DeviceBuffer[DType.float64]]
    var buf_i64: Optional[DeviceBuffer[DType.int64]]

    def __init__(out self, *, var f32: DeviceBuffer[DType.float32]):
        self.refcount = Atomic[Int64](1)
        self.buf_f32 = f32^
        self.buf_f64 = None
        self.buf_i64 = None

    def __init__(out self, *, var f64: DeviceBuffer[DType.float64]):
        self.refcount = Atomic[Int64](1)
        self.buf_f32 = None
        self.buf_f64 = f64^
        self.buf_i64 = None

    def __init__(out self, *, var i64: DeviceBuffer[DType.int64]):
        self.refcount = Atomic[Int64](1)
        self.buf_f32 = None
        self.buf_f64 = None
        self.buf_i64 = i64^


def _gpu_dev_retain(
    owner_ctx: Optional[OpaquePointer[MutUntrackedOrigin]]
) abi("C"):
    if case .some(ctx) = owner_ctx:
        var p = ctx.unsafe_bitcast[_GpuDeviceOwner]()
        _ = p[].refcount.fetch_add[ordering=Ordering.relaxed](1)


def _gpu_dev_release(
    owner_ctx: Optional[OpaquePointer[MutUntrackedOrigin]]
) abi("C"):
    if case .some(ctx) = owner_ctx:
        var p = ctx.unsafe_bitcast[_GpuDeviceOwner]()
        if p[].refcount.fetch_sub[ordering=Ordering.acquire_release](1) == 1:
            unsafe_destroy_n(p, 1)
            dealloc(
                ThinAllocation(unsafe_owned_ptr=p).unsafe_with_layout(
                    Layout[_GpuDeviceOwner].single()
                )
            )


def _gpu_dev_copy_to_host(
    owner_ctx: Optional[OpaquePointer[MutUntrackedOrigin]],
    dev_ptr_addr: Int,
    n: Int,
    dtype_bits: UInt8,
    is_int: Bool,
    out_host_ptr: OpaquePointer[MutUntrackedOrigin],
) abi("C") -> Int32:
    """Copy a device-resident buffer (owned or external DLPack) to pre-allocated host memory."""
    _ = owner_ctx
    if n <= 0:
        return 0
    if dev_ptr_addr == 0:
        return 1
    comptime if has_accelerator():
        var state_opt = _get_gpu_runtime()
        guard case .some(state_ptr) = state_opt else:
            return -1
        try:
            var slot_guard = _ScratchSlotGuard(state_ptr)
            with slot_guard:
                var ctx = slot_guard._slot.value().get_ctx()
                if is_int:
                    if dtype_bits != 64:
                        return 1
                    var d_in = DeviceBuffer[DType.int64](
                        ctx,
                        Pointer[Int64, MutUntrackedOrigin](
                            unsafe_from_address=dev_ptr_addr
                        ),
                        n,
                        owning=False,
                    )
                    ctx.enqueue_copy(
                        out_host_ptr.unsafe_bitcast[Int64](),
                        d_in,
                    )
                    ctx.synchronize()
                    keep(d_in)
                    return 0

                if dtype_bits == 64:
                    var d_in = DeviceBuffer[DType.float64](
                        ctx,
                        Pointer[Float64, MutUntrackedOrigin](
                            unsafe_from_address=dev_ptr_addr
                        ),
                        n,
                        owning=False,
                    )
                    ctx.enqueue_copy(
                        out_host_ptr.unsafe_bitcast[Float64](),
                        d_in,
                    )
                    ctx.synchronize()
                    keep(d_in)
                    return 0

                if dtype_bits == 32:
                    slot_guard._slot.value().ensure_h_f32(ctx, n)
                    var h_buf = slot_guard._slot.value().h_f32_b.value()
                    var h_ptr = h_buf.unsafe_ptr()
                    var d_in = DeviceBuffer[DType.float32](
                        ctx,
                        Pointer[Float32, MutUntrackedOrigin](
                            unsafe_from_address=dev_ptr_addr
                        ),
                        n,
                        owning=False,
                    )
                    ctx.enqueue_copy(h_ptr, d_in)
                    ctx.synchronize()
                    _simd_f32_to_f64(
                        h_ptr.as_imm(),
                        out_host_ptr.unsafe_bitcast[Float64](),
                        n,
                    )
                    keep(d_in)
                    keep(h_buf)
                    return 0
                return 1
        except:
            return 1
    return -1


# ===----------------------------------------------------------------------=== #
# Op-Table Builders & CUDA/HIP DeviceGraph Cache/Replay Helpers
# ===----------------------------------------------------------------------=== #


def _build_f32_op_tables(
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    run_start: Int,
    run_end: Int,
) -> List[_GpuOpTable[DType.float32]]:
    """Chunk `[run_start, run_end)` into 16-op `_GpuOpTable[DType.float32]` passes."""
    var total_ops = run_end - run_start
    var num_chunks = ceildiv(total_ops, _GPU_FUSED_MAX_OPS)
    var tables = List[_GpuOpTable[DType.float32]](capacity=num_chunks)
    var cur = run_start
    for _ in range(num_chunks):
        var chunk_end = min(cur + _GPU_FUSED_MAX_OPS, run_end)
        var table = _GpuOpTable[DType.float32]()
        table.count = Int32(chunk_end - cur)
        for i in range(chunk_end - cur):
            var op = ops_base[unsafe_offset=cur + i]
            table.ops[i] = _GpuOpDesc[DType.float32](
                op.op_kind,
                0,
                Float32(op.f_p0),
                Float32(op.f_p1),
                Float32(op.f_p2),
            )
        tables.append(table)
        cur = chunk_end
    return tables^


def _build_f64_op_tables(
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    run_start: Int,
    run_end: Int,
) -> List[_GpuOpTable[DType.float64]]:
    """Chunk `[run_start, run_end)` into 16-op `_GpuOpTable[DType.float64]` passes."""
    var total_ops = run_end - run_start
    var num_chunks = ceildiv(total_ops, _GPU_FUSED_MAX_OPS)
    var tables = List[_GpuOpTable[DType.float64]](capacity=num_chunks)
    var cur = run_start
    for _ in range(num_chunks):
        var chunk_end = min(cur + _GPU_FUSED_MAX_OPS, run_end)
        var table = _GpuOpTable[DType.float64]()
        table.count = Int32(chunk_end - cur)
        for i in range(chunk_end - cur):
            var op = ops_base[unsafe_offset=cur + i]
            table.ops[i] = _GpuOpDesc[DType.float64](
                op.op_kind,
                0,
                op.f_p0,
                op.f_p1,
                op.f_p2,
            )
        tables.append(table)
        cur = chunk_end
    return tables^


@always_inline
def _f64_bits(v: Float64) -> UInt64:
    var tmp = v
    return Pointer(to=tmp).unsafe_bitcast[UInt64]()[]


def _make_f64_graph_key(
    d_a_addr: Int,
    d_b_addr: Int,
    n: Int,
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    run_start: Int,
    run_end: Int,
) -> String:
    var key = String("f64|", d_a_addr, "|", d_b_addr, "|", n)
    for idx in range(run_start, run_end):
        var op = ops_base[unsafe_offset=idx]
        key.write(
            "|",
            op.op_kind,
            ":",
            _f64_bits(op.f_p0),
            ":",
            _f64_bits(op.f_p1),
            ":",
            _f64_bits(op.f_p2),
        )
    return key^


def _launch_f64_chain_with_graph_or_direct(
    state_ptr: Pointer[_GpuRuntimeState, MutUntrackedOrigin],
    mut slot: _GpuScratchSlot,
    ctx: DeviceContext[],
    d_a_view: DeviceBuffer[DType.float64],
    d_b_view: DeviceBuffer[DType.float64],
    tables: List[_GpuOpTable[DType.float64]],
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    run_start: Int,
    run_end: Int,
    n: Int,
) raises -> Bool:
    """Launch fused `Float64` chunk(s) using cached `DeviceGraph` on CUDA/HIP when available.

    Returns `True` if output landed in `d_b_view`, `False` if in `d_a_view`.
    """
    var num_chunks = len(tables)
    var compiled_fn = slot.get_f64_fused_fn(ctx)
    var grid = ceildiv(n, _GPU_BLOCK_SIZE)
    var out_is_b = (num_chunks % 2) == 1

    comptime if not CompilationTarget.is_macos():
        var api_name = ctx.api()
        if api_name == "cuda" or api_name == "hip":
            var key = _make_f64_graph_key(
                Int(d_a_view.unsafe_ptr()),
                Int(d_b_view.unsafe_ptr()),
                n,
                ops_base,
                run_start,
                run_end,
            )
            var tables_ptr = tables.unsafe_ptr()
            try:
                with _MutexGuard(state_ptr[].graph_lock):
                    var found = state_ptr[].graph_cache.lookup(key)
                    if case .some(cached_graph) = found:
                        cached_graph.replay()
                        return out_is_b

                    def build(mut builder: DeviceGraphBuilder) raises {imm}:
                        var deps = List[type_of(builder).Node]()
                        for chunk_idx in range(num_chunks):
                            var tbl = tables_ptr[unsafe_offset=chunk_idx]
                            var src_v = (
                                d_a_view if (chunk_idx % 2 == 0) else d_b_view
                            )
                            var dst_v = (
                                d_b_view if (chunk_idx % 2 == 0) else d_a_view
                            )
                            var node = builder.add_function(
                                compiled_fn,
                                src_v,
                                dst_v,
                                tbl,
                                Int64(n),
                                grid_dim=grid,
                                block_dim=_GPU_BLOCK_SIZE,
                                dependencies=deps^,
                            )
                            deps = List[type_of(builder).Node]()
                            deps.append(node)

                    var graph = DeviceGraph.create(ctx, build)
                    keep(tables)
                    if state_ptr[].graph_cache_count >= _GPU_MAX_GRAPH_CACHE:
                        state_ptr[].graph_cache = DeviceGraphCache()
                        state_ptr[].graph_cache_count = 0
                    var cached = state_ptr[].graph_cache.cache(key^, graph^)
                    state_ptr[].graph_cache_count += 1
                    cached.replay()
                    return out_is_b
            except:
                pass

    for chunk_idx in range(num_chunks):
        var src_v = d_a_view if (chunk_idx % 2 == 0) else d_b_view
        var dst_v = d_b_view if (chunk_idx % 2 == 0) else d_a_view
        ctx.enqueue_function(
            compiled_fn,
            src_v,
            dst_v,
            tables[chunk_idx],
            Int64(n),
            grid_dim=grid,
            block_dim=_GPU_BLOCK_SIZE,
        )
    return out_is_b


def _exec_host_float64_chain(
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    run_start: Int,
    run_end: Int,
    in_ptr: Pointer[Float64, ImmUntrackedOrigin],
    out_ptr: Pointer[Float64, MutUntrackedOrigin],
    n: Int,
) -> Int32:
    """Shared host-staged fused GPU float execution over `(in_ptr, out_ptr, n)`."""
    if n <= 0 or run_end <= run_start:
        return 0
    comptime if has_accelerator():
        var state_opt = _get_gpu_runtime()
        guard case .some(state_ptr) = state_opt else:
            return -1
        try:
            var slot_guard = _ScratchSlotGuard(state_ptr)
            with slot_guard:
                var ctx = slot_guard._slot.value().get_ctx()
                var grid = ceildiv(n, _GPU_BLOCK_SIZE)
                comptime if CompilationTarget.is_macos():
                    slot_guard._slot.value().ensure_f32(ctx, n)
                    slot_guard._slot.value().ensure_h_f32(ctx, n)
                    var h_a = slot_guard._slot.value().h_f32_a.value()
                    var h_b = slot_guard._slot.value().h_f32_b.value()
                    var d_a = slot_guard._slot.value().d_a_f32.value()
                    var d_b = slot_guard._slot.value().d_b_f32.value()

                    _simd_f64_to_f32(in_ptr, h_a.unsafe_ptr(), n)
                    var d_a_view = d_a.create_sub_buffer[DType.float32](0, n)
                    var d_b_view = d_b.create_sub_buffer[DType.float32](0, n)
                    ctx.enqueue_copy(d_a_view, h_a.unsafe_ptr().as_imm())

                    var tables = _build_f32_op_tables(
                        ops_base, run_start, run_end
                    )
                    var compiled_fn = slot_guard._slot.value().get_f32_fused_fn(ctx)
                    var num_chunks = len(tables)
                    for chunk_idx in range(num_chunks):
                        var src_v = (
                            d_a_view if (chunk_idx % 2 == 0) else d_b_view
                        )
                        var dst_v = (
                            d_b_view if (chunk_idx % 2 == 0) else d_a_view
                        )
                        ctx.enqueue_function(
                            compiled_fn,
                            src_v,
                            dst_v,
                            tables[chunk_idx],
                            Int64(n),
                            grid_dim=grid,
                            block_dim=_GPU_BLOCK_SIZE,
                        )

                    var final_view = (
                        d_b_view if (num_chunks % 2 == 1) else d_a_view
                    )
                    ctx.enqueue_copy(h_b.unsafe_ptr(), final_view)
                    ctx.synchronize()
                    _simd_f32_to_f64(h_b.unsafe_ptr().as_imm(), out_ptr, n)
                    keep(h_a)
                    keep(h_b)
                    keep(d_a_view)
                    keep(d_b_view)
                    return 0
                else:
                    slot_guard._slot.value().ensure_f64(ctx, n)
                    var d_a = slot_guard._slot.value().d_a_f64.value()
                    var d_b = slot_guard._slot.value().d_b_f64.value()
                    var d_a_view = d_a.create_sub_buffer[DType.float64](0, n)
                    var d_b_view = d_b.create_sub_buffer[DType.float64](0, n)
                    ctx.enqueue_copy(d_a_view, in_ptr)

                    var tables = _build_f64_op_tables(
                        ops_base, run_start, run_end
                    )
                    var out_is_b = _launch_f64_chain_with_graph_or_direct(
                        state_ptr,
                        slot_guard._slot.value(),
                        ctx,
                        d_a_view,
                        d_b_view,
                        tables,
                        ops_base,
                        run_start,
                        run_end,
                        n,
                    )
                    var final_view = d_b_view if out_is_b else d_a_view
                    ctx.enqueue_copy(out_ptr, final_view)
                    ctx.synchronize()
                    keep(d_a_view)
                    keep(d_b_view)
                    return 0
        except:
            return 1
    return -1


# ===----------------------------------------------------------------------=== #
# Registered GPU Backend Entrypoints
# ===----------------------------------------------------------------------=== #


def _run_gpu_arrow_float_chain(
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    run_start: Int,
    run_end: Int,
    data_ptr: Pointer[List[Float64], MutUntrackedOrigin],
) abi("C") -> Int32:
    """Execute one or more consecutive GPU float stages on the cached `DeviceContext`."""
    var n = len(data_ptr[])
    if n == 0:
        return 0
    var base = data_ptr[].unsafe_ptr()
    return _exec_host_float64_chain(
        ops_base,
        run_start,
        run_end,
        base.as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
        base.unsafe_origin_cast[MutUntrackedOrigin](),
        n,
    )


def _run_gpu_arrow_int_linear(
    scale: Int64,
    bias: Int64,
    data_ptr: Pointer[List[Int64], MutUntrackedOrigin],
) abi("C") -> Int32:
    """Execute an `Int64` linear stage on the GPU after SIMD/Int128 overflow validation."""
    var n = len(data_ptr[])
    if n == 0:
        return 0
    var base = data_ptr[].unsafe_ptr()
    var imm_ptr = base.as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
    if _has_int64_linear_overflow(imm_ptr, n, scale, bias):
        return _NATIVE_STATUS_OVERFLOW
    comptime if has_accelerator():
        var state_opt = _get_gpu_runtime()
        guard case .some(state_ptr) = state_opt else:
            return -1
        try:
            var slot_guard = _ScratchSlotGuard(state_ptr)
            with slot_guard:
                var ctx = slot_guard._slot.value().get_ctx()
                slot_guard._slot.value().ensure_i64(ctx, n)
                var d_a = slot_guard._slot.value().d_a_i64.value()
                var d_b = slot_guard._slot.value().d_b_i64.value()
                var d_a_view = d_a.create_sub_buffer[DType.int64](0, n)
                var d_b_view = d_b.create_sub_buffer[DType.int64](0, n)
                ctx.enqueue_copy(d_a_view, imm_ptr)

                var compiled_fn = slot_guard._slot.value().get_i64_linear_fn(ctx)
                var grid = ceildiv(n, _GPU_BLOCK_SIZE)
                var launched_via_graph = False
                comptime if not CompilationTarget.is_macos():
                    var api_name = ctx.api()
                    if api_name == "cuda" or api_name == "hip":
                        var key = String(
                            "i64|",
                            Int(d_a_view.unsafe_ptr()),
                            "|",
                            Int(d_b_view.unsafe_ptr()),
                            "|",
                            n,
                            "|",
                            scale,
                            "|",
                            bias,
                        )
                        try:
                            with _MutexGuard(state_ptr[].graph_lock):
                                var found = state_ptr[].graph_cache.lookup(key)
                                if case .some(cached_graph) = found:
                                    cached_graph.replay()
                                    launched_via_graph = True
                                else:

                                    def build(
                                        mut builder: DeviceGraphBuilder
                                    ) raises {imm}:
                                        _ = builder.add_function(
                                            compiled_fn,
                                            d_a_view,
                                            d_b_view,
                                            scale,
                                            bias,
                                            Int64(n),
                                            grid_dim=grid,
                                            block_dim=_GPU_BLOCK_SIZE,
                                            dependencies=[],
                                        )

                                    var graph = DeviceGraph.create(ctx, build)
                                    if (
                                        state_ptr[].graph_cache_count
                                        >= _GPU_MAX_GRAPH_CACHE
                                    ):
                                        state_ptr[].graph_cache = (
                                            DeviceGraphCache()
                                        )
                                        state_ptr[].graph_cache_count = 0
                                    var cached = state_ptr[].graph_cache.cache(
                                        key^, graph^
                                    )
                                    state_ptr[].graph_cache_count += 1
                                    cached.replay()
                                    launched_via_graph = True
                        except:
                            launched_via_graph = False

                if not launched_via_graph:
                    ctx.enqueue_function(
                        compiled_fn,
                        d_a_view,
                        d_b_view,
                        scale,
                        bias,
                        Int64(n),
                        grid_dim=grid,
                        block_dim=_GPU_BLOCK_SIZE,
                    )

                ctx.enqueue_copy(
                    base.unsafe_origin_cast[MutUntrackedOrigin](), d_b_view
                )
                ctx.synchronize()
                keep(d_a_view)
                keep(d_b_view)
                return 0
        except:
            return 1
    return -1


def _run_gpu_arrow_float_linear_buf(
    in_ptr: Pointer[Float64, ImmUntrackedOrigin],
    out_ptr: Pointer[Float64, MutUntrackedOrigin],
    n: Int,
    scale: Float64,
    bias: Float64,
) abi("C") -> Int32:
    """Execute a pointer-to-pointer `Float64` linear stage on the GPU."""
    if n <= 0:
        return 0
    var single_op = _NativeOp(
        _OP_ARROW_FLOAT_LINEAR,
        0,
        0,
        0,
        1,
        0,
        scale,
        bias,
        0.0,
    )
    var op_ptr = Pointer(to=single_op).as_imm().unsafe_origin_cast[
        ImmUntrackedOrigin
    ]()
    var st = _exec_host_float64_chain(op_ptr, 0, 1, in_ptr, out_ptr, n)
    keep(single_op)
    return st


def _run_gpu_dlpack_chain(
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    run_start: Int,
    run_end: Int,
    in_dev_ptr_addr: Int,
    in_length: Int,
    in_device_type: Int32,
    in_device_id: Int32,
    in_dtype_bits: UInt8,
    in_is_int: Bool,
    out_desc: Pointer[_GpuDeviceBufferDesc, MutUntrackedOrigin],
) abi("C") -> Int32:
    """Execute a device-resident DLPack chain with zero host staging."""
    if in_length <= 0 or run_end <= run_start or in_dev_ptr_addr == 0:
        return -1

    comptime if has_accelerator():
        comptime if CompilationTarget.is_macos():
            if in_device_type != kDLMetal:
                return -1
        else:
            if in_device_type != kDLCUDA and in_device_type != kDLROCM:
                return -1

        var state_opt = _get_gpu_runtime()
        guard case .some(state_ptr) = state_opt else:
            return -1

        try:
            var slot_guard = _ScratchSlotGuard(state_ptr)
            with slot_guard:
                var ctx = slot_guard._slot.value().get_ctx()
                comptime if not CompilationTarget.is_macos():
                    var api_name = ctx.api()
                    if api_name == "cuda" and in_device_type != kDLCUDA:
                        return -1
                    if api_name == "hip" and in_device_type != kDLROCM:
                        return -1
                    if api_name != "cuda" and api_name != "hip":
                        return -1

                var grid = ceildiv(in_length, _GPU_BLOCK_SIZE)

                if in_is_int:
                    if in_dtype_bits != 64:
                        return -1
                    var op = ops_base[unsafe_offset=run_start]
                    if op.op_kind != _OP_ARROW_INT_LINEAR:
                        return -2
                    var bounds = _compute_int64_valid_bounds(op.i_p0, op.i_p1)
                    if bounds[1]:
                        return _NATIVE_STATUS_OVERFLOW

                    var d_in = DeviceBuffer[DType.int64](
                        ctx,
                        Pointer[Int64, MutUntrackedOrigin](
                            unsafe_from_address=in_dev_ptr_addr
                        ),
                        in_length,
                        owning=False,
                    )
                    var d_out = ctx.enqueue_create_buffer[DType.int64](
                        in_length
                    )
                    if bounds[0]:
                        var fn_unck = slot_guard._slot.value().get_i64_linear_fn(ctx)
                        ctx.enqueue_function(
                            fn_unck,
                            d_in,
                            d_out,
                            op.i_p0,
                            op.i_p1,
                            Int64(in_length),
                            grid_dim=grid,
                            block_dim=_GPU_BLOCK_SIZE,
                        )
                        ctx.synchronize()
                    else:
                        var d_flag = slot_guard._slot.value().ensure_flag_i32(ctx)
                        d_flag.enqueue_fill(Int32(0))
                        var fn_chk = slot_guard._slot.value().get_i64_linear_checked_fn(
                            ctx
                        )
                        ctx.enqueue_function(
                            fn_chk,
                            d_in,
                            d_out,
                            op.i_p0,
                            op.i_p1,
                            bounds[2],
                            bounds[3],
                            d_flag,
                            Int64(in_length),
                            grid_dim=grid,
                            block_dim=_GPU_BLOCK_SIZE,
                        )
                        var host_flag: Int32 = 0
                        ctx.enqueue_copy(
                            Pointer(to=host_flag).unsafe_origin_cast[
                                MutUntrackedOrigin
                            ](),
                            d_flag,
                        )
                        ctx.synchronize()
                        keep(d_flag)
                        if host_flag != 0:
                            keep(d_in)
                            return _NATIVE_STATUS_OVERFLOW

                    keep(d_in)
                    var out_addr = Int(d_out.unsafe_ptr())
                    var owner_alloc = alloc(Layout[_GpuDeviceOwner].single())
                    var owner_ptr = owner_alloc^.unsafe_leak()
                    owner_ptr.unsafe_write(_GpuDeviceOwner(i64=d_out^))
                    out_desc[] = _GpuDeviceBufferDesc(
                        out_addr,
                        in_length,
                        in_device_type,
                        in_device_id,
                        UInt8(64),
                        Optional[OpaquePointer[MutUntrackedOrigin]](
                            owner_ptr.unsafe_bitcast[
                                NoneType
                            ]().unsafe_origin_cast[MutUntrackedOrigin]()
                        ),
                        Optional[_DevRetainFn](_gpu_dev_retain),
                        Optional[_DevReleaseFn](_gpu_dev_release),
                        Optional[_DevCopyToHostFn](_gpu_dev_copy_to_host),
                    )
                    return 0

                if in_dtype_bits == 32:
                    var d_in = DeviceBuffer[DType.float32](
                        ctx,
                        Pointer[Float32, MutUntrackedOrigin](
                            unsafe_from_address=in_dev_ptr_addr
                        ),
                        in_length,
                        owning=False,
                    )
                    var d_out = ctx.enqueue_create_buffer[DType.float32](
                        in_length
                    )
                    var tables = _build_f32_op_tables(
                        ops_base, run_start, run_end
                    )
                    var compiled_fn = slot_guard._slot.value().get_f32_fused_fn(ctx)
                    var num_chunks = len(tables)
                    if num_chunks == 1:
                        ctx.enqueue_function(
                            compiled_fn,
                            d_in,
                            d_out,
                            tables[0],
                            Int64(in_length),
                            grid_dim=grid,
                            block_dim=_GPU_BLOCK_SIZE,
                        )
                        ctx.synchronize()
                    else:
                        var d_tmp = ctx.enqueue_create_buffer[DType.float32](
                            in_length
                        )
                        var write_to_out = (num_chunks % 2) == 1
                        ctx.enqueue_function(
                            compiled_fn,
                            d_in,
                            d_out if write_to_out else d_tmp,
                            tables[0],
                            Int64(in_length),
                            grid_dim=grid,
                            block_dim=_GPU_BLOCK_SIZE,
                        )
                        for chunk_idx in range(1, num_chunks):
                            var prev_in_out = write_to_out
                            write_to_out = not write_to_out
                            ctx.enqueue_function(
                                compiled_fn,
                                d_out if prev_in_out else d_tmp,
                                d_out if write_to_out else d_tmp,
                                tables[chunk_idx],
                                Int64(in_length),
                                grid_dim=grid,
                                block_dim=_GPU_BLOCK_SIZE,
                            )
                        ctx.synchronize()
                        keep(d_tmp)

                    keep(d_in)
                    var out_addr = Int(d_out.unsafe_ptr())
                    var owner_alloc = alloc(Layout[_GpuDeviceOwner].single())
                    var owner_ptr = owner_alloc^.unsafe_leak()
                    owner_ptr.unsafe_write(_GpuDeviceOwner(f32=d_out^))
                    out_desc[] = _GpuDeviceBufferDesc(
                        out_addr,
                        in_length,
                        in_device_type,
                        in_device_id,
                        UInt8(32),
                        Optional[OpaquePointer[MutUntrackedOrigin]](
                            owner_ptr.unsafe_bitcast[
                                NoneType
                            ]().unsafe_origin_cast[MutUntrackedOrigin]()
                        ),
                        Optional[_DevRetainFn](_gpu_dev_retain),
                        Optional[_DevReleaseFn](_gpu_dev_release),
                        Optional[_DevCopyToHostFn](_gpu_dev_copy_to_host),
                    )
                    return 0

                if in_dtype_bits == 64:
                    comptime if CompilationTarget.is_macos():
                        return -1
                    else:
                        var d_in = DeviceBuffer[DType.float64](
                            ctx,
                            Pointer[Float64, MutUntrackedOrigin](
                                unsafe_from_address=in_dev_ptr_addr
                            ),
                            in_length,
                            owning=False,
                        )
                        var d_out = ctx.enqueue_create_buffer[DType.float64](
                            in_length
                        )
                        var tables = _build_f64_op_tables(
                            ops_base, run_start, run_end
                        )
                        var compiled_fn = slot_guard._slot.value().get_f64_fused_fn(ctx)
                        var num_chunks = len(tables)
                        if num_chunks == 1:
                            ctx.enqueue_function(
                                compiled_fn,
                                d_in,
                                d_out,
                                tables[0],
                                Int64(in_length),
                                grid_dim=grid,
                                block_dim=_GPU_BLOCK_SIZE,
                            )
                            ctx.synchronize()
                        else:
                            var d_tmp = ctx.enqueue_create_buffer[
                                DType.float64
                            ](in_length)
                            var write_to_out = (num_chunks % 2) == 1
                            ctx.enqueue_function(
                                compiled_fn,
                                d_in,
                                d_out if write_to_out else d_tmp,
                                tables[0],
                                Int64(in_length),
                                grid_dim=grid,
                                block_dim=_GPU_BLOCK_SIZE,
                            )
                            for chunk_idx in range(1, num_chunks):
                                var prev_in_out = write_to_out
                                write_to_out = not write_to_out
                                ctx.enqueue_function(
                                    compiled_fn,
                                    d_out if prev_in_out else d_tmp,
                                    d_out if write_to_out else d_tmp,
                                    tables[chunk_idx],
                                    Int64(in_length),
                                    grid_dim=grid,
                                    block_dim=_GPU_BLOCK_SIZE,
                                )
                            ctx.synchronize()
                            keep(d_tmp)

                        keep(d_in)
                        var out_addr = Int(d_out.unsafe_ptr())
                        var owner_alloc = alloc(
                            Layout[_GpuDeviceOwner].single()
                        )
                        var owner_ptr = owner_alloc^.unsafe_leak()
                        owner_ptr.unsafe_write(_GpuDeviceOwner(f64=d_out^))
                        out_desc[] = _GpuDeviceBufferDesc(
                            out_addr,
                            in_length,
                            in_device_type,
                            in_device_id,
                            UInt8(64),
                            Optional[OpaquePointer[MutUntrackedOrigin]](
                                owner_ptr.unsafe_bitcast[
                                    NoneType
                                ]().unsafe_origin_cast[MutUntrackedOrigin]()
                            ),
                            Optional[_DevRetainFn](_gpu_dev_retain),
                            Optional[_DevReleaseFn](_gpu_dev_release),
                            Optional[_DevCopyToHostFn](_gpu_dev_copy_to_host),
                        )
                        return 0

                return -1
        except:
            return 1
    return -1


@export
def PyInit_mojo_mostra() abi("C") -> PythonObject:
    """Initialize the CPython extension module for `mojo_mostra` with MAX GPU acceleration.

    Returns:
        The initialized Python module object.
    """
    _register_gpu_backend(
        has_accelerator(),
        _run_gpu_arrow_float_chain,
        _run_gpu_arrow_int_linear,
        _run_gpu_arrow_float_linear_buf,
        Optional[_GpuDlpackChainFn](_run_gpu_dlpack_chain),
        Optional[_DevCopyToHostFn](_gpu_dev_copy_to_host),
    )
    return _init_mojo_mostra_module()
