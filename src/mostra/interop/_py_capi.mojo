"""CPython C-API symbol cache, PEP 703 free-threading guards, and shared native/GPU ABI types."""

from std.benchmark import keep
from std.ffi import _Global, c_char, c_int, c_ulong
from std.memory import OpaquePointer
from std.memory.alloc import Layout, ThinAllocation, alloc, dealloc
from std.python import Python, PythonObject
from std.python._cpython import (
    Py_TPFLAGS_LONG_SUBCLASS,
    Py_ssize_t,
    PyGILState_STATE,
    PyObjectPtr,
    PyThreadState,
    PyTypeObject,
    PyTypeObjectPtr,
)


# ===----------------------------------------------------------------------=== #
# Shared Native & Arrow ABI Constants
# ===----------------------------------------------------------------------=== #

comptime NATIVE_STAGE_CAPSULE_NAME = StaticString("mostra.native_stage.v1")
"""PyCapsule name identifying a Mostra C-ABI v1 native stage descriptor."""

comptime ARROW_SCHEMA_CAPSULE_NAME = StaticString("arrow_schema")
"""Standard Apache Arrow C Data Interface PyCapsule name for `ArrowSchema`."""

comptime ARROW_ARRAY_CAPSULE_NAME = StaticString("arrow_array")
"""Standard Apache Arrow C Data Interface PyCapsule name for `ArrowArray`."""

comptime NATIVE_KIND_INT64: Int32 = 0
"""Native stage ABI kind accepting and returning `Int64`."""
comptime NATIVE_KIND_FLOAT64: Int32 = 1
"""Native stage ABI kind accepting and returning `Float64`."""
comptime NATIVE_KIND_VALUE: Int32 = 2
"""Native stage ABI kind accepting and returning tagged `NativeValue`."""
comptime NATIVE_KIND_ARROW_FLOAT64: Int32 = 3
"""Native stage ABI kind accepting and returning contiguous Arrow `Float64` columns."""
comptime NATIVE_KIND_ARROW_INT64: Int32 = 4
"""Native stage ABI kind accepting and returning contiguous Arrow `Int64` columns."""

comptime NATIVE_VAL_INT64: Int32 = 0
"""Tagged `NativeValue` discriminant for `Int64`."""
comptime NATIVE_VAL_FLOAT64: Int32 = 1
"""Tagged `NativeValue` discriminant for `Float64`."""
comptime NATIVE_VAL_BOOL: Int32 = 2
"""Tagged `NativeValue` discriminant for `Bool`."""

comptime _OP_CAPSULE: Int32 = 0
comptime _OP_INT_LINEAR: Int32 = 1
comptime _OP_FLOAT_LINEAR: Int32 = 2
comptime _OP_FLOAT_POLY: Int32 = 3
comptime _OP_CPU_WORK: Int32 = 4
comptime _OP_ARROW_INT_LINEAR: Int32 = 5
comptime _OP_ARROW_FLOAT_LINEAR: Int32 = 6
comptime _OP_ARROW_FLOAT_POLY: Int32 = 7

comptime _GPU_BLOCK_SIZE: Int = 256
comptime _NATIVE_STATUS_OVERFLOW: Int32 = -4

comptime Py_MOD_GIL_NOT_USED = OpaquePointer[MutUntrackedOrigin](
    unsafe_from_address=1
)
"""PEP 703 sentinel pointer passed to `PyUnstable_Module_SetGIL` for GIL-free modules."""


# ===----------------------------------------------------------------------=== #
# Native C-ABI Function Pointer Types & Structs
# ===----------------------------------------------------------------------=== #

comptime NativeIntFn = def(
    Int64, Optional[OpaquePointer[MutUntrackedOrigin]]
) thin abi("C") -> Int64
"""C-ABI function signature for `Int64 -> Int64` GIL-free native stages."""

comptime NativeFloatFn = def(
    Float64, Optional[OpaquePointer[MutUntrackedOrigin]]
) thin abi("C") -> Float64
"""C-ABI function signature for `Float64 -> Float64` GIL-free native stages."""

comptime NativeValueFn = def(
    Pointer[NativeValue, ImmUntrackedOrigin],
    Pointer[NativeValue, MutUntrackedOrigin],
    Optional[OpaquePointer[MutUntrackedOrigin]],
) thin abi("C") -> Int32
"""C-ABI function signature for general `NativeValue -> NativeValue` native stages."""

comptime NativeArrowFloatFn = def(
    Pointer[Float64, ImmUntrackedOrigin],
    Pointer[Float64, MutUntrackedOrigin],
    Int64,
    Optional[OpaquePointer[MutUntrackedOrigin]],
) thin abi("C") -> Int32
"""C-ABI function signature for `(in_ptr, out_ptr, length, ctx) -> status` Arrow `Float64` stages."""

comptime NativeArrowIntFn = def(
    Pointer[Int64, ImmUntrackedOrigin],
    Pointer[Int64, MutUntrackedOrigin],
    Int64,
    Optional[OpaquePointer[MutUntrackedOrigin]],
) thin abi("C") -> Int32
"""C-ABI function signature for `(in_ptr, out_ptr, length, ctx) -> status` Arrow `Int64` stages."""

comptime NativeCtxDeleter = def(
    OpaquePointer[MutUntrackedOrigin]
) thin abi("C") -> None
"""C-ABI callback signature invoked on PyCapsule destruction to free heap `ctx`."""


@always_inline
def _is_arrow_kind(kind: Int32) -> Bool:
    return (
        kind == NATIVE_KIND_ARROW_FLOAT64 or kind == NATIVE_KIND_ARROW_INT64
    )


@fieldwise_init
struct NativeValue(Copyable, Defaultable, Movable, TrivialRegisterPassable):
    """C-ABI tagged scalar value passed between GIL-free native stages."""

    var kind: Int32
    """Value tag (`NATIVE_VAL_INT64`, `NATIVE_VAL_FLOAT64`, or `NATIVE_VAL_BOOL`)."""
    var _pad: Int32
    """Alignment padding for C ABI compatibility."""
    var int_val: Int64
    """Integer or boolean (0/1) payload."""
    var float_val: Float64
    """IEEE-754 float64 payload."""

    def __init__(out self):
        """Construct a zeroed `Int64` native value."""
        self.kind = NATIVE_VAL_INT64
        self._pad = 0
        self.int_val = 0
        self.float_val = 0.0

    @staticmethod
    def from_int(v: Int64) -> Self:
        """Construct an `Int64` native value.

        Args:
            v: Integer value.

        Returns:
            Tagged `NativeValue`.
        """
        return Self(NATIVE_VAL_INT64, 0, v, 0.0)

    @staticmethod
    def from_float(v: Float64) -> Self:
        """Construct a `Float64` native value.

        Args:
            v: Floating-point value.

        Returns:
            Tagged `NativeValue`.
        """
        return Self(NATIVE_VAL_FLOAT64, 0, 0, v)

    @staticmethod
    def from_bool(v: Bool) -> Self:
        """Construct a `Bool` native value.

        Args:
            v: Boolean value.

        Returns:
            Tagged `NativeValue`.
        """
        return Self(NATIVE_VAL_BOOL, 0, Int64(1) if v else Int64(0), 0.0)


@fieldwise_init
struct NativeStageDescriptor(Copyable, Defaultable, Movable):
    """C-ABI descriptor stored inside a `mostra.native_stage.v1` PyCapsule."""

    var kind: Int32
    """Stage signature kind (`NATIVE_KIND_INT64`, `NATIVE_KIND_FLOAT64`, or `NATIVE_KIND_VALUE`)."""
    var _pad: Int32
    """Alignment padding for C ABI compatibility."""
    var fn_ptr: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Raw C-ABI function pointer matching `kind`."""
    var ctx: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Optional opaque user context pointer passed to `fn_ptr`."""
    var ctx_deleter: Optional[NativeCtxDeleter]
    """Optional C-ABI destructor invoked on `ctx` when the owning PyCapsule is freed."""

    def __init__(out self):
        """Construct an empty descriptor."""
        self.kind = NATIVE_KIND_INT64
        self._pad = 0
        self.fn_ptr = None
        self.ctx = None
        self.ctx_deleter = None


struct _NativeEvalResult(
    Copyable, Defaultable, Movable, TrivialRegisterPassable
):
    """Result of executing a native stage or fused native chain without the GIL."""

    var value: NativeValue
    var status: Int32

    def __init__(out self):
        self.value = NativeValue()
        self.status = 0

    def __init__(out self, value: NativeValue, status: Int32):
        self.value = value
        self.status = status


struct _IntLinearCtx(Copyable, Movable):
    var scale: Int64
    var bias: Int64

    def __init__(out self, scale: Int64, bias: Int64):
        self.scale = scale
        self.bias = bias


def _capsule_int_linear_fn(
    x: Int64, ctx: Optional[OpaquePointer[MutUntrackedOrigin]]
) abi("C") -> Int64:
    if case .some(raw_ctx) = ctx:
        var p = raw_ctx.unsafe_bitcast[_IntLinearCtx]()
        var acc = Int128(p[].scale) * Int128(x) + Int128(p[].bias)
        return Int64(acc)
    return x


def _delete_int_linear_ctx(raw_ctx: OpaquePointer[MutUntrackedOrigin]) abi("C"):
    dealloc(
        ThinAllocation(
            unsafe_owned_ptr=raw_ctx.unsafe_bitcast[_IntLinearCtx]()
        ).unsafe_with_layout(Layout[_IntLinearCtx].single())
    )


@always_inline
def _checked_int_linear(
    scale: Int64, bias: Int64, x: Int64
) -> _NativeEvalResult:
    """Evaluate `scale * x + bias` in `Int128` and report `Int64` overflow."""
    var acc = Int128(scale) * Int128(x) + Int128(bias)
    if acc < Int128(Int64.min) or acc > Int128(Int64.max):
        return _NativeEvalResult(NativeValue(), _NATIVE_STATUS_OVERFLOW)
    return _NativeEvalResult(NativeValue.from_int(Int64(acc)), 0)


@always_inline
def _coerce_native_value(
    val: NativeValue, expected_kind: Int32
) -> Tuple[NativeValue, Int32]:
    """Coerce a `NativeValue` between consecutive fused native stages without GIL."""
    if expected_kind == NATIVE_KIND_VALUE:
        return (val.copy(), 0)
    if expected_kind == NATIVE_KIND_INT64:
        if val.kind == NATIVE_VAL_INT64:
            return (NativeValue.from_int(val.int_val), 0)
        return (NativeValue(), -2)
    if expected_kind == NATIVE_KIND_FLOAT64:
        if val.kind == NATIVE_VAL_FLOAT64:
            return (val.copy(), 0)
        if val.kind == NATIVE_VAL_INT64:
            return (NativeValue.from_float(Float64(val.int_val)), 0)
        return (NativeValue(), -2)
    return (NativeValue(), -3)


@fieldwise_init
struct _NativeOp(Copyable, Defaultable, Movable, TrivialRegisterPassable):
    """Compact register-passable native execution op (no String or PythonObject refs)."""

    var op_kind: Int32
    var desc_kind: Int32
    var fn_addr: Int
    var ctx_addr: Int
    var i_p0: Int64
    var i_p1: Int64
    var f_p0: Float64
    var f_p1: Float64
    var f_p2: Float64

    def __init__(out self):
        self.op_kind = _OP_CAPSULE
        self.desc_kind = NATIVE_KIND_INT64
        self.fn_addr = 0
        self.ctx_addr = 0
        self.i_p0 = 0
        self.i_p1 = 0
        self.f_p0 = 0.0
        self.f_p1 = 0.0
        self.f_p2 = 0.0

    @staticmethod
    def from_descriptor(desc: NativeStageDescriptor) -> Self:
        var fn_addr = 0
        if case .some(p) = desc.fn_ptr:
            fn_addr = Int(p)
        var ctx_addr = 0
        if case .some(c) = desc.ctx:
            ctx_addr = Int(c)
        return Self(
            _OP_CAPSULE,
            desc.kind,
            fn_addr,
            ctx_addr,
            0,
            0,
            0.0,
            0.0,
            0.0,
        )

    @always_inline
    def input_kind(self) -> Int32:
        if self.op_kind == _OP_CAPSULE:
            return self.desc_kind
        if self.op_kind == _OP_INT_LINEAR or self.op_kind == _OP_CPU_WORK:
            return NATIVE_KIND_INT64
        if (
            self.op_kind == _OP_FLOAT_LINEAR
            or self.op_kind == _OP_FLOAT_POLY
        ):
            return NATIVE_KIND_FLOAT64
        if self.op_kind == _OP_ARROW_INT_LINEAR:
            return NATIVE_KIND_ARROW_INT64
        return NATIVE_KIND_ARROW_FLOAT64

    @always_inline
    def uses_gpu(self) -> Bool:
        if self.op_kind == _OP_ARROW_INT_LINEAR:
            return self.f_p0 != 0.0
        if (
            self.op_kind == _OP_ARROW_FLOAT_LINEAR
            or self.op_kind == _OP_ARROW_FLOAT_POLY
        ):
            return self.i_p0 != 0
        return False

    @always_inline
    def is_builtin_gpu_float(self) -> Bool:
        return (
            self.op_kind == _OP_ARROW_FLOAT_LINEAR
            or self.op_kind == _OP_ARROW_FLOAT_POLY
        ) and self.i_p0 != 0

    @always_inline
    def is_short_pure_arith(self) -> Bool:
        return (
            self.op_kind == _OP_INT_LINEAR
            or self.op_kind == _OP_FLOAT_LINEAR
            or self.op_kind == _OP_FLOAT_POLY
        )

    @always_inline
    def eval_native(self, input: NativeValue) -> _NativeEvalResult:
        if self.op_kind == _OP_INT_LINEAR:
            return _checked_int_linear(self.i_p0, self.i_p1, input.int_val)

        if self.op_kind == _OP_FLOAT_LINEAR:
            return _NativeEvalResult(
                NativeValue.from_float(self.f_p0 * input.float_val + self.f_p1),
                0,
            )

        if self.op_kind == _OP_FLOAT_POLY:
            var x = input.float_val
            var y = (self.f_p2 * x + self.f_p1) * x + self.f_p0
            return _NativeEvalResult(NativeValue.from_float(y), 0)

        if self.op_kind == _OP_CPU_WORK:
            var state = UInt64(input.int_val) ^ UInt64(0x9E3779B97F4A7C15)
            var iters = Int(self.i_p0)
            for _ in range(iters):
                state = (
                    state * UInt64(6364136223846793005)
                    + UInt64(1442695040888963407)
                )
                state ^= state >> 29
            return _NativeEvalResult(
                NativeValue.from_int(Int64(state & UInt64(0x7FFFFFFFFFFFFFFF))),
                0,
            )

        if self.fn_addr == 0:
            return _NativeEvalResult(NativeValue(), -1)

        var raw_fn = OpaquePointer[MutUntrackedOrigin](
            unsafe_from_address=self.fn_addr
        )
        var ctx_opt: Optional[OpaquePointer[MutUntrackedOrigin]] = None
        if self.ctx_addr != 0:
            ctx_opt = OpaquePointer[MutUntrackedOrigin](
                unsafe_from_address=self.ctx_addr
            )

        if self.desc_kind == NATIVE_KIND_INT64:
            var builtin_cap_fn: NativeIntFn = _capsule_int_linear_fn
            var builtin_cap_opaque = Pointer(to=builtin_cap_fn).unsafe_bitcast[
                OpaquePointer[MutUntrackedOrigin]
            ]()[]
            if self.fn_addr == Int(builtin_cap_opaque):
                if case .some(raw_ctx) = ctx_opt:
                    var p = raw_ctx.unsafe_bitcast[_IntLinearCtx]()
                    return _checked_int_linear(
                        p[].scale, p[].bias, input.int_val
                    )
                return _NativeEvalResult(
                    NativeValue.from_int(input.int_val), 0
                )
            var int_fn = Pointer(to=raw_fn).unsafe_bitcast[NativeIntFn]()[]
            var out_i = int_fn(input.int_val, ctx_opt)
            return _NativeEvalResult(NativeValue.from_int(out_i), 0)

        if self.desc_kind == NATIVE_KIND_FLOAT64:
            var flt_fn = Pointer(to=raw_fn).unsafe_bitcast[NativeFloatFn]()[]
            var out_f = flt_fn(input.float_val, ctx_opt)
            return _NativeEvalResult(NativeValue.from_float(out_f), 0)

        var val_fn = Pointer(to=raw_fn).unsafe_bitcast[NativeValueFn]()[]
        var in_copy = input
        var out_val = NativeValue()
        var in_ptr = Pointer(to=in_copy).as_imm().unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        var out_ptr = Pointer(to=out_val).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var status = val_fn(in_ptr, out_ptr, ctx_opt)
        return _NativeEvalResult(out_val, status)


# ===----------------------------------------------------------------------=== #
# GPU & Device-Resident DLPack C-ABI Callback Typedefs
# ===----------------------------------------------------------------------=== #

comptime _DevRetainFn = def(
    Optional[OpaquePointer[MutUntrackedOrigin]]
) thin abi("C") -> None
"""C-ABI callback incrementing the reference count of a device buffer owner."""

comptime _DevReleaseFn = def(
    Optional[OpaquePointer[MutUntrackedOrigin]]
) thin abi("C") -> None
"""C-ABI callback decrementing the reference count of a device buffer owner."""

comptime _DevCopyToHostFn = def(
    Optional[OpaquePointer[MutUntrackedOrigin]],
    Int,
    Int,
    UInt8,
    Bool,
    OpaquePointer[MutUntrackedOrigin],
) thin abi("C") -> Int32
"""C-ABI callback copying device memory into pre-allocated host Float64 or Int64 storage."""


@fieldwise_init
struct _GpuDeviceBufferDesc(Copyable, Defaultable, Movable):
    """Raw device-resident output descriptor populated by `_GpuDlpackChainFn`."""

    var dev_ptr_addr: Int
    var length: Int
    var device_type: Int32
    var device_id: Int32
    var dtype_bits: UInt8
    var owner_ctx: Optional[OpaquePointer[MutUntrackedOrigin]]
    var retain_fn: Optional[_DevRetainFn]
    var release_fn: Optional[_DevReleaseFn]
    var copy_to_host_fn: Optional[_DevCopyToHostFn]

    def __init__(out self):
        self.dev_ptr_addr = 0
        self.length = 0
        self.device_type = 1
        self.device_id = 0
        self.dtype_bits = 64
        self.owner_ctx = None
        self.retain_fn = None
        self.release_fn = None
        self.copy_to_host_fn = None


comptime _GpuFloatChainFn = def(
    Pointer[_NativeOp, ImmUntrackedOrigin],
    Int,
    Int,
    Pointer[List[Float64], MutUntrackedOrigin],
) thin abi("C") -> Int32
"""Callback signature for optional MAX GPU fused float Arrow chain execution."""

comptime _GpuIntLinearFn = def(
    Int64,
    Int64,
    Pointer[List[Int64], MutUntrackedOrigin],
) thin abi("C") -> Int32
"""Callback signature for optional MAX GPU int64 Arrow linear execution."""

comptime _GpuFloatLinearBufFn = def(
    Pointer[Float64, ImmUntrackedOrigin],
    Pointer[Float64, MutUntrackedOrigin],
    Int,
    Float64,
    Float64,
) thin abi("C") -> Int32
"""Callback signature for optional MAX GPU pointer-to-pointer float64 linear execution."""

comptime _GpuDlpackChainFn = def(
    Pointer[_NativeOp, ImmUntrackedOrigin],
    Int,
    Int,
    Int,
    Int,
    Int32,
    Int32,
    UInt8,
    Bool,
    Pointer[_GpuDeviceBufferDesc, MutUntrackedOrigin],
) thin abi("C") -> Int32
"""Callback signature for device-resident GPU Arrow/DLPack chain execution (zero host staging)."""

comptime _GPU_BACKEND_CAPSULE_NAME = StaticString("mostra.gpu_backend.v1")
"""PyCapsule name for dynamically loaded MAX GPU backend plugins."""


@fieldwise_init
struct _GpuBackendDescriptor(Copyable, Defaultable, Movable):
    """C-ABI descriptor exported by a dynamically loaded MAX GPU backend plugin."""

    var has_accel: Bool
    var float_chain_fn: _GpuFloatChainFn
    var int_linear_fn: _GpuIntLinearFn
    var float_linear_buf_fn: _GpuFloatLinearBufFn
    var dlpack_chain_fn: Optional[_GpuDlpackChainFn]
    var copy_to_host_fn: Optional[_DevCopyToHostFn]

    def __init__(out self):
        """Initialize a disabled GPU backend descriptor."""
        self.has_accel = False
        self.float_chain_fn = _dummy_gpu_float_chain
        self.int_linear_fn = _dummy_gpu_int_linear
        self.float_linear_buf_fn = _dummy_gpu_float_linear_buf
        self.dlpack_chain_fn = None
        self.copy_to_host_fn = None


def _dummy_gpu_float_chain(
    ops_base: Pointer[_NativeOp, ImmUntrackedOrigin],
    run_start: Int,
    run_end: Int,
    data_ptr: Pointer[List[Float64], MutUntrackedOrigin],
) abi("C") -> Int32:
    return -1


def _dummy_gpu_int_linear(
    scale: Int64,
    bias: Int64,
    data_ptr: Pointer[List[Int64], MutUntrackedOrigin],
) abi("C") -> Int32:
    return -1


def _dummy_gpu_float_linear_buf(
    in_ptr: Pointer[Float64, ImmUntrackedOrigin],
    out_ptr: Pointer[Float64, MutUntrackedOrigin],
    n: Int,
    scale: Float64,
    bias: Float64,
) abi("C") -> Int32:
    return -1


def _dummy_gpu_dlpack_chain(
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
    return -1


# ===----------------------------------------------------------------------=== #
# CPython C-API Symbol Cache & PEP 703 Free-Threading Support
# ===----------------------------------------------------------------------=== #

comptime _PyCallOneArgFn = def(PyObjectPtr, PyObjectPtr) thin abi("C") -> PyObjectPtr
comptime _PySetRaisedExcFn = def(PyObjectPtr) thin abi("C") -> None
comptime _PyUnstableModuleSetGILFn = def(
    PyObjectPtr, OpaquePointer[MutUntrackedOrigin]
) thin abi("C") -> c_int
comptime _PyIsGILDisabledFn = def() thin abi("C") -> c_int
comptime _PyTypeGetFlagsFn = def(PyTypeObjectPtr) thin abi("C") -> c_ulong
comptime _PyTypeIsSubtypeFn = def(
    PyTypeObjectPtr, PyTypeObjectPtr
) thin abi("C") -> c_int
comptime _PyModuleCreate2RawFn = def(
    OpaquePointer[MutUntrackedOrigin], c_int
) thin abi("C") -> PyObjectPtr


def _dummy_call_one_arg(a: PyObjectPtr, b: PyObjectPtr) abi("C") -> PyObjectPtr:
    return PyObjectPtr()


def _dummy_set_raised_exc(exc: PyObjectPtr) abi("C"):
    pass


def _dummy_module_set_gil(
    mod: PyObjectPtr, gil: OpaquePointer[MutUntrackedOrigin]
) abi("C") -> c_int:
    return c_int(0)


def _dummy_type_get_flags(t: PyTypeObjectPtr) abi("C") -> c_ulong:
    return c_ulong(0)


def _dummy_type_is_subtype(
    a: PyTypeObjectPtr, b: PyTypeObjectPtr
) abi("C") -> c_int:
    return c_int(0)


def _dummy_module_create2(
    def_ptr: OpaquePointer[MutUntrackedOrigin], api_ver: c_int
) abi("C") -> PyObjectPtr:
    return PyObjectPtr()


struct _PyCapiCache(Movable):
    """Process-wide cache of optional CPython C-API symbols, PEP 703 state, and GPU hooks."""

    var has_call_one_arg: Bool
    var call_one_arg: _PyCallOneArgFn
    var has_set_raised_exc: Bool
    var set_raised_exc: _PySetRaisedExcFn
    var has_module_set_gil: Bool
    var module_set_gil: _PyUnstableModuleSetGILFn
    var free_threaded_abi: Bool
    var gil_disabled: Bool
    var type_get_flags: _PyTypeGetFlagsFn
    var type_is_subtype: _PyTypeIsSubtypeFn
    var module_create2: _PyModuleCreate2RawFn
    var py_bool_type: PyTypeObjectPtr
    var py_long_type: PyTypeObjectPtr
    var py_float_type: PyTypeObjectPtr
    var registered_types: Array[PyTypeObjectPtr, 4]
    var arrow_wrapper_fn: PyObjectPtr
    var gpu_backend_registered: Bool
    var has_gpu_backend: Bool
    var gpu_float_chain_fn: _GpuFloatChainFn
    var gpu_int_linear_fn: _GpuIntLinearFn
    var gpu_float_linear_buf_fn: _GpuFloatLinearBufFn
    var has_gpu_dlpack_fn: Bool
    var gpu_dlpack_chain_fn: _GpuDlpackChainFn
    var gpu_copy_to_host_fn: Optional[_DevCopyToHostFn]

    def __init__(out self):
        ref cpython = Python().cpython()
        if cpython.lib.check_symbol("PyObject_CallOneArg"):
            self.has_call_one_arg = True
            self.call_one_arg = cpython.lib.borrow().get_function[
                _PyCallOneArgFn
            ]("PyObject_CallOneArg")
        else:
            self.has_call_one_arg = False
            self.call_one_arg = _dummy_call_one_arg

        if cpython.lib.check_symbol("PyErr_SetRaisedException"):
            self.has_set_raised_exc = True
            self.set_raised_exc = cpython.lib.borrow().get_function[
                _PySetRaisedExcFn
            ]("PyErr_SetRaisedException")
        else:
            self.has_set_raised_exc = False
            self.set_raised_exc = _dummy_set_raised_exc

        if cpython.lib.check_symbol("PyUnstable_Module_SetGIL"):
            self.has_module_set_gil = True
            self.module_set_gil = cpython.lib.borrow().get_function[
                _PyUnstableModuleSetGILFn
            ]("PyUnstable_Module_SetGIL")
        else:
            self.has_module_set_gil = False
            self.module_set_gil = _dummy_module_set_gil

        # `_Py_MergeZeroLocalRefcount` is exported exclusively by CPython
        # compiled with `Py_GIL_DISABLED` (3.13t / 3.14t / 3.15t), where
        # `sizeof(PyObject) == 32` and `ob_type` lives at byte offset 24.
        self.free_threaded_abi = cpython.lib.check_symbol(
            "_Py_MergeZeroLocalRefcount"
        )

        self.type_get_flags = cpython.lib.borrow().get_function[
            _PyTypeGetFlagsFn
        ]("PyType_GetFlags")
        self.type_is_subtype = cpython.lib.borrow().get_function[
            _PyTypeIsSubtypeFn
        ]("PyType_IsSubtype")
        self.module_create2 = cpython.lib.borrow().get_function[
            _PyModuleCreate2RawFn
        ]("PyModule_Create2")
        self.py_bool_type = cpython.lib.borrow().get_symbol[PyTypeObject](
            "PyBool_Type"
        )
        self.py_long_type = cpython.lib.borrow().get_symbol[PyTypeObject](
            "PyLong_Type"
        )
        self.py_float_type = cpython.lib.borrow().get_symbol[PyTypeObject](
            "PyFloat_Type"
        )
        self.registered_types = Array[PyTypeObjectPtr, 4](
            fill=PyTypeObjectPtr()
        )

        self.gil_disabled = False
        if cpython.lib.check_symbol("_Py_IsGILDisabled"):
            var fn_disabled = cpython.lib.borrow().get_function[
                _PyIsGILDisabledFn
            ]("_Py_IsGILDisabled")
            self.gil_disabled = fn_disabled() != 0
        else:
            try:
                var sys_mod = Python.import_module("sys")
                if (
                    cpython.PyObject_HasAttrString(
                        sys_mod._obj_ptr, "_is_gil_enabled"
                    )
                    != 0
                ):
                    var enabled = sys_mod._is_gil_enabled()
                    self.gil_disabled = not Bool(enabled)
            except:
                cpython.PyErr_Clear()
                self.gil_disabled = False

        self.arrow_wrapper_fn = PyObjectPtr()
        self.gpu_backend_registered = False
        self.has_gpu_backend = False
        self.gpu_float_chain_fn = _dummy_gpu_float_chain
        self.gpu_int_linear_fn = _dummy_gpu_int_linear
        self.gpu_float_linear_buf_fn = _dummy_gpu_float_linear_buf
        self.has_gpu_dlpack_fn = False
        self.gpu_dlpack_chain_fn = _dummy_gpu_dlpack_chain
        self.gpu_copy_to_host_fn = None


def _init_capi_cache() -> _PyCapiCache:
    return _PyCapiCache()


comptime _CAPI_CACHE = _Global[
    StorageType=_PyCapiCache,
    "MOSTRA_PY_CAPI_CACHE",
    _init_capi_cache,
]


@always_inline
def _is_free_threaded_abi() -> Bool:
    """Return `True` if running inside a `Py_GIL_DISABLED` (32-byte `PyObject`) CPython ABI."""
    try:
        return _CAPI_CACHE.get_or_create_ptr()[].free_threaded_abi
    except:
        return False


@always_inline
def _is_gil_disabled() -> Bool:
    """Return `True` if CPython's GIL is disabled (PEP 703 free-threaded build)."""
    try:
        return _CAPI_CACHE.get_or_create_ptr()[].gil_disabled
    except:
        return False


@always_inline
def _py_type(obj: PyObjectPtr) -> PyTypeObjectPtr:
    """Return the borrowed `PyTypeObject*` of `obj` on both GIL and free-threaded ABIs.

    Args:
        obj: Non-null CPython object pointer.

    Returns:
        Borrowed `PyTypeObjectPtr` (`ob_type` at offset 24 on free-threaded ABI,
        offset 8 on standard GIL ABI).
    """
    if not Bool(obj):
        return PyTypeObjectPtr()
    if _is_free_threaded_abi():
        var base_addr = Int(obj._unsized_obj_ptr.value())
        var type_slot = Pointer[PyTypeObjectPtr, ImmUntrackedOrigin](
            unsafe_from_address=base_addr + 24
        )
        return type_slot[]
    return Python().cpython().Py_TYPE(obj)


@always_inline
def _py_bool_check(obj: PyObjectPtr) -> Bool:
    """Return `True` if `obj` is a CPython `bool` (ABI-safe on GIL and free-threaded builds)."""
    if not Bool(obj):
        return False
    try:
        var cache = _CAPI_CACHE.get_or_create_ptr()
        return _py_type(obj) == cache[].py_bool_type
    except:
        return False


@always_inline
def _py_long_check(obj: PyObjectPtr) -> Bool:
    """Return `True` if `obj` is a CPython `int` or subclass (ABI-safe on GIL and free-threaded builds)."""
    if not Bool(obj):
        return False
    try:
        var cache = _CAPI_CACHE.get_or_create_ptr()
        var tp = _py_type(obj)
        if tp == cache[].py_long_type:
            return True
        return (cache[].type_get_flags(tp) & Py_TPFLAGS_LONG_SUBCLASS) != 0
    except:
        return False


@always_inline
def _py_float_check(obj: PyObjectPtr) -> Bool:
    """Return `True` if `obj` is a CPython `float` or subclass (ABI-safe on GIL and free-threaded builds)."""
    if not Bool(obj):
        return False
    try:
        var cache = _CAPI_CACHE.get_or_create_ptr()
        var tp = _py_type(obj)
        if tp == cache[].py_float_type:
            return True
        return cache[].type_is_subtype(tp, cache[].py_float_type) != 0
    except:
        return False


def mark_module_gil_not_used(mod: PythonObject):
    """Notify CPython (PEP 703) that `mod` is safe without the GIL if supported.

    Calls `PyUnstable_Module_SetGIL(mod, Py_MOD_GIL_NOT_USED)` when the symbol
    is present in the active `libpython` shared library.

    Args:
        mod: Finalized CPython extension module object.
    """
    try:
        var cache = _CAPI_CACHE.get_or_create_ptr()
        if cache[].has_module_set_gil and Bool(mod._obj_ptr):
            var rc = cache[].module_set_gil(mod._obj_ptr, Py_MOD_GIL_NOT_USED)
            if rc < 0:
                Python().cpython().PyErr_Clear()
    except:
        pass


struct _ConditionalGILReleased(Movable):
    """Context manager releasing the GIL only when CPython's GIL is active.

    On PEP 703 free-threaded builds (`gil_disabled == True`), `__enter__` and
    `__exit__` are no-ops, eliminating `PyEval_SaveThread` /
    `PyEval_RestoreThread` overhead.
    """

    var python: Python
    var thread_state: Optional[Pointer[PyThreadState, MutUntrackedOrigin]]
    var _skip: Bool

    def __init__(out self, python: Python):
        self.python = python
        self.thread_state = None
        self._skip = _is_gil_disabled()

    def __enter__(mut self):
        if not self._skip:
            self.thread_state = self.python.cpython().PyEval_SaveThread()

    def __exit__(mut self):
        if not self._skip:
            self.python.cpython().PyEval_RestoreThread(self.thread_state)
            self.thread_state = None


struct _ConditionalGILAcquired(Movable):
    """Context manager guaranteeing an attached CPython `PyThreadState` and GIL.

    ALWAYS invokes `PyGILState_Ensure()` / `PyGILState_Release()`, even when
    `gil_disabled == True`, because `WorkStealingPool` worker threads spawned via
    `pthread_create` have no `PyThreadState` and would crash on CPython C-API
    calls without attaching first.
    """

    var python: Python
    var gil_state: PyGILState_STATE

    def __init__(out self, python: Python):
        self.python = python
        self.gil_state = PyGILState_STATE(PyGILState_STATE.PyGILState_UNLOCKED)

    def __enter__(mut self):
        self.gil_state = self.python.cpython().PyGILState_Ensure()

    def __exit__(mut self):
        self.python.cpython().PyGILState_Release(self.gil_state)


# ===----------------------------------------------------------------------=== #
# Exception & PyCapsule CPython C-API Helpers
# ===----------------------------------------------------------------------=== #


def _restore_raised_exception(exc_ptr: PyObjectPtr):
    """Set CPython's active exception pointer directly (stealing `exc_ptr`)."""
    try:
        var cache = _CAPI_CACHE.get_or_create_ptr()
        if cache[].has_set_raised_exc:
            cache[].set_raised_exc(exc_ptr)
            return
    except:
        pass
    ref cpython = Python().cpython()
    if Bool(exc_ptr):
        var exc_type = cpython.PyObject_Type(exc_ptr)
        var restore_fn = cpython.lib.borrow().get_function[
            def(PyObjectPtr, PyObjectPtr, PyObjectPtr) thin abi("C") -> None
        ]("PyErr_Restore")
        restore_fn(exc_type, exc_ptr, PyObjectPtr())
    else:
        cpython.PyErr_Clear()


def _pycapsule_is_valid(capsule: PyObjectPtr, var name: String) -> Bool:
    """Return True if `capsule` is a valid PyCapsule with the given `name`."""
    if not Bool(capsule):
        return False
    ref cpython = Python().cpython()
    var fn_ptr = cpython.lib.borrow().get_function[
        def(
            PyObjectPtr, Pointer[c_char, ImmUntrackedOrigin]
        ) thin abi("C") -> c_int
    ]("PyCapsule_IsValid")
    var valid = (
        fn_ptr(
            capsule,
            name.as_c_string_span()
            .ptr()
            .unsafe_origin_cast[ImmUntrackedOrigin](),
        )
        != 0
    )
    keep(name)
    return valid


def _get_exc_global(exc_name: String) -> PyObjectPtr:
    """Look up a CPython `PyExc_*` global pointer without importing `builtins`."""
    ref cpython = Python().cpython()
    if exc_name == "TypeError":
        return cpython.get_error_global("PyExc_TypeError")
    if exc_name == "ValueError":
        return cpython.get_error_global("PyExc_ValueError")
    if exc_name == "OverflowError":
        return cpython.get_error_global("PyExc_OverflowError")
    if exc_name == "IndexError":
        return cpython.get_error_global("PyExc_IndexError")
    if exc_name == "RuntimeError":
        return cpython.get_error_global("PyExc_RuntimeError")
    return cpython.get_error_global("PyExc_Exception")


def _make_py_error(exc_name: String, message: String) -> PythonObject:
    """Create a Python exception instance directly via CPython C-API while holding the GIL."""
    ref cpython = Python().cpython()
    var exc_type = _get_exc_global(exc_name)
    var msg_ptr = cpython.PyUnicode_DecodeUTF8(message)
    if Bool(msg_ptr):
        var msg_obj = PythonObject(from_owned=msg_ptr)
        try:
            var cache = _CAPI_CACHE.get_or_create_ptr()
            if cache[].has_call_one_arg:
                var exc_ptr = cache[].call_one_arg(exc_type, msg_obj._obj_ptr)
                if Bool(exc_ptr):
                    return PythonObject(from_owned=exc_ptr)
                var raised_ptr = cpython.PyErr_GetRaisedException()
                if Bool(raised_ptr):
                    return PythonObject(from_owned=raised_ptr)
        except:
            pass

    # Fallback: construct exception via PyErr_SetString + PyErr_GetRaisedException
    var msg_copy = message
    cpython.PyErr_SetString(exc_type, msg_copy.as_c_string_span().ptr())
    var fallback_ptr = cpython.PyErr_GetRaisedException()
    if Bool(fallback_ptr):
        return PythonObject(from_owned=fallback_ptr)
    return PythonObject(from_owned=PyObjectPtr())


def _restore_python_exception(var exc: PythonObject) -> PythonObject:
    """Set CPython's error indicator to `exc` and return a NULL PythonObject.

    Must be called while holding the GIL right before returning to CPython.
    Uses `PyErr_SetRaisedException` directly so restoration remains resilient
    even under `RecursionError` or `MemoryError`.
    """
    ref cpython = Python().cpython()
    if Bool(exc._obj_ptr):
        _restore_raised_exception(exc^.steal_data())
        return PythonObject(from_owned=PyObjectPtr())
    var err_type = cpython.get_error_global("PyExc_RuntimeError")
    var fallback_msg = String("Failed to propagate Python exception")
    cpython.PyErr_SetString(err_type, fallback_msg.as_c_string_span().ptr())
    return PythonObject(from_owned=PyObjectPtr())
