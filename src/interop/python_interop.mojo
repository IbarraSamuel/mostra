"""Python interoperability module for task group execution and GIL-free native stages."""

from std.atomic import Atomic, Ordering
from std.benchmark import keep
from std.ffi import c_int, c_long
from std.memory import OpaquePointer
from std.memory.alloc import Layout, ThinAllocation, alloc, dealloc
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import (
    Py_ssize_t,
    PyMethodDef,
    PyObjectPtr,
    PyType_Slot,
)

from .._internal.runtime import initialize_runtime
from .._internal.work_stealing import WorkStealingPool
from ._py_abi import (
    _METH_KEYWORDS,
    _METH_NOARGS,
    _METH_O,
    _METH_STATIC,
    _METH_VARARGS,
    _TYPE_ID_ARROW_BUFFER,
    _TYPE_ID_NATIVE_STAGE,
    _TYPE_ID_TASK_GROUP,
    _create_dual_abi_module,
    _dual_alloc_mojo_obj,
    _dual_downcast_ptr,
    _dual_init_mojo_obj,
    _dual_try_downcast,
    _make_cfunc_def,
    _make_kw_cfunc_def,
    _register_dual_abi_type,
    _tp_init_disallow,
    _wrap_fn_0,
    _wrap_fn_1,
    _wrap_fn_2,
    _wrap_fn_3,
    _wrap_fn_4,
    _wrap_fn_5,
    _wrap_kw_method,
    _wrap_method_2,
    _wrap_method_3,
    _wrap_noargs_method,
    _wrap_noargs_pyobj_method,
    _wrap_o_method,
)
from ._py_arrow_simd import (
    eval_arrow_f32_to_float_chain_simd,
    eval_arrow_float_chain_simd,
    eval_arrow_int_chain_simd,
    eval_arrow_int_to_float_chain_simd,
    eval_arrow_ops_simd_supported,
)
from ._py_buffer_dlpack import (
    BUF_DTYPE_FLOAT32,
    BUF_DTYPE_FLOAT64,
    BUF_DTYPE_INT32,
    BUF_DTYPE_INT64,
    DLManagedTensor,
    Py_bf_getbuffer,
    Py_bf_releasebuffer,
    Py_buffer,
    PyGetBufferProc,
    PyReleaseBufferProc,
    _DLPackConsumer,
    _PyBufferView,
    copy_f64_from_ptr,
    copy_i64_from_ptr,
    export_dlpack_capsule,
    fill_readonly_1d_buffer,
    has_buffer_protocol,
    kDLCPU,
    kDLCUDA,
    kDLFloat,
    kDLInt,
    kDLMetal,
    kDLROCM,
    release_readonly_1d_buffer,
    widen_f32_to_f64,
)
from ._py_capi import (
    ARROW_ARRAY_CAPSULE_NAME as _CAPI_ARROW_ARRAY_CAPSULE_NAME,
    ARROW_SCHEMA_CAPSULE_NAME as _CAPI_ARROW_SCHEMA_CAPSULE_NAME,
    NATIVE_KIND_ARROW_FLOAT64 as _CAPI_NATIVE_KIND_ARROW_FLOAT64,
    NATIVE_KIND_ARROW_INT64 as _CAPI_NATIVE_KIND_ARROW_INT64,
    NATIVE_KIND_FLOAT64 as _CAPI_NATIVE_KIND_FLOAT64,
    NATIVE_KIND_INT64 as _CAPI_NATIVE_KIND_INT64,
    NATIVE_KIND_VALUE as _CAPI_NATIVE_KIND_VALUE,
    NATIVE_STAGE_CAPSULE_NAME as _CAPI_NATIVE_STAGE_CAPSULE_NAME,
    NATIVE_VAL_BOOL as _CAPI_NATIVE_VAL_BOOL,
    NATIVE_VAL_FLOAT64 as _CAPI_NATIVE_VAL_FLOAT64,
    NATIVE_VAL_INT64 as _CAPI_NATIVE_VAL_INT64,
    NativeArrowFloatFn as _CAPI_NativeArrowFloatFn,
    NativeArrowIntFn as _CAPI_NativeArrowIntFn,
    NativeCtxDeleter as _CAPI_NativeCtxDeleter,
    NativeFloatFn as _CAPI_NativeFloatFn,
    NativeIntFn as _CAPI_NativeIntFn,
    NativeStageDescriptor as _CAPI_NativeStageDescriptor,
    NativeValue as _CAPI_NativeValue,
    NativeValueFn as _CAPI_NativeValueFn,
    _CAPI_CACHE,
    _ConditionalGILAcquired,
    _ConditionalGILReleased,
    _DevCopyToHostFn as _CAPI_DevCopyToHostFn,
    _DevReleaseFn as _CAPI_DevReleaseFn,
    _DevRetainFn as _CAPI_DevRetainFn,
    _GPU_BACKEND_CAPSULE_NAME,
    _GPU_BLOCK_SIZE as _CAPI_GPU_BLOCK_SIZE,
    _GpuBackendDescriptor,
    _GpuDeviceBufferDesc as _CAPI_GpuDeviceBufferDesc,
    _GpuDlpackChainFn as _CAPI_GpuDlpackChainFn,
    _GpuFloatChainFn as _CAPI_GpuFloatChainFn,
    _GpuFloatLinearBufFn as _CAPI_GpuFloatLinearBufFn,
    _GpuIntLinearFn as _CAPI_GpuIntLinearFn,
    _IntLinearCtx,
    _NATIVE_STATUS_OVERFLOW as _CAPI_NATIVE_STATUS_OVERFLOW,
    _NativeEvalResult,
    _NativeOp as _CAPI_NativeOp,
    _OP_ARROW_FLOAT_LINEAR as _CAPI_OP_ARROW_FLOAT_LINEAR,
    _OP_ARROW_FLOAT_POLY as _CAPI_OP_ARROW_FLOAT_POLY,
    _OP_ARROW_INT_LINEAR as _CAPI_OP_ARROW_INT_LINEAR,
    _OP_CAPSULE as _CAPI_OP_CAPSULE,
    _OP_CPU_WORK as _CAPI_OP_CPU_WORK,
    _OP_FLOAT_LINEAR as _CAPI_OP_FLOAT_LINEAR,
    _OP_FLOAT_POLY as _CAPI_OP_FLOAT_POLY,
    _OP_INT_LINEAR as _CAPI_OP_INT_LINEAR,
    _capsule_int_linear_fn,
    _checked_int_linear,
    _coerce_native_value,
    _delete_int_linear_ctx,
    _dummy_gpu_dlpack_chain,
    _dummy_gpu_float_chain,
    _dummy_gpu_float_linear_buf,
    _dummy_gpu_int_linear,
    _is_arrow_kind,
    _is_gil_disabled,
    _make_py_error,
    _py_bool_check,
    _py_float_check,
    _py_long_check,
    _pycapsule_is_valid,
    _restore_python_exception,
    _restore_raised_exception,
    mark_module_gil_not_used,
)


comptime NATIVE_STAGE_CAPSULE_NAME = _CAPI_NATIVE_STAGE_CAPSULE_NAME
"""PyCapsule name identifying a Mostra C-ABI v1 native stage descriptor."""

comptime ARROW_SCHEMA_CAPSULE_NAME = _CAPI_ARROW_SCHEMA_CAPSULE_NAME
"""Standard Apache Arrow C Data Interface PyCapsule name for `ArrowSchema`."""

comptime ARROW_ARRAY_CAPSULE_NAME = _CAPI_ARROW_ARRAY_CAPSULE_NAME
"""Standard Apache Arrow C Data Interface PyCapsule name for `ArrowArray`."""

comptime NATIVE_KIND_INT64 = _CAPI_NATIVE_KIND_INT64
"""Native stage ABI kind accepting and returning `Int64`."""
comptime NATIVE_KIND_FLOAT64 = _CAPI_NATIVE_KIND_FLOAT64
"""Native stage ABI kind accepting and returning `Float64`."""
comptime NATIVE_KIND_VALUE = _CAPI_NATIVE_KIND_VALUE
"""Native stage ABI kind accepting and returning tagged `NativeValue`."""
comptime NATIVE_KIND_ARROW_FLOAT64 = _CAPI_NATIVE_KIND_ARROW_FLOAT64
"""Native stage ABI kind accepting and returning contiguous Arrow `Float64` columns."""
comptime NATIVE_KIND_ARROW_INT64 = _CAPI_NATIVE_KIND_ARROW_INT64
"""Native stage ABI kind accepting and returning contiguous Arrow `Int64` columns."""

comptime NATIVE_VAL_INT64 = _CAPI_NATIVE_VAL_INT64
"""Tagged `NativeValue` discriminant for `Int64`."""
comptime NATIVE_VAL_FLOAT64 = _CAPI_NATIVE_VAL_FLOAT64
"""Tagged `NativeValue` discriminant for `Float64`."""
comptime NATIVE_VAL_BOOL = _CAPI_NATIVE_VAL_BOOL
"""Tagged `NativeValue` discriminant for `Bool`."""

comptime _OP_CAPSULE = _CAPI_OP_CAPSULE
comptime _OP_INT_LINEAR = _CAPI_OP_INT_LINEAR
comptime _OP_FLOAT_LINEAR = _CAPI_OP_FLOAT_LINEAR
comptime _OP_FLOAT_POLY = _CAPI_OP_FLOAT_POLY
comptime _OP_CPU_WORK = _CAPI_OP_CPU_WORK
comptime _OP_ARROW_INT_LINEAR = _CAPI_OP_ARROW_INT_LINEAR
comptime _OP_ARROW_FLOAT_LINEAR = _CAPI_OP_ARROW_FLOAT_LINEAR
comptime _OP_ARROW_FLOAT_POLY = _CAPI_OP_ARROW_FLOAT_POLY

comptime _GPU_BLOCK_SIZE = _CAPI_GPU_BLOCK_SIZE

comptime _NATIVE_STATUS_OVERFLOW = _CAPI_NATIVE_STATUS_OVERFLOW
comptime _PY_TP_CALL: c_int = 50

comptime _PLAN_ALL_NATIVE: Int32 = 0
comptime _PLAN_ALL_PYTHON: Int32 = 1
comptime _PLAN_HYBRID: Int32 = 2

comptime _ENTRY_NATIVE_CHAIN: Int32 = 0
comptime _ENTRY_PY_CALLABLE: Int32 = 1
comptime _ENTRY_NESTED_GROUP: Int32 = 2

comptime _STACK_PAR_LIMIT: Int = 16

comptime _DevRetainFn = _CAPI_DevRetainFn
comptime _DevReleaseFn = _CAPI_DevReleaseFn
comptime _DevCopyToHostFn = _CAPI_DevCopyToHostFn
comptime _GpuDeviceBufferDesc = _CAPI_GpuDeviceBufferDesc
comptime _GpuFloatChainFn = _CAPI_GpuFloatChainFn
comptime _GpuIntLinearFn = _CAPI_GpuIntLinearFn
comptime _GpuFloatLinearBufFn = _CAPI_GpuFloatLinearBufFn
comptime _GpuDlpackChainFn = _CAPI_GpuDlpackChainFn

comptime NativeIntFn = _CAPI_NativeIntFn
"""C-ABI function signature for `Int64 -> Int64` GIL-free native stages."""
comptime NativeFloatFn = _CAPI_NativeFloatFn
"""C-ABI function signature for `Float64 -> Float64` GIL-free native stages."""
comptime NativeValueFn = _CAPI_NativeValueFn
"""C-ABI function signature for general `NativeValue -> NativeValue` native stages."""
comptime NativeArrowFloatFn = _CAPI_NativeArrowFloatFn
"""C-ABI function signature for `(in_ptr, out_ptr, length, ctx) -> status` Arrow `Float64` stages."""
comptime NativeArrowIntFn = _CAPI_NativeArrowIntFn
"""C-ABI function signature for `(in_ptr, out_ptr, length, ctx) -> status` Arrow `Int64` stages."""
comptime NativeCtxDeleter = _CAPI_NativeCtxDeleter
"""C-ABI callback signature invoked on PyCapsule destruction to free heap `ctx`."""
comptime NativeValue = _CAPI_NativeValue
"""C-ABI tagged scalar value passed between GIL-free native stages."""
comptime NativeStageDescriptor = _CAPI_NativeStageDescriptor
"""C-ABI descriptor stored inside a `mostra.native_stage.v1` PyCapsule."""
comptime _NativeOp = _CAPI_NativeOp

comptime ArrowSchemaReleaseFn = def(
    Pointer[ArrowCSchema, MutUntrackedOrigin]
) thin abi("C") -> None
"""C-ABI release callback signature for an Apache Arrow `ArrowSchema` struct."""

comptime ArrowArrayReleaseFn = def(
    Pointer[ArrowCArray, MutUntrackedOrigin]
) thin abi("C") -> None
"""C-ABI release callback signature for an Apache Arrow `ArrowArray` struct."""


@fieldwise_init
struct ArrowCSchema(Copyable, Defaultable, Movable):
    """C-ABI layout matching the Apache Arrow C Data Interface `struct ArrowSchema`."""

    var format: Optional[Pointer[UInt8, ImmUntrackedOrigin]]
    """Null-terminated format string (`"g"` for float64, `"l"` for int64, `"f"` for float32, `"i"` for int32)."""
    var name: Optional[Pointer[UInt8, ImmUntrackedOrigin]]
    """Optional null-terminated field name string."""
    var metadata: Optional[Pointer[UInt8, ImmUntrackedOrigin]]
    """Optional binary metadata pointer."""
    var flags: Int64
    """Bitflags (e.g. `ARROW_FLAG_NULLABLE = 2`)."""
    var n_children: Int64
    """Number of child schemas (`0` for primitive flat arrays)."""
    var children: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Optional pointer to child `ArrowCSchema*` array."""
    var dictionary: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Optional pointer to dictionary `ArrowCSchema`."""
    var release: Optional[ArrowSchemaReleaseFn]
    """Release callback; set to `None` (`NULL`) once released."""
    var private_data: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Producer-private opaque handle."""

    def __init__(out self):
        """Construct a zeroed `ArrowCSchema`."""
        self.format = None
        self.name = None
        self.metadata = None
        self.flags = 0
        self.n_children = 0
        self.children = None
        self.dictionary = None
        self.release = None
        self.private_data = None


@fieldwise_init
struct ArrowCArray(Copyable, Defaultable, Movable):
    """C-ABI layout matching the Apache Arrow C Data Interface `struct ArrowArray`."""

    var length: Int64
    """Logical number of elements in the array."""
    var null_count: Int64
    """Number of null elements (`0` for non-null primitive buffers)."""
    var offset: Int64
    """Logical starting element offset inside the data buffer."""
    var n_buffers: Int64
    """Number of buffers (`2` for primitive arrays: `[validity_bitmap, data_buffer]`)."""
    var n_children: Int64
    """Number of child arrays (`0` for primitive arrays)."""
    var buffers: Optional[
        Pointer[Optional[OpaquePointer[ImmUntrackedOrigin]], MutUntrackedOrigin]
    ]
    """Pointer to array of buffer pointers (`buffers[0]` validity, `buffers[1]` values)."""
    var children: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Optional pointer to child `ArrowCArray*` array."""
    var dictionary: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Optional pointer to dictionary `ArrowCArray`."""
    var release: Optional[ArrowArrayReleaseFn]
    """Release callback; set to `None` (`NULL`) once released."""
    var private_data: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Producer-private opaque handle keeping backing memory alive."""

    def __init__(out self):
        """Construct a zeroed `ArrowCArray`."""
        self.length = 0
        self.null_count = 0
        self.offset = 0
        self.n_buffers = 0
        self.n_children = 0
        self.buffers = None
        self.children = None
        self.dictionary = None
        self.release = None
        self.private_data = None


@fieldwise_init
struct _ArrowExportPrivateData(Copyable, Defaultable, Movable):
    """Private payload keeping an exported `ArrowBuffer` and its `buffers` array alive."""

    var owner_py_obj: PyObjectPtr
    var buffers_ptr: Optional[
        Pointer[Optional[OpaquePointer[ImmUntrackedOrigin]], MutUntrackedOrigin]
    ]

    def __init__(out self):
        self.owner_py_obj = PyObjectPtr()
        self.buffers_ptr = None


struct _CallResult(Movable):
    """Internal result holding either a Python value or a captured exception."""

    var value: PythonObject
    var error: Optional[PythonObject]

    def __init__(out self, var value: PythonObject):
        self.value = value^
        self.error = None

    def __init__(out self, *, var error: PythonObject):
        self.value = PythonObject()
        self.error = error^


def _native_op_from_stage(stage: NativeStage) -> _NativeOp:
    """Convert a `NativeStage` into a compact register-passable `_NativeOp`."""
    var fn_addr = 0
    if case .some(p) = stage.descriptor.fn_ptr:
        fn_addr = Int(p)
    var ctx_addr = 0
    if case .some(c) = stage.descriptor.ctx:
        ctx_addr = Int(c)
    return _NativeOp(
        stage.op_kind,
        stage.descriptor.kind,
        fn_addr,
        ctx_addr,
        stage.i_p0,
        stage.i_p1,
        stage.f_p0,
        stage.f_p1,
        stage.f_p2,
    )


@fieldwise_init
struct _PlanEntry(Copyable, Defaultable, Movable, TrivialRegisterPassable):
    """Precomputed step or branch descriptor stored inside an immutable `TaskGroup`."""

    var kind: Int32
    var obj_idx: Int32
    var op_start: Int32
    var op_len: Int32
    var input_kind: Int32
    var all_short_arith: Bool

    def __init__(out self):
        self.kind = _ENTRY_PY_CALLABLE
        self.obj_idx = 0
        self.op_start = 0
        self.op_len = 0
        self.input_kind = NATIVE_KIND_INT64
        self.all_short_arith = False


def _eval_native_ops[
    ops_orig: ImmOrigin
](
    ops_base: Pointer[_NativeOp, ops_orig],
    op_start: Int,
    op_len: Int,
    input: NativeValue,
) -> _NativeEvalResult:
    """Evaluate a contiguous slice of scalar `_NativeOp`s completely GIL-free."""
    var cur = input
    for offset in range(op_len):
        var op = ops_base[unsafe_offset=op_start + offset]
        if _is_arrow_kind(op.input_kind()):
            return _NativeEvalResult(NativeValue(), -2)
        if offset > 0:
            var coerced = _coerce_native_value(cur, op.input_kind())
            if coerced[1] != 0:
                return _NativeEvalResult(NativeValue(), coerced[1])
            cur = coerced[0]
        var res = op.eval_native(cur)
        if res.status != 0:
            return res
        cur = res.value
    return _NativeEvalResult(cur, 0)


def _validate_native_chain_kinds[
    ops_orig: ImmOrigin
](
    ops_base: Pointer[_NativeOp, ops_orig],
    op_start: Int,
    op_len: Int,
) -> Int32:
    """Validate that a fused native chain does not mix scalar/Arrow or narrow float -> int."""
    if op_len <= 1:
        return 0
    var cur_kind = ops_base[unsafe_offset=op_start].input_kind()
    var first_is_arrow = _is_arrow_kind(cur_kind)
    for offset in range(1, op_len):
        var next_kind = ops_base[unsafe_offset=op_start + offset].input_kind()
        if _is_arrow_kind(next_kind) != first_is_arrow:
            return -2
        if first_is_arrow:
            if (
                cur_kind == NATIVE_KIND_ARROW_FLOAT64
                and next_kind == NATIVE_KIND_ARROW_INT64
            ):
                return -2
            cur_kind = next_kind
        else:
            if (
                cur_kind == NATIVE_KIND_FLOAT64
                and next_kind == NATIVE_KIND_INT64
            ):
                return -2
            if next_kind != NATIVE_KIND_VALUE:
                cur_kind = next_kind
    return 0


# ===----------------------------------------------------------------------=== #
# Columnar Arrow Buffer & Apache Arrow C Data Interface
# ===----------------------------------------------------------------------=== #

comptime _ARROW_FMT_FLOAT64 = StaticString("g\0")
comptime _ARROW_FMT_INT64 = StaticString("l\0")
comptime _ARROW_NAME_EMPTY = StaticString("\0")


def _release_exported_arrow_schema(
    schema_ptr: Pointer[ArrowCSchema, MutUntrackedOrigin]
) abi("C"):
    schema_ptr[].release = None
    schema_ptr[].private_data = None


def _release_exported_arrow_array(
    arr_ptr: Pointer[ArrowCArray, MutUntrackedOrigin]
) abi("C"):
    if not arr_ptr[].release:
        return
    if case .some(raw_priv) = arr_ptr[].private_data:
        var priv_ptr = raw_priv.unsafe_bitcast[_ArrowExportPrivateData]()
        if case .some(bufs) = priv_ptr[].buffers_ptr:
            dealloc(
                ThinAllocation(unsafe_owned_ptr=bufs).unsafe_with_layout(
                    Layout[
                        Optional[OpaquePointer[ImmUntrackedOrigin]]
                    ](length=2)
                )
            )
        var owner_obj = priv_ptr[].owner_py_obj
        dealloc(
            ThinAllocation(unsafe_owned_ptr=priv_ptr).unsafe_with_layout(
                Layout[_ArrowExportPrivateData].single()
            )
        )
        if Bool(owner_obj):
            with _ConditionalGILAcquired(Python()):
                ref cpython = Python().cpython()
                var saved_exc = cpython.PyErr_GetRaisedException()
                cpython.Py_DecRef(owner_obj)
                _restore_raised_exception(saved_exc)
    arr_ptr[].buffers = None
    arr_ptr[].private_data = None
    arr_ptr[].release = None


def _destroy_arrow_schema_capsule(capsule: PyObjectPtr) abi("C"):
    ref cpython = Python().cpython()
    var saved_exc = cpython.PyErr_GetRaisedException()
    try:
        var raw_ptr = cpython.PyCapsule_GetPointer(
            capsule, String(ARROW_SCHEMA_CAPSULE_NAME)
        )
        var schema_ptr = raw_ptr.unsafe_bitcast[ArrowCSchema]()
        if case .some(rel_fn) = schema_ptr[].release:
            rel_fn(schema_ptr)
        dealloc(
            ThinAllocation(unsafe_owned_ptr=schema_ptr).unsafe_with_layout(
                Layout[ArrowCSchema].single()
            )
        )
    except:
        pass
    _restore_raised_exception(saved_exc)


def _destroy_arrow_array_capsule(capsule: PyObjectPtr) abi("C"):
    ref cpython = Python().cpython()
    var saved_exc = cpython.PyErr_GetRaisedException()
    try:
        var raw_ptr = cpython.PyCapsule_GetPointer(
            capsule, String(ARROW_ARRAY_CAPSULE_NAME)
        )
        var arr_ptr = raw_ptr.unsafe_bitcast[ArrowCArray]()
        if case .some(rel_fn) = arr_ptr[].release:
            rel_fn(arr_ptr)
        dealloc(
            ThinAllocation(unsafe_owned_ptr=arr_ptr).unsafe_with_layout(
                Layout[ArrowCArray].single()
            )
        )
    except:
        pass
    _restore_raised_exception(saved_exc)


def _arrow_buffer_getbuffer(
    exporter: PyObjectPtr,
    view: Pointer[Py_buffer, MutUntrackedOrigin],
    flags: c_int,
) abi("C") -> c_int:
    """CPython `bf_getbuffer` slot exposing `ArrowBuffer` as a read-only 1D buffer."""
    ref cpython = Python().cpython()
    try:
        var py_self = PythonObject(from_borrowed=exporter)
        var self_ptr = _dual_downcast_ptr[ArrowBuffer, _TYPE_ID_ARROW_BUFFER](
            py_self
        )
        if self_ptr[].ensure_host() != 0:
            var err_type = cpython.get_error_global("PyExc_BufferError")
            var msg = String("Failed to materialize device ArrowBuffer to host")
            cpython.PyErr_SetString(err_type, msg.as_c_string_span().ptr())
            return -1
        var n = self_ptr[].num_elements()
        var is_int = self_ptr[].kind == NATIVE_KIND_ARROW_INT64
        var data_ptr: Optional[OpaquePointer[ImmUntrackedOrigin]] = None
        if n > 0:
            if is_int:
                data_ptr = (
                    self_ptr[].int_data.unsafe_ptr()
                    .unsafe_bitcast[NoneType]()
                    .as_imm()
                    .unsafe_origin_cast[ImmUntrackedOrigin]()
                )
            else:
                data_ptr = (
                    self_ptr[].float_data.unsafe_ptr()
                    .unsafe_bitcast[NoneType]()
                    .as_imm()
                    .unsafe_origin_cast[ImmUntrackedOrigin]()
                )
        return fill_readonly_1d_buffer(
            exporter, view, flags, data_ptr, n, is_int
        )
    except e:
        var err_type = cpython.get_error_global("PyExc_BufferError")
        var msg = String(e)
        cpython.PyErr_SetString(err_type, msg.as_c_string_span().ptr())
        return -1


def _arrow_buffer_releasebuffer(
    exporter: PyObjectPtr,
    view: Pointer[Py_buffer, MutUntrackedOrigin],
) abi("C"):
    """CPython `bf_releasebuffer` slot freeing `Py_buffer.internal`."""
    release_readonly_1d_buffer(exporter, view)


def _parse_arrow_target_dtype(
    dtype_obj: PythonObject,
) raises -> Tuple[Int32, Optional[PythonObject]]:
    """Parse a target dtype string (`"float64"`, `"int64"`, or `"auto"`)."""
    var dt_str = String(py=dtype_obj)
    if dt_str == "int64" or dt_str == "int" or dt_str == "l":
        return (NATIVE_KIND_ARROW_INT64, None)
    if (
        dt_str == "float64"
        or dt_str == "float"
        or dt_str == "g"
        or dt_str == "d"
    ):
        return (NATIVE_KIND_ARROW_FLOAT64, None)
    if dt_str == "auto":
        return (-1, None)
    return (
        -1,
        _make_py_error(
            "ValueError",
            String(
                "Unsupported ArrowArray dtype '",
                dt_str,
                "'; expected 'float64', 'int64', or 'auto'",
            ),
        ),
    )


def _extract_factory_obj_and_dtype(
    fn_name: String,
    args: PythonObject,
    kwargs: PythonObject,
) raises -> Tuple[PythonObject, Int32, Optional[PythonObject]]:
    """Parse `(obj, dtype='auto')` positional/keyword arguments for factory methods."""
    var n_args = len(args)
    var n_kwargs = len(kwargs) if Bool(kwargs._obj_ptr) else 0
    if n_args < 1 or n_args > 2:
        return (
            Python.none(),
            -1,
            _make_py_error(
                "TypeError",
                String(fn_name, "() expected 1 or 2 positional arguments"),
            ),
        )
    var obj = args[0]
    var dtype_obj = PythonObject("auto")
    if n_args == 2:
        if n_kwargs > 0:
            return (
                Python.none(),
                -1,
                _make_py_error(
                    "TypeError",
                    String(fn_name, "() received duplicate dtype argument"),
                ),
            )
        dtype_obj = args[1]
    elif n_kwargs > 0:
        var dtype_key = PythonObject("dtype")
        if n_kwargs > 1 or dtype_key not in kwargs:
            return (
                Python.none(),
                -1,
                _make_py_error(
                    "TypeError",
                    String(fn_name, "() got an unexpected keyword argument"),
                ),
            )
        dtype_obj = kwargs[dtype_key]

    var parsed = _parse_arrow_target_dtype(dtype_obj)
    if case .some(exc) = parsed[1]:
        return (Python.none(), -1, exc)
    return (obj, parsed[0], None)


struct _DlpackDeviceOwner(Movable):
    """Atomic ref-counted owner keeping an external non-CPU `DLManagedTensor` alive."""

    var refcount: Atomic[Int64]
    var managed_ptr: Pointer[DLManagedTensor, MutUntrackedOrigin]

    def __init__(
        out self, managed_ptr: Pointer[DLManagedTensor, MutUntrackedOrigin]
    ):
        self.refcount = Atomic[Int64](1)
        self.managed_ptr = managed_ptr


def _dlpack_dev_retain(
    owner_ctx: Optional[OpaquePointer[MutUntrackedOrigin]]
) abi("C"):
    if case .some(ctx) = owner_ctx:
        var p = ctx.unsafe_bitcast[_DlpackDeviceOwner]()
        _ = p[].refcount.fetch_add[ordering=Ordering.relaxed](1)


def _dlpack_dev_release(
    owner_ctx: Optional[OpaquePointer[MutUntrackedOrigin]]
) abi("C"):
    if case .some(ctx) = owner_ctx:
        var p = ctx.unsafe_bitcast[_DlpackDeviceOwner]()
        if p[].refcount.fetch_sub[ordering=Ordering.acquire_release](1) == 1:
            DLManagedTensor.invoke_deleter(p[].managed_ptr)
            dealloc(
                ThinAllocation(unsafe_owned_ptr=p).unsafe_with_layout(
                    Layout[_DlpackDeviceOwner].single()
                )
            )


struct ArrowBuffer(Copyable, Defaultable, Movable, Writable):
    """Contiguous native Mojo columnar buffer backing a `mostra.ArrowArray`."""

    var kind: Int32
    """Column kind (`NATIVE_KIND_ARROW_FLOAT64` or `NATIVE_KIND_ARROW_INT64`)."""
    var float_data: List[Float64]
    """Contiguous `Float64` storage when host-resident and `kind == NATIVE_KIND_ARROW_FLOAT64`."""
    var int_data: List[Int64]
    """Contiguous `Int64` storage when host-resident and `kind == NATIVE_KIND_ARROW_INT64`."""
    var is_device: Bool
    """Whether data currently resides in GPU/device memory rather than host `List` storage."""
    var dl_device_type: Int32
    """DLPack `device_type` (`kDLCPU = 1`, `kDLCUDA = 2`, `kDLMetal = 8`, `kDLROCM = 10`)."""
    var dl_device_id: Int32
    """DLPack `device_id` ordinal."""
    var dev_ptr_addr: Int
    """Raw device data pointer address when `is_device == True`."""
    var dev_length: Int
    """Element count when `is_device == True`."""
    var dev_dtype_bits: UInt8
    """Element bit width on device (`32` for Metal float32, `64` for float64/int64)."""
    var dev_owner_ctx: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Ref-counted device memory owner context."""
    var dev_retain_fn: Optional[_DevRetainFn]
    """C-ABI callback retaining `dev_owner_ctx` on `copy()`."""
    var dev_release_fn: Optional[_DevReleaseFn]
    """C-ABI callback releasing `dev_owner_ctx` on `__deinit__` / host materialization."""
    var dev_copy_to_host_fn: Optional[_DevCopyToHostFn]
    """C-ABI callback copying device memory to host `Float64` or `Int64` storage."""

    def __init__(out self):
        """Construct an empty `float64` `ArrowBuffer`."""
        self.kind = NATIVE_KIND_ARROW_FLOAT64
        self.float_data = List[Float64]()
        self.int_data = List[Int64]()
        self.is_device = False
        self.dl_device_type = kDLCPU
        self.dl_device_id = 0
        self.dev_ptr_addr = 0
        self.dev_length = 0
        self.dev_dtype_bits = 64
        self.dev_owner_ctx = None
        self.dev_retain_fn = None
        self.dev_release_fn = None
        self.dev_copy_to_host_fn = None

    def __init__(out self, *, var floats: List[Float64]):
        """Construct an `ArrowBuffer` owning `floats`.

        Args:
            floats: Contiguous `Float64` buffer.
        """
        self.kind = NATIVE_KIND_ARROW_FLOAT64
        self.float_data = floats^
        self.int_data = List[Int64]()
        self.is_device = False
        self.dl_device_type = kDLCPU
        self.dl_device_id = 0
        self.dev_ptr_addr = 0
        self.dev_length = 0
        self.dev_dtype_bits = 64
        self.dev_owner_ctx = None
        self.dev_retain_fn = None
        self.dev_release_fn = None
        self.dev_copy_to_host_fn = None

    def __init__(out self, *, var ints: List[Int64]):
        """Construct an `ArrowBuffer` owning `ints`.

        Args:
            ints: Contiguous `Int64` buffer.
        """
        self.kind = NATIVE_KIND_ARROW_INT64
        self.float_data = List[Float64]()
        self.int_data = ints^
        self.is_device = False
        self.dl_device_type = kDLCPU
        self.dl_device_id = 0
        self.dev_ptr_addr = 0
        self.dev_length = 0
        self.dev_dtype_bits = 64
        self.dev_owner_ctx = None
        self.dev_retain_fn = None
        self.dev_release_fn = None
        self.dev_copy_to_host_fn = None

    def __init__(
        out self,
        *,
        kind: Int32,
        device_type: Int32,
        device_id: Int32,
        dev_ptr_addr: Int,
        dev_length: Int,
        dev_dtype_bits: UInt8,
        dev_owner_ctx: Optional[OpaquePointer[MutUntrackedOrigin]],
        dev_retain_fn: Optional[_DevRetainFn],
        dev_release_fn: Optional[_DevReleaseFn],
        dev_copy_to_host_fn: Optional[_DevCopyToHostFn],
    ):
        """Construct a device-resident `ArrowBuffer` owning one reference to `dev_owner_ctx`.

        Args:
            kind: Column kind (`NATIVE_KIND_ARROW_FLOAT64` or `NATIVE_KIND_ARROW_INT64`).
            device_type: DLPack device type.
            device_id: DLPack device ordinal.
            dev_ptr_addr: Device memory address.
            dev_length: Element count.
            dev_dtype_bits: Element bit width on device (`32` or `64`).
            dev_owner_ctx: Ref-counted device owner context.
            dev_retain_fn: C-ABI retain callback.
            dev_release_fn: C-ABI release callback.
            dev_copy_to_host_fn: C-ABI device-to-host materialization callback.
        """
        self.kind = kind
        self.float_data = List[Float64]()
        self.int_data = List[Int64]()
        self.is_device = True
        self.dl_device_type = device_type
        self.dl_device_id = device_id
        self.dev_ptr_addr = dev_ptr_addr
        self.dev_length = dev_length
        self.dev_dtype_bits = dev_dtype_bits
        self.dev_owner_ctx = dev_owner_ctx
        self.dev_retain_fn = dev_retain_fn
        self.dev_release_fn = dev_release_fn
        self.dev_copy_to_host_fn = dev_copy_to_host_fn

    def __init__(out self, *, copy: Self):
        """Copy constructor (O(1) refcount bump for device-resident buffers).

        Args:
            copy: Existing `ArrowBuffer` to copy.
        """
        self.kind = copy.kind
        self.float_data = copy.float_data.copy()
        self.int_data = copy.int_data.copy()
        self.is_device = copy.is_device
        self.dl_device_type = copy.dl_device_type
        self.dl_device_id = copy.dl_device_id
        self.dev_ptr_addr = copy.dev_ptr_addr
        self.dev_length = copy.dev_length
        self.dev_dtype_bits = copy.dev_dtype_bits
        self.dev_owner_ctx = copy.dev_owner_ctx
        self.dev_retain_fn = copy.dev_retain_fn
        self.dev_release_fn = copy.dev_release_fn
        self.dev_copy_to_host_fn = copy.dev_copy_to_host_fn
        if self.is_device:
            if case .some(ret_fn) = self.dev_retain_fn:
                ret_fn(self.dev_owner_ctx)

    def __init__(out self, *, deinit move: Self):
        """Move constructor transferring device ownership without refcount churn.

        Args:
            move: Source `ArrowBuffer`.
        """
        self.kind = move.kind
        self.float_data = move.float_data^
        self.int_data = move.int_data^
        self.is_device = move.is_device
        self.dl_device_type = move.dl_device_type
        self.dl_device_id = move.dl_device_id
        self.dev_ptr_addr = move.dev_ptr_addr
        self.dev_length = move.dev_length
        self.dev_dtype_bits = move.dev_dtype_bits
        self.dev_owner_ctx = move.dev_owner_ctx
        self.dev_retain_fn = move.dev_retain_fn
        self.dev_release_fn = move.dev_release_fn
        self.dev_copy_to_host_fn = move.dev_copy_to_host_fn

    def __deinit__(deinit self):
        """Release device-resident ownership if active."""
        if self.is_device:
            if case .some(rel_fn) = self.dev_release_fn:
                rel_fn(self.dev_owner_ctx)

    @always_inline
    def num_elements(self) -> Int:
        """Return the number of elements in this buffer.

        Returns:
            Element count.
        """
        if self.is_device:
            return self.dev_length
        if self.kind == NATIVE_KIND_ARROW_INT64:
            return len(self.int_data)
        return len(self.float_data)

    def ensure_host(mut self) -> Int32:
        """Materialize a device-resident buffer onto host memory if needed.

        Returns:
            `0` on success (or if already host-resident), non-zero error code otherwise.
        """
        if not self.is_device:
            return 0
        var n = self.dev_length
        var is_int = self.kind == NATIVE_KIND_ARROW_INT64
        if n > 0:
            guard case .some(copy_fn) = self.dev_copy_to_host_fn else:
                return -1
            if is_int:
                var ints = List[Int64](unsafe_uninit_length=n)
                var out_opaque = (
                    ints.unsafe_ptr()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                var st = copy_fn(
                    self.dev_owner_ctx,
                    self.dev_ptr_addr,
                    n,
                    self.dev_dtype_bits,
                    True,
                    out_opaque,
                )
                if st != 0:
                    return st
                self.int_data = ints^
                self.float_data.clear()
            else:
                var flts = List[Float64](unsafe_uninit_length=n)
                var out_opaque = (
                    flts.unsafe_ptr()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                var st = copy_fn(
                    self.dev_owner_ctx,
                    self.dev_ptr_addr,
                    n,
                    self.dev_dtype_bits,
                    False,
                    out_opaque,
                )
                if st != 0:
                    return st
                self.float_data = flts^
                self.int_data.clear()
        else:
            self.float_data.clear()
            self.int_data.clear()

        if case .some(rel_fn) = self.dev_release_fn:
            rel_fn(self.dev_owner_ctx)
        self.is_device = False
        self.dl_device_type = kDLCPU
        self.dl_device_id = 0
        self.dev_ptr_addr = 0
        self.dev_length = 0
        self.dev_dtype_bits = 64
        self.dev_owner_ctx = None
        self.dev_retain_fn = None
        self.dev_release_fn = None
        self.dev_copy_to_host_fn = None
        return 0

    def widen_to_float64(mut self):
        """Convert an `int64` `ArrowBuffer` in place to `float64`."""
        if self.is_device:
            _ = self.ensure_host()
        if self.kind == NATIVE_KIND_ARROW_FLOAT64:
            return
        var n = len(self.int_data)
        var flts = List[Float64](unsafe_uninit_length=n)
        for i in range(n):
            flts[i] = Float64(self.int_data[i])
        self.float_data = flts^
        self.int_data.clear()
        self.kind = NATIVE_KIND_ARROW_FLOAT64

    def write_to(self, mut writer: Some[Writer]):
        """Format this `ArrowBuffer` for display.

        Args:
            writer: Output writer.
        """
        var dt = (
            "int64" if self.kind == NATIVE_KIND_ARROW_INT64 else "float64"
        )
        writer.write(
            "ArrowBuffer(dtype=", dt, ", length=", self.num_elements(), ")"
        )

    def write_repr_to(self, mut writer: Some[Writer]):
        """Format debug representation.

        Args:
            writer: Output writer.
        """
        self.write_to(writer)

    def __repr__(self) -> String:
        """Return string representation.

        Returns:
            Human-readable summary string.
        """
        return String(self)

    @staticmethod
    def py_init(
        out self: Self, args: PythonObject, kwargs: PythonObject
    ) raises:
        """Disallow direct unconfigured construction from Python.

        Args:
            args: Positional arguments.
            kwargs: Keyword arguments.

        Returns:
            Never returns; always raises an error.

        Raises:
            Error instructing callers to use factory constructors.
        """
        raise "Use mostra.ArrowArray(...) or mojo_mostra.ArrowBuffer.from_py(...) to construct an ArrowBuffer."

    @staticmethod
    def from_py(
        values: PythonObject, dtype_obj: PythonObject
    ) raises -> PythonObject:
        """Construct an `ArrowBuffer` from a Python sequence, `ArrowArray`, or `__arrow_c_array__` object.

        Args:
            values: Input sequence or Arrow-compatible object.
            dtype_obj: Target dtype string (`"float64"`, `"int64"`, or `"auto"`).

        Returns:
            Allocated `mojo_mostra.ArrowBuffer` Python object.

        Raises:
            Error if unboxing or dtype validation fails.
        """
        var parsed = _parse_arrow_target_dtype(dtype_obj)
        if case .some(exc) = parsed[1]:
            return _restore_python_exception(exc)
        var target_kind = parsed[0]

        var unboxed = _unbox_for_arrow(values, target_kind)
        if case .some(exc) = unboxed[1]:
            return _restore_python_exception(exc)
        var buf = unboxed[0].copy()
        return _dual_alloc_mojo_obj[ArrowBuffer, _TYPE_ID_ARROW_BUFFER](buf^)

    @staticmethod
    def from_buffer(
        mut py_self: PythonObject,
        mut args: PythonObject,
        mut kwargs: PythonObject,
    ) raises -> PythonObject:
        """Construct an `ArrowBuffer` from a PEP 3118 buffer-protocol object.

        Args:
            py_self: Unused class/self handle for static method signature.
            args: Positional arguments `(obj[, dtype])`.
            kwargs: Optional keyword arguments (`dtype="auto"`).

        Returns:
            Allocated `mojo_mostra.ArrowBuffer` Python object.

        Raises:
            Error if argument parsing, buffer acquisition, or validation fails.
        """
        _ = py_self
        var parsed = _extract_factory_obj_and_dtype(
            "ArrowBuffer.from_buffer", args, kwargs
        )
        if case .some(exc) = parsed[2]:
            return _restore_python_exception(exc)
        var unboxed = _unbox_from_buffer(parsed[0], parsed[1])
        if case .some(exc) = unboxed[1]:
            return _restore_python_exception(exc)
        var buf = unboxed[0].copy()
        return _dual_alloc_mojo_obj[ArrowBuffer, _TYPE_ID_ARROW_BUFFER](buf^)

    @staticmethod
    def from_dlpack(
        mut py_self: PythonObject,
        mut args: PythonObject,
        mut kwargs: PythonObject,
    ) raises -> PythonObject:
        """Construct an `ArrowBuffer` from a DLPack provider or `"dltensor"` PyCapsule.

        Args:
            py_self: Unused class/self handle for static method signature.
            args: Positional arguments `(obj[, dtype])`.
            kwargs: Optional keyword arguments (`dtype="auto"`).

        Returns:
            Allocated `mojo_mostra.ArrowBuffer` Python object.

        Raises:
            Error if argument parsing or DLPack consumption fails.
        """
        _ = py_self
        var parsed = _extract_factory_obj_and_dtype(
            "ArrowBuffer.from_dlpack", args, kwargs
        )
        if case .some(exc) = parsed[2]:
            return _restore_python_exception(exc)
        var unboxed = _unbox_from_dlpack(parsed[0], parsed[1])
        if case .some(exc) = unboxed[1]:
            return _restore_python_exception(exc)
        var buf = unboxed[0].copy()
        return _dual_alloc_mojo_obj[ArrowBuffer, _TYPE_ID_ARROW_BUFFER](buf^)

    @staticmethod
    def length(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Return the logical element count.

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python integer element count.

        Raises:
            Error if Python int construction fails.
        """
        return PythonObject(self_ptr[].num_elements())

    @staticmethod
    def get_dtype(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Return `"float64"` or `"int64"`.

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python dtype string.

        Raises:
            Error if Python string construction fails.
        """
        if self_ptr[].kind == NATIVE_KIND_ARROW_INT64:
            return PythonObject("int64")
        return PythonObject("float64")

    @staticmethod
    def nbytes(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Return total data buffer size in bytes (`length * itemsize`).

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python integer byte count.

        Raises:
            Error if Python int construction fails.
        """
        if self_ptr[].is_device:
            return PythonObject(
                self_ptr[].dev_length * (Int(self_ptr[].dev_dtype_bits) // 8)
            )
        return PythonObject(self_ptr[].num_elements() * 8)

    @staticmethod
    def data_ptr(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Return the raw memory address of the contiguous data buffer (`0` if empty).

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python integer memory address.

        Raises:
            Error if Python int construction fails.
        """
        if self_ptr[].is_device:
            return PythonObject(
                self_ptr[].dev_ptr_addr if self_ptr[].dev_length > 0 else 0
            )
        var n = self_ptr[].num_elements()
        if n == 0:
            return PythonObject(0)
        if self_ptr[].kind == NATIVE_KIND_ARROW_INT64:
            return PythonObject(Int(self_ptr[].int_data.unsafe_ptr()))
        return PythonObject(Int(self_ptr[].float_data.unsafe_ptr()))

    @staticmethod
    def get_item(
        self_ptr: Pointer[Self, MutAnyOrigin], idx_obj: PythonObject
    ) raises -> PythonObject:
        """Return element at `idx_obj` (supporting negative indices).

        Args:
            self_ptr: Pointer to self.
            idx_obj: Python integer index.

        Returns:
            Element scalar as a Python `int` or `float`.

        Raises:
            Error if `idx_obj` is not an integer or is out of range.
        """
        var idx_res = _extract_int64_arg(idx_obj, "index")
        if case .some(exc) = idx_res[1]:
            return _restore_python_exception(exc)
        if self_ptr[].ensure_host() != 0:
            return _restore_python_exception(
                _make_py_error(
                    "RuntimeError",
                    "Failed to copy device ArrowBuffer to host",
                )
            )
        var n = self_ptr[].num_elements()
        var idx = Int(idx_res[0])
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            return _restore_python_exception(
                _make_py_error("IndexError", "ArrowArray index out of range")
            )
        ref cpython = Python().cpython()
        if self_ptr[].kind == NATIVE_KIND_ARROW_INT64:
            var p = cpython.PyLong_FromSsize_t(
                Py_ssize_t(self_ptr[].int_data[idx])
            )
            return PythonObject(from_owned=p)
        var pf = cpython.PyFloat_FromDouble(self_ptr[].float_data[idx])
        return PythonObject(from_owned=pf)

    @staticmethod
    def slice_buffer(
        self_ptr: Pointer[Self, MutAnyOrigin],
        start_obj: PythonObject,
        stop_obj: PythonObject,
        step_obj: PythonObject,
    ) raises -> PythonObject:
        """Return a new `ArrowBuffer` containing the slice `[start:stop:step]`.

        Args:
            self_ptr: Pointer to self.
            start_obj: Start index.
            stop_obj: Stop index.
            step_obj: Step stride.

        Returns:
            Newly allocated `ArrowBuffer`.

        Raises:
            Error if slice indices are invalid.
        """
        var start = Int(py=start_obj)
        var stop = Int(py=stop_obj)
        var step = Int(py=step_obj)
        if step == 0:
            return _restore_python_exception(
                _make_py_error("ValueError", "slice step cannot be zero")
            )
        if self_ptr[].ensure_host() != 0:
            return _restore_python_exception(
                _make_py_error(
                    "RuntimeError",
                    "Failed to copy device ArrowBuffer to host",
                )
            )
        if self_ptr[].kind == NATIVE_KIND_ARROW_INT64:
            var out_i = List[Int64]()
            var cur = start
            if step > 0:
                while cur < stop:
                    out_i.append(self_ptr[].int_data[cur])
                    cur += step
            else:
                while cur > stop:
                    out_i.append(self_ptr[].int_data[cur])
                    cur += step
            var b_i = ArrowBuffer(ints=out_i^)
            return _dual_alloc_mojo_obj[ArrowBuffer, _TYPE_ID_ARROW_BUFFER](
                b_i^
            )

        var out_f = List[Float64]()
        var cur = start
        if step > 0:
            while cur < stop:
                out_f.append(self_ptr[].float_data[cur])
                cur += step
        else:
            while cur > stop:
                out_f.append(self_ptr[].float_data[cur])
                cur += step
        var b_f = ArrowBuffer(floats=out_f^)
        return _dual_alloc_mojo_obj[ArrowBuffer, _TYPE_ID_ARROW_BUFFER](b_f^)

    @staticmethod
    def to_list(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Convert this `ArrowBuffer` into a Python `list`.

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python `list` containing all elements.

        Raises:
            Error if list construction fails.
        """
        if self_ptr[].ensure_host() != 0:
            return _restore_python_exception(
                _make_py_error(
                    "RuntimeError",
                    "Failed to copy device ArrowBuffer to host",
                )
            )
        ref cpython = Python().cpython()
        var n = self_ptr[].num_elements()
        var list_ptr = cpython.PyList_New(Py_ssize_t(n))
        if not list_ptr:
            return PythonObject(from_owned=PyObjectPtr())
        if self_ptr[].kind == NATIVE_KIND_ARROW_INT64:
            for i in range(n):
                var item = cpython.PyLong_FromSsize_t(
                    Py_ssize_t(self_ptr[].int_data[i])
                )
                if not item:
                    _ = PythonObject(from_owned=list_ptr)
                    return PythonObject(from_owned=PyObjectPtr())
                _ = cpython.PyList_SetItem(list_ptr, Py_ssize_t(i), item)
        else:
            for i in range(n):
                var item = cpython.PyFloat_FromDouble(self_ptr[].float_data[i])
                if not item:
                    _ = PythonObject(from_owned=list_ptr)
                    return PythonObject(from_owned=PyObjectPtr())
                _ = cpython.PyList_SetItem(list_ptr, Py_ssize_t(i), item)
        return PythonObject(from_owned=list_ptr)

    @staticmethod
    def export_c_capsules(py_self: PythonObject) raises -> PythonObject:
        """Export `("arrow_schema", "arrow_array")` PyCapsules conforming to the Apache Arrow C Data Interface.

        Args:
            py_self: Python object handle for `self`.

        Returns:
            2-tuple `(schema_capsule, array_capsule)`.

        Raises:
            Error if capsule allocation fails.
        """
        var self_ptr = _dual_downcast_ptr[Self, _TYPE_ID_ARROW_BUFFER](py_self)
        if self_ptr[].ensure_host() != 0:
            return _restore_python_exception(
                _make_py_error(
                    "RuntimeError",
                    "Failed to copy device ArrowBuffer to host",
                )
            )
        var n = self_ptr[].num_elements()
        var is_int = self_ptr[].kind == NATIVE_KIND_ARROW_INT64
        var fmt_ptr = (
            _ARROW_FMT_INT64.unsafe_ptr().unsafe_origin_cast[
                ImmUntrackedOrigin
            ]() if is_int else _ARROW_FMT_FLOAT64.unsafe_ptr().unsafe_origin_cast[
                ImmUntrackedOrigin
            ]()
        )
        var name_ptr = _ARROW_NAME_EMPTY.unsafe_ptr().unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()

        # 1. Allocate ArrowCSchema
        var schema_alloc = alloc(Layout[ArrowCSchema].single())
        var schema_ptr = schema_alloc^.unsafe_leak()
        schema_ptr.write(
            ArrowCSchema(
                fmt_ptr,
                name_ptr,
                None,
                0,
                0,
                None,
                None,
                Optional[ArrowSchemaReleaseFn](_release_exported_arrow_schema),
                None,
            )
        )

        # 2. Allocate 2-element buffers pointer array + private_data + ArrowCArray
        var bufs_alloc = alloc(
            Layout[Optional[OpaquePointer[ImmUntrackedOrigin]]](length=2)
        )
        var bufs_ptr = bufs_alloc^.unsafe_leak()
        bufs_ptr.unsafe_offset(0).write(None)
        if n == 0:
            bufs_ptr.unsafe_offset(1).write(None)
        elif is_int:
            bufs_ptr.unsafe_offset(1).write(
                self_ptr[].int_data.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .as_imm()
                .unsafe_origin_cast[ImmUntrackedOrigin]()
            )
        else:
            bufs_ptr.unsafe_offset(1).write(
                self_ptr[].float_data.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .as_imm()
                .unsafe_origin_cast[ImmUntrackedOrigin]()
            )

        ref cpython = Python().cpython()
        cpython.Py_IncRef(py_self._obj_ptr)
        var priv_alloc = alloc(Layout[_ArrowExportPrivateData].single())
        var priv_ptr = priv_alloc^.unsafe_leak()
        priv_ptr.write(_ArrowExportPrivateData(py_self._obj_ptr, bufs_ptr))

        var arr_alloc = alloc(Layout[ArrowCArray].single())
        var arr_ptr = arr_alloc^.unsafe_leak()
        arr_ptr.write(
            ArrowCArray(
                Int64(n),
                0,
                0,
                2,
                0,
                bufs_ptr,
                None,
                None,
                Optional[ArrowArrayReleaseFn](_release_exported_arrow_array),
                priv_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
            )
        )

        var schema_cap_ptr = cpython.PyCapsule_New(
            schema_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            ARROW_SCHEMA_CAPSULE_NAME,
            _destroy_arrow_schema_capsule,
        )
        if not schema_cap_ptr:
            _release_exported_arrow_schema(schema_ptr)
            dealloc(
                ThinAllocation(unsafe_owned_ptr=schema_ptr).unsafe_with_layout(
                    Layout[ArrowCSchema].single()
                )
            )
            _release_exported_arrow_array(arr_ptr)
            dealloc(
                ThinAllocation(unsafe_owned_ptr=arr_ptr).unsafe_with_layout(
                    Layout[ArrowCArray].single()
                )
            )
            var exc_ptr = cpython.PyErr_GetRaisedException()
            return _restore_python_exception(PythonObject(from_owned=exc_ptr))

        var schema_cap = PythonObject(from_owned=schema_cap_ptr)
        var arr_cap_ptr = cpython.PyCapsule_New(
            arr_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            ARROW_ARRAY_CAPSULE_NAME,
            _destroy_arrow_array_capsule,
        )
        if not arr_cap_ptr:
            _release_exported_arrow_array(arr_ptr)
            dealloc(
                ThinAllocation(unsafe_owned_ptr=arr_ptr).unsafe_with_layout(
                    Layout[ArrowCArray].single()
                )
            )
            var exc_ptr = cpython.PyErr_GetRaisedException()
            return _restore_python_exception(PythonObject(from_owned=exc_ptr))

        var arr_cap = PythonObject(from_owned=arr_cap_ptr)
        var tp_ptr = cpython.PyTuple_New(2)
        if not tp_ptr:
            var exc_ptr = cpython.PyErr_GetRaisedException()
            return _restore_python_exception(PythonObject(from_owned=exc_ptr))
        _ = cpython.PyTuple_SetItem(tp_ptr, 0, schema_cap^.steal_data())
        _ = cpython.PyTuple_SetItem(tp_ptr, 1, arr_cap^.steal_data())
        return PythonObject(from_owned=tp_ptr)

    @staticmethod
    def export_dlpack(py_self: PythonObject) raises -> PythonObject:
        """Export a `"dltensor"` DLPack `PyCapsule` sharing this buffer's memory.

        Args:
            py_self: Python object handle for `self`.

        Returns:
            Unconsumed `"dltensor"` `PyCapsule`.

        Raises:
            Error if capsule allocation fails.
        """
        var self_ptr = _dual_downcast_ptr[Self, _TYPE_ID_ARROW_BUFFER](py_self)
        var n = self_ptr[].num_elements()
        var is_int = self_ptr[].kind == NATIVE_KIND_ARROW_INT64
        var dtype_code = kDLInt if is_int else kDLFloat
        if self_ptr[].is_device:
            var dev_ptr: Optional[OpaquePointer[MutUntrackedOrigin]] = None
            if n > 0 and self_ptr[].dev_ptr_addr != 0:
                dev_ptr = OpaquePointer[MutUntrackedOrigin](
                    unsafe_from_address=self_ptr[].dev_ptr_addr
                )
            return export_dlpack_capsule(
                py_self._obj_ptr,
                dev_ptr,
                n,
                self_ptr[].dl_device_type,
                self_ptr[].dl_device_id,
                dtype_code,
                self_ptr[].dev_dtype_bits,
            )

        var data_ptr: Optional[OpaquePointer[MutUntrackedOrigin]] = None
        if n > 0:
            if is_int:
                data_ptr = (
                    self_ptr[].int_data.unsafe_ptr()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
            else:
                data_ptr = (
                    self_ptr[].float_data.unsafe_ptr()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
        return export_dlpack_capsule(
            py_self._obj_ptr,
            data_ptr,
            n,
            kDLCPU,
            Int32(0),
            dtype_code,
            UInt8(64),
        )

    @staticmethod
    def dlpack_device(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Return `(device_type, device_id)` for this buffer's DLPack residency.

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python 2-tuple `(device_type, device_id)`.

        Raises:
            Error if tuple creation fails.
        """
        if self_ptr[].is_device:
            return Python.tuple(
                Int(self_ptr[].dl_device_type), Int(self_ptr[].dl_device_id)
            )
        return Python.tuple(Int(kDLCPU), 0)

    @staticmethod
    def __dlpack__(
        mut py_self: PythonObject,
        mut args: PythonObject,
        mut kwargs: PythonObject,
    ) raises -> PythonObject:
        """Implement Python `__dlpack__(*, stream=None, max_version=None, dl_device=None, copy=None)`.

        Args:
            py_self: Python object handle for `self`.
            args: Positional arguments (must be empty).
            kwargs: Optional keyword arguments (`stream`, `max_version`, `dl_device`, `copy`).

        Returns:
            Unconsumed `"dltensor"` `PyCapsule`.

        Raises:
            Error on invalid arguments or unsupported target device.
        """
        if len(args) > 0:
            return _restore_python_exception(
                _make_py_error(
                    "TypeError",
                    "ArrowBuffer.__dlpack__() takes no positional arguments",
                )
            )
        var target_obj = py_self
        if Bool(kwargs._obj_ptr) and len(kwargs) > 0:
            var self_ptr = _dual_downcast_ptr[Self, _TYPE_ID_ARROW_BUFFER](py_self)
            var dl_dev_key = PythonObject("dl_device")
            if dl_dev_key in kwargs:
                var dev = kwargs[dl_dev_key]
                if Bool(dev != Python.none()):
                    if len(dev) != 2:
                        return _restore_python_exception(
                            _make_py_error(
                                "ValueError",
                                "dl_device must be a (device_type, device_id) 2-tuple",
                            )
                        )
                    var req_type = Int(py=dev[0])
                    var req_id = Int(py=dev[1])
                    if self_ptr[].is_device:
                        if req_type == Int(kDLCPU) and req_id == 0:
                            var cloned = self_ptr[].copy()
                            if cloned.ensure_host() != 0:
                                return _restore_python_exception(
                                    _make_py_error(
                                        "RuntimeError",
                                        "Failed to copy device ArrowBuffer to host",
                                    )
                                )
                            target_obj = _dual_alloc_mojo_obj[
                                ArrowBuffer, _TYPE_ID_ARROW_BUFFER
                            ](cloned^)
                        elif (
                            req_type != Int(self_ptr[].dl_device_type)
                            or req_id != Int(self_ptr[].dl_device_id)
                        ):
                            return _restore_python_exception(
                                _make_py_error(
                                    "ValueError",
                                    "Requested dl_device does not match ArrowBuffer device",
                                )
                            )
                    elif req_type != Int(kDLCPU) or req_id != 0:
                        return _restore_python_exception(
                            _make_py_error(
                                "ValueError",
                                "ArrowBuffer only supports CPU DLPack device (1, 0)",
                            )
                        )
            var copy_key = PythonObject("copy")
            if copy_key in kwargs:
                var copy_flag = kwargs[copy_key]
                if Bool(copy_flag != Python.none()) and Bool(copy_flag):
                    if target_obj._obj_ptr == py_self._obj_ptr:
                        var cloned = self_ptr[].copy()
                        target_obj = _dual_alloc_mojo_obj[
                            ArrowBuffer, _TYPE_ID_ARROW_BUFFER
                        ](cloned^)
        return Self.export_dlpack(target_obj)

    @staticmethod
    def __dlpack_device__(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Implement Python `__dlpack_device__() -> (1, 0)`.

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python 2-tuple `(1, 0)`.

        Raises:
            Error if tuple creation fails.
        """
        return Self.dlpack_device(self_ptr)


struct _ArrowEvalResult(Copyable, Defaultable, Movable):
    """Result of evaluating an Arrow native stage or fused Arrow chain without the GIL."""

    var buffer: ArrowBuffer
    var status: Int32

    def __init__(out self):
        self.buffer = ArrowBuffer()
        self.status = 0

    def __init__(out self, var buffer: ArrowBuffer, status: Int32):
        self.buffer = buffer^
        self.status = status

    def __init__(out self, *, copy: Self):
        self.buffer = copy.buffer.copy()
        self.status = copy.status

    def take_buffer(deinit self) -> ArrowBuffer:
        """Consume this result and move out the owned `ArrowBuffer` without copying."""
        return self.buffer^


def _extract_int64_arg(
    py_val: PythonObject, arg_name: String
) -> Tuple[Int64, Optional[PythonObject]]:
    """Extract an `Int64` argument while rejecting `bool` and preserving `OverflowError`."""
    ref cpython = Python().cpython()
    var ptr = py_val._obj_ptr
    if _py_bool_check(ptr) or not _py_long_check(ptr):
        return (
            Int64(0),
            _make_py_error(
                "TypeError",
                String("Expected an int for '", arg_name, "'"),
            ),
        )
    var v = cpython.PyLong_AsSsize_t(ptr)
    if v == Py_ssize_t(-1) and cpython.PyErr_Occurred():
        var exc_ptr = cpython.PyErr_GetRaisedException()
        return (Int64(0), PythonObject(from_owned=exc_ptr))
    return (Int64(v), None)


def _unbox_for_native(
    py_val: PythonObject, expected_kind: Int32
) -> Tuple[NativeValue, Optional[PythonObject]]:
    """Unbox a Python scalar into `NativeValue` while holding the GIL."""
    ref cpython = Python().cpython()
    var ptr = py_val._obj_ptr

    if expected_kind == NATIVE_KIND_INT64:
        if _py_bool_check(ptr) or not _py_long_check(ptr):
            return (
                NativeValue(),
                _make_py_error(
                    "TypeError",
                    "NativeStage (int) expected an int input",
                ),
            )
        var v = cpython.PyLong_AsSsize_t(ptr)
        if v == Py_ssize_t(-1) and cpython.PyErr_Occurred():
            var exc_ptr = cpython.PyErr_GetRaisedException()
            return (NativeValue(), PythonObject(from_owned=exc_ptr))
        return (NativeValue.from_int(Int64(v)), None)

    if expected_kind == NATIVE_KIND_FLOAT64:
        if _py_bool_check(ptr) or (
            not _py_float_check(ptr) and not _py_long_check(ptr)
        ):
            return (
                NativeValue(),
                _make_py_error(
                    "TypeError",
                    "NativeStage (float) expected a float or int input",
                ),
            )
        var d = cpython.PyFloat_AsDouble(ptr)
        if d == -1.0 and cpython.PyErr_Occurred():
            var exc_ptr = cpython.PyErr_GetRaisedException()
            return (NativeValue(), PythonObject(from_owned=exc_ptr))
        return (NativeValue.from_float(Float64(d)), None)

    # NATIVE_KIND_VALUE accepts bool, int, or float
    if _py_bool_check(ptr):
        var b = cpython.PyLong_AsSsize_t(ptr)
        return (NativeValue.from_bool(b != 0), None)
    if _py_long_check(ptr):
        var v = cpython.PyLong_AsSsize_t(ptr)
        if v == Py_ssize_t(-1) and cpython.PyErr_Occurred():
            var exc_ptr = cpython.PyErr_GetRaisedException()
            return (NativeValue(), PythonObject(from_owned=exc_ptr))
        return (NativeValue.from_int(Int64(v)), None)
    if _py_float_check(ptr):
        var d = cpython.PyFloat_AsDouble(ptr)
        if d == -1.0 and cpython.PyErr_Occurred():
            var exc_ptr = cpython.PyErr_GetRaisedException()
            return (NativeValue(), PythonObject(from_owned=exc_ptr))
        return (NativeValue.from_float(Float64(d)), None)

    return (
        NativeValue(),
        _make_py_error(
            "TypeError",
            "NativeStage (value) expected bool, int, or float input",
        ),
    )


def _box_from_native(val: NativeValue) -> _CallResult:
    """Box a `NativeValue` back into a `PythonObject` while holding the GIL."""
    ref cpython = Python().cpython()
    var obj_ptr: PyObjectPtr
    if val.kind == NATIVE_VAL_BOOL:
        obj_ptr = cpython.PyBool_FromLong(
            c_long(1) if val.int_val != 0 else c_long(0)
        )
    elif val.kind == NATIVE_VAL_FLOAT64:
        obj_ptr = cpython.PyFloat_FromDouble(val.float_val)
    elif val.kind == NATIVE_VAL_INT64:
        obj_ptr = cpython.PyLong_FromSsize_t(Py_ssize_t(val.int_val))
    else:
        return _CallResult(
            error=_make_py_error(
                "ValueError",
                String("Unknown NativeValue kind: ", val.kind),
            )
        )

    if not obj_ptr:
        var exc_ptr = cpython.PyErr_GetRaisedException()
        return _CallResult(error=PythonObject(from_owned=exc_ptr))
    return _CallResult(PythonObject(from_owned=obj_ptr))


def _unbox_from_arrow_c_capsules(
    schema_cap: PythonObject,
    array_cap: PythonObject,
    expected_kind: Int32,
) -> Tuple[ArrowBuffer, Optional[PythonObject]]:
    """Extract an `ArrowBuffer` from `("arrow_schema", "arrow_array")` PyCapsules."""
    ref cpython = Python().cpython()
    if not _pycapsule_is_valid(
        schema_cap._obj_ptr, String(ARROW_SCHEMA_CAPSULE_NAME)
    ):
        return (
            ArrowBuffer(),
            _make_py_error(
                "TypeError",
                "Expected a PyCapsule named 'arrow_schema' from __arrow_c_array__()",
            ),
        )
    if not _pycapsule_is_valid(
        array_cap._obj_ptr, String(ARROW_ARRAY_CAPSULE_NAME)
    ):
        return (
            ArrowBuffer(),
            _make_py_error(
                "TypeError",
                "Expected a PyCapsule named 'arrow_array' from __arrow_c_array__()",
            ),
        )

    var raw_schema: OpaquePointer[MutUntrackedOrigin]
    var raw_array: OpaquePointer[MutUntrackedOrigin]
    try:
        raw_schema = cpython.PyCapsule_GetPointer(
            schema_cap._obj_ptr, String(ARROW_SCHEMA_CAPSULE_NAME)
        )
        raw_array = cpython.PyCapsule_GetPointer(
            array_cap._obj_ptr, String(ARROW_ARRAY_CAPSULE_NAME)
        )
    except:
        var exc_ptr = cpython.PyErr_GetRaisedException()
        return (ArrowBuffer(), PythonObject(from_owned=exc_ptr))

    var schema_ptr = raw_schema.unsafe_bitcast[ArrowCSchema]()
    var array_ptr = raw_array.unsafe_bitcast[ArrowCArray]()
    if not schema_ptr[].release or not array_ptr[].release:
        return (
            ArrowBuffer(),
            _make_py_error(
                "ValueError",
                "Arrow C Data Interface struct has already been released",
            ),
        )

    var fmt_byte: UInt8 = 0
    var fmt_second: UInt8 = 0
    if case .some(fmt_p) = schema_ptr[].format:
        fmt_byte = fmt_p[unsafe_offset=0]
        fmt_second = fmt_p[unsafe_offset=1]

    if fmt_second != 0 or (
        fmt_byte != UInt8(ord("g"))
        and fmt_byte != UInt8(ord("f"))
        and fmt_byte != UInt8(ord("l"))
        and fmt_byte != UInt8(ord("i"))
    ):
        if case .some(rel_a) = array_ptr[].release:
            rel_a(array_ptr)
        if case .some(rel_s) = schema_ptr[].release:
            rel_s(schema_ptr)
        return (
            ArrowBuffer(),
            _make_py_error(
                "TypeError",
                "Unsupported Arrow C format string; expected 'g' (float64), 'f' (float32), 'l' (int64), or 'i' (int32)",
            ),
        )

    if array_ptr[].null_count > 0:
        if case .some(rel_a) = array_ptr[].release:
            rel_a(array_ptr)
        if case .some(rel_s) = schema_ptr[].release:
            rel_s(schema_ptr)
        return (
            ArrowBuffer(),
            _make_py_error(
                "ValueError",
                "Arrow arrays with null values (null_count > 0) are not supported by native stages",
            ),
        )

    var is_src_int = fmt_byte == UInt8(ord("l")) or fmt_byte == UInt8(ord("i"))
    if expected_kind == NATIVE_KIND_ARROW_INT64 and not is_src_int:
        if case .some(rel_a) = array_ptr[].release:
            rel_a(array_ptr)
        if case .some(rel_s) = schema_ptr[].release:
            rel_s(schema_ptr)
        return (
            ArrowBuffer(),
            _make_py_error(
                "TypeError",
                "NativeStage (arrow_int64) expected an integer Arrow array or sequence",
            ),
        )

    var out_is_int = (
        expected_kind == NATIVE_KIND_ARROW_INT64
        or (expected_kind < 0 and is_src_int)
    )
    var n = Int(array_ptr[].length)
    var offset = Int(array_ptr[].offset)
    if n < 0 or offset < 0:
        if case .some(rel_a) = array_ptr[].release:
            rel_a(array_ptr)
        if case .some(rel_s) = schema_ptr[].release:
            rel_s(schema_ptr)
        return (
            ArrowBuffer(),
            _make_py_error("ValueError", "Invalid negative ArrowCArray length or offset"),
        )

    if n == 0:
        if case .some(rel_a) = array_ptr[].release:
            rel_a(array_ptr)
        if case .some(rel_s) = schema_ptr[].release:
            rel_s(schema_ptr)
        if out_is_int:
            return (ArrowBuffer(ints=List[Int64]()), None)
        return (ArrowBuffer(floats=List[Float64]()), None)

    var data_opaque: Optional[OpaquePointer[ImmUntrackedOrigin]] = None
    if array_ptr[].n_buffers >= 2:
        if case .some(bufs) = array_ptr[].buffers:
            data_opaque = bufs[unsafe_offset=1]

    if not data_opaque:
        if case .some(rel_a) = array_ptr[].release:
            rel_a(array_ptr)
        if case .some(rel_s) = schema_ptr[].release:
            rel_s(schema_ptr)
        return (
            ArrowBuffer(),
            _make_py_error("ValueError", "ArrowCArray data buffer pointer (buffers[1]) is NULL"),
        )

    var raw_data = data_opaque.value()
    var result_buf: ArrowBuffer
    if out_is_int:
        var ints = List[Int64](unsafe_uninit_length=n)
        if fmt_byte == UInt8(ord("l")):
            var src_i64 = raw_data.unsafe_bitcast[Int64]().unsafe_offset(offset)
            for i in range(n):
                ints[i] = src_i64[unsafe_offset=i]
        else:
            var src_i32 = raw_data.unsafe_bitcast[Int32]().unsafe_offset(offset)
            for i in range(n):
                ints[i] = Int64(src_i32[unsafe_offset=i])
        result_buf = ArrowBuffer(ints=ints^)
    else:
        var flts = List[Float64](unsafe_uninit_length=n)
        if fmt_byte == UInt8(ord("g")):
            var src_f64 = raw_data.unsafe_bitcast[Float64]().unsafe_offset(offset)
            for i in range(n):
                flts[i] = src_f64[unsafe_offset=i]
        elif fmt_byte == UInt8(ord("f")):
            var src_f32 = raw_data.unsafe_bitcast[Float32]().unsafe_offset(offset)
            for i in range(n):
                flts[i] = Float64(src_f32[unsafe_offset=i])
        elif fmt_byte == UInt8(ord("l")):
            var src_i64 = raw_data.unsafe_bitcast[Int64]().unsafe_offset(offset)
            for i in range(n):
                flts[i] = Float64(src_i64[unsafe_offset=i])
        else:
            var src_i32 = raw_data.unsafe_bitcast[Int32]().unsafe_offset(offset)
            for i in range(n):
                flts[i] = Float64(src_i32[unsafe_offset=i])
        result_buf = ArrowBuffer(floats=flts^)

    if case .some(rel_a) = array_ptr[].release:
        rel_a(array_ptr)
    if case .some(rel_s) = schema_ptr[].release:
        rel_s(schema_ptr)
    return (result_buf^, None)


def _unbox_from_buffer(
    obj: PythonObject, expected_kind: Int32
) -> Tuple[ArrowBuffer, Optional[PythonObject]]:
    """Extract an `ArrowBuffer` from any PEP 3118 / PEP 688 buffer provider."""
    var view = _PyBufferView()
    var acq_res = view.acquire(obj)
    if case .some(exc) = acq_res[1]:
        return (ArrowBuffer(), exc)
    if not acq_res[0]:
        return (
            ArrowBuffer(),
            _make_py_error(
                "TypeError",
                "from_buffer() requires an object supporting the Python buffer protocol",
            ),
        )
    var n = view.length()
    var dk = view.dtype_kind()

    if expected_kind == NATIVE_KIND_ARROW_INT64:
        if dk != BUF_DTYPE_INT64:
            view.release()
            return (
                ArrowBuffer(),
                _make_py_error(
                    "TypeError",
                    "NativeStage (arrow_int64) expected an int64 buffer or sequence",
                ),
            )
        if n == 0:
            view.release()
            return (ArrowBuffer(ints=List[Int64]()), None)
        var ints = copy_i64_from_ptr(view.as_int64_ptr().value(), n)
        view.release()
        return (ArrowBuffer(ints=ints^), None)

    var out_is_int = expected_kind < 0 and dk == BUF_DTYPE_INT64
    if out_is_int:
        if n == 0:
            view.release()
            return (ArrowBuffer(ints=List[Int64]()), None)
        var ints = copy_i64_from_ptr(view.as_int64_ptr().value(), n)
        view.release()
        return (ArrowBuffer(ints=ints^), None)

    if n == 0:
        view.release()
        return (ArrowBuffer(floats=List[Float64]()), None)

    if dk == BUF_DTYPE_FLOAT64:
        var flts = copy_f64_from_ptr(view.as_float64_ptr().value(), n)
        view.release()
        return (ArrowBuffer(floats=flts^), None)
    if dk == BUF_DTYPE_FLOAT32:
        var flts = widen_f32_to_f64(view.as_float32_ptr().value(), n)
        view.release()
        return (ArrowBuffer(floats=flts^), None)

    var src_i = view.as_int64_ptr().value()
    var flts = List[Float64](unsafe_uninit_length=n)
    for i in range(n):
        flts[i] = Float64(src_i[unsafe_offset=i])
    view.release()
    return (ArrowBuffer(floats=flts^), None)


def _unbox_from_dlpack(
    obj_or_cap: PythonObject, expected_kind: Int32
) -> Tuple[ArrowBuffer, Optional[PythonObject]]:
    """Extract an `ArrowBuffer` from a `__dlpack__` provider or `'dltensor'` PyCapsule."""
    ref cpython = Python().cpython()
    var cap: PythonObject
    if cpython.PyObject_HasAttrString(obj_or_cap._obj_ptr, "__dlpack__") != 0:
        try:
            cap = obj_or_cap.__dlpack__()
        except:
            if cpython.PyErr_Occurred():
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return (ArrowBuffer(), PythonObject(from_owned=exc_ptr))
            return (
                ArrowBuffer(),
                _make_py_error("TypeError", "Failed to call __dlpack__()"),
            )
    else:
        cap = obj_or_cap

    var dl = _DLPackConsumer()
    if case .some(exc) = dl.consume_capsule(cap):
        return (ArrowBuffer(), exc)

    var dk = dl.dtype_kind()
    var is_src_int = dk == BUF_DTYPE_INT64 or dk == BUF_DTYPE_INT32
    if expected_kind == NATIVE_KIND_ARROW_INT64 and not is_src_int:
        dl.release()
        return (
            ArrowBuffer(),
            _make_py_error(
                "TypeError",
                "NativeStage (arrow_int64) expected an integer DLPack tensor",
            ),
        )

    var out_is_int = expected_kind == NATIVE_KIND_ARROW_INT64 or (
        expected_kind < 0 and is_src_int
    )
    var n = dl.length()

    if not dl.is_cpu_accessible():
        var dev_t = dl.device_type()
        var dev_id = dl.device_id()
        var has_gpu_accel = False
        var copy_to_host_fn: Optional[_DevCopyToHostFn] = None
        try:
            var cache = _CAPI_CACHE.get_or_create_ptr()
            has_gpu_accel = cache[].has_gpu_backend
            copy_to_host_fn = cache[].gpu_copy_to_host_fn
        except:
            pass

        var supported_dev = (
            dev_t == kDLCUDA or dev_t == kDLMetal or dev_t == kDLROCM
        )
        if not has_gpu_accel or not supported_dev:
            dl.release()
            return (
                ArrowBuffer(),
                _make_py_error(
                    "ValueError",
                    String(
                        "Unsupported non-CPU DLPack device_type=",
                        Int(dev_t),
                        " (CPU devices 1, 3, 13 supported)",
                    ),
                ),
            )

        var bits: UInt8 = 64
        if out_is_int:
            if dk != BUF_DTYPE_INT64:
                dl.release()
                return (
                    ArrowBuffer(),
                    _make_py_error(
                        "TypeError",
                        "Device-resident DLPack arrow_int64 requires int64 tensor",
                    ),
                )
        else:
            if dk == BUF_DTYPE_FLOAT32:
                bits = 32
            elif dk == BUF_DTYPE_FLOAT64:
                bits = 64
            else:
                dl.release()
                return (
                    ArrowBuffer(),
                    _make_py_error(
                        "TypeError",
                        "Device-resident DLPack float tensor must be float32 or float64",
                    ),
                )

        if n == 0:
            dl.release()
            return (
                ArrowBuffer(
                    kind=(
                        NATIVE_KIND_ARROW_INT64 if out_is_int else NATIVE_KIND_ARROW_FLOAT64
                    ),
                    device_type=dev_t,
                    device_id=dev_id,
                    dev_ptr_addr=0,
                    dev_length=0,
                    dev_dtype_bits=bits,
                    dev_owner_ctx=None,
                    dev_retain_fn=None,
                    dev_release_fn=None,
                    dev_copy_to_host_fn=copy_to_host_fn,
                ),
                None,
            )

        var mp = dl._managed_ptr.value()
        dl._managed_ptr = None
        var owner_alloc = alloc(Layout[_DlpackDeviceOwner].single())
        var owner_ptr = owner_alloc^.unsafe_leak()
        owner_ptr.write(_DlpackDeviceOwner(mp))
        var owner_opaque = (
            owner_ptr.unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        return (
            ArrowBuffer(
                kind=(
                    NATIVE_KIND_ARROW_INT64 if out_is_int else NATIVE_KIND_ARROW_FLOAT64
                ),
                device_type=dev_t,
                device_id=dev_id,
                dev_ptr_addr=dl.data_addr(),
                dev_length=n,
                dev_dtype_bits=bits,
                dev_owner_ctx=Optional[OpaquePointer[MutUntrackedOrigin]](
                    owner_opaque
                ),
                dev_retain_fn=Optional[_DevRetainFn](_dlpack_dev_retain),
                dev_release_fn=Optional[_DevReleaseFn](_dlpack_dev_release),
                dev_copy_to_host_fn=copy_to_host_fn,
            ),
            None,
        )

    if n == 0:
        dl.release()
        if out_is_int:
            return (ArrowBuffer(ints=List[Int64]()), None)
        return (ArrowBuffer(floats=List[Float64]()), None)

    var raw = OpaquePointer[ImmUntrackedOrigin](
        unsafe_from_address=dl.data_addr()
    )
    var result_buf: ArrowBuffer
    if out_is_int:
        if dk == BUF_DTYPE_INT64:
            result_buf = ArrowBuffer(
                ints=copy_i64_from_ptr(raw.unsafe_bitcast[Int64](), n)
            )
        else:
            var src_i32 = raw.unsafe_bitcast[Int32]()
            var ints = List[Int64](unsafe_uninit_length=n)
            for i in range(n):
                ints[i] = Int64(src_i32[unsafe_offset=i])
            result_buf = ArrowBuffer(ints=ints^)
    else:
        if dk == BUF_DTYPE_FLOAT64:
            result_buf = ArrowBuffer(
                floats=copy_f64_from_ptr(raw.unsafe_bitcast[Float64](), n)
            )
        elif dk == BUF_DTYPE_FLOAT32:
            result_buf = ArrowBuffer(
                floats=widen_f32_to_f64(raw.unsafe_bitcast[Float32](), n)
            )
        elif dk == BUF_DTYPE_INT64:
            var src_i64 = raw.unsafe_bitcast[Int64]()
            var flts = List[Float64](unsafe_uninit_length=n)
            for i in range(n):
                flts[i] = Float64(src_i64[unsafe_offset=i])
            result_buf = ArrowBuffer(floats=flts^)
        else:
            var src_i32 = raw.unsafe_bitcast[Int32]()
            var flts = List[Float64](unsafe_uninit_length=n)
            for i in range(n):
                flts[i] = Float64(src_i32[unsafe_offset=i])
            result_buf = ArrowBuffer(floats=flts^)

    dl.release()
    return (result_buf^, None)


def _unbox_for_arrow(
    py_val: PythonObject, expected_kind: Int32
) -> Tuple[ArrowBuffer, Optional[PythonObject]]:
    """Extract an `ArrowBuffer` from `ArrowArray`, `__arrow_c_array__`, buffer, DLPack, or a sequence."""
    # 1. Fast path: direct ArrowBuffer or wrapper with `_buffer`
    if case .some(ab_ptr) = _dual_try_downcast[
        ArrowBuffer, _TYPE_ID_ARROW_BUFFER
    ](py_val):
        if (
            expected_kind == NATIVE_KIND_ARROW_INT64
            and ab_ptr[].kind != NATIVE_KIND_ARROW_INT64
        ):
            return (
                ArrowBuffer(),
                _make_py_error(
                    "TypeError",
                    "NativeStage (arrow_int64) expected an integer Arrow array or sequence",
                ),
            )
        var copied = ab_ptr[].copy()
        if (
            expected_kind == NATIVE_KIND_ARROW_FLOAT64
            and copied.kind == NATIVE_KIND_ARROW_INT64
        ):
            copied.widen_to_float64()
        return (copied^, None)

    ref cpython = Python().cpython()
    if cpython.PyObject_HasAttrString(py_val._obj_ptr, "_buffer") != 0:
        try:
            var inner_obj = py_val._buffer
            if case .some(ab_ptr) = _dual_try_downcast[
                ArrowBuffer, _TYPE_ID_ARROW_BUFFER
            ](inner_obj):
                if (
                    expected_kind == NATIVE_KIND_ARROW_INT64
                    and ab_ptr[].kind != NATIVE_KIND_ARROW_INT64
                ):
                    return (
                        ArrowBuffer(),
                        _make_py_error(
                            "TypeError",
                            "NativeStage (arrow_int64) expected an integer Arrow array or sequence",
                        ),
                    )
                var copied = ab_ptr[].copy()
                if (
                    expected_kind == NATIVE_KIND_ARROW_FLOAT64
                    and copied.kind == NATIVE_KIND_ARROW_INT64
                ):
                    copied.widen_to_float64()
                return (copied^, None)
        except:
            cpython.PyErr_Clear()

    # 2. Apache Arrow PyCapsule Interface (`__arrow_c_array__`)
    if (
        cpython.PyObject_HasAttrString(py_val._obj_ptr, "__arrow_c_array__")
        != 0
    ):
        try:
            var caps = py_val.__arrow_c_array__()
            if len(caps) != 2:
                return (
                    ArrowBuffer(),
                    _make_py_error(
                        "TypeError",
                        "__arrow_c_array__() must return a (schema_capsule, array_capsule) 2-tuple",
                    ),
                )
            return _unbox_from_arrow_c_capsules(caps[0], caps[1], expected_kind)
        except:
            if cpython.PyErr_Occurred():
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return (ArrowBuffer(), PythonObject(from_owned=exc_ptr))
            return (
                ArrowBuffer(),
                _make_py_error("TypeError", "Failed to call __arrow_c_array__()"),
            )

    # 3. Reject str/bytes/dict or scalar non-iterables
    if (
        cpython.PyObject_HasAttrString(py_val._obj_ptr, "encode") != 0
        or cpython.PyObject_HasAttrString(py_val._obj_ptr, "decode") != 0
        or cpython.PyObject_HasAttrString(py_val._obj_ptr, "keys") != 0
    ):
        return (
            ArrowBuffer(),
            _make_py_error(
                "TypeError",
                "Expected an ArrowArray, __arrow_c_array__ provider, or 1D numeric sequence",
            ),
        )

    # 4. PEP 3118 / PEP 688 Buffer Protocol (NumPy, memoryview, array.array, etc.)
    if has_buffer_protocol(py_val):
        return _unbox_from_buffer(py_val, expected_kind)

    # 5. DLPack Protocol (`__dlpack__`)
    if cpython.PyObject_HasAttrString(py_val._obj_ptr, "__dlpack__") != 0:
        return _unbox_from_dlpack(py_val, expected_kind)

    var iter_ptr = cpython.PyObject_GetIter(py_val._obj_ptr)
    if not iter_ptr:
        cpython.PyErr_Clear()
        return (
            ArrowBuffer(),
            _make_py_error(
                "TypeError",
                "Expected an ArrowArray, __arrow_c_array__ provider, or 1D numeric sequence",
            ),
        )
    var iter_obj = PythonObject(from_owned=iter_ptr)
    var cap_hint = Int(cpython.PyObject_Length(py_val._obj_ptr))
    if cap_hint < 0:
        cpython.PyErr_Clear()
        cap_hint = 0

    if expected_kind == NATIVE_KIND_ARROW_INT64:
        var ints = List[Int64](capacity=cap_hint)
        while True:
            var item_ptr = cpython.PyIter_Next(iter_obj._obj_ptr)
            if not item_ptr:
                if cpython.PyErr_Occurred():
                    var exc_ptr = cpython.PyErr_GetRaisedException()
                    return (ArrowBuffer(), PythonObject(from_owned=exc_ptr))
                break
            var item_obj = PythonObject(from_owned=item_ptr)
            if (
                _py_bool_check(item_obj._obj_ptr)
                or not _py_long_check(item_obj._obj_ptr)
            ):
                return (
                    ArrowBuffer(),
                    _make_py_error(
                        "TypeError",
                        "NativeStage (arrow_int64) expected int elements",
                    ),
                )
            var v = cpython.PyLong_AsSsize_t(item_obj._obj_ptr)
            if v == Py_ssize_t(-1) and cpython.PyErr_Occurred():
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return (ArrowBuffer(), PythonObject(from_owned=exc_ptr))
            ints.append(Int64(v))
        return (ArrowBuffer(ints=ints^), None)

    if expected_kind == NATIVE_KIND_ARROW_FLOAT64:
        var flts = List[Float64](capacity=cap_hint)
        while True:
            var item_ptr = cpython.PyIter_Next(iter_obj._obj_ptr)
            if not item_ptr:
                if cpython.PyErr_Occurred():
                    var exc_ptr = cpython.PyErr_GetRaisedException()
                    return (ArrowBuffer(), PythonObject(from_owned=exc_ptr))
                break
            var item_obj = PythonObject(from_owned=item_ptr)
            if _py_bool_check(item_obj._obj_ptr) or (
                not _py_float_check(item_obj._obj_ptr)
                and not _py_long_check(item_obj._obj_ptr)
            ):
                return (
                    ArrowBuffer(),
                    _make_py_error(
                        "TypeError",
                        "NativeStage (arrow_float64) expected float or int elements",
                    ),
                )
            var d = cpython.PyFloat_AsDouble(item_obj._obj_ptr)
            if d == -1.0 and cpython.PyErr_Occurred():
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return (ArrowBuffer(), PythonObject(from_owned=exc_ptr))
            flts.append(Float64(d))
        return (ArrowBuffer(floats=flts^), None)

    # expected_kind < 0 ("auto" dtype inference: int64 if all elements are int, float64 if any float)
    var ints_auto = List[Int64](capacity=cap_hint)
    var flts_auto = List[Float64]()
    var seen_float = False
    while True:
        var item_ptr = cpython.PyIter_Next(iter_obj._obj_ptr)
        if not item_ptr:
            if cpython.PyErr_Occurred():
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return (ArrowBuffer(), PythonObject(from_owned=exc_ptr))
            break
        var item_obj = PythonObject(from_owned=item_ptr)
        if _py_bool_check(item_obj._obj_ptr):
            return (
                ArrowBuffer(),
                _make_py_error(
                    "TypeError",
                    "ArrowArray expected int or float elements, not bool",
                ),
            )
        if not seen_float and _py_long_check(item_obj._obj_ptr):
            var v = cpython.PyLong_AsSsize_t(item_obj._obj_ptr)
            if v == Py_ssize_t(-1) and cpython.PyErr_Occurred():
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return (ArrowBuffer(), PythonObject(from_owned=exc_ptr))
            ints_auto.append(Int64(v))
        elif (
            _py_float_check(item_obj._obj_ptr)
            or _py_long_check(item_obj._obj_ptr)
        ):
            if not seen_float:
                seen_float = True
                flts_auto = List[Float64](capacity= max(cap_hint, len(ints_auto) + 1))
                for prev_i in ints_auto:
                    flts_auto.append(Float64(prev_i))
                ints_auto.clear()
            var d = cpython.PyFloat_AsDouble(item_obj._obj_ptr)
            if d == -1.0 and cpython.PyErr_Occurred():
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return (ArrowBuffer(), PythonObject(from_owned=exc_ptr))
            flts_auto.append(Float64(d))
        else:
            return (
                ArrowBuffer(),
                _make_py_error(
                    "TypeError",
                    "ArrowArray expected int or float elements",
                ),
            )

    if seen_float or len(ints_auto) == 0:
        return (ArrowBuffer(floats=flts_auto^), None)
    return (ArrowBuffer(ints=ints_auto^), None)


def _box_from_arrow(var buf: ArrowBuffer) -> _CallResult:
    """Wrap an `ArrowBuffer` into `mostra.ArrowArray` (or `mojo_mostra.ArrowBuffer`) while holding the GIL."""
    try:
        var py_buf = _dual_alloc_mojo_obj[ArrowBuffer, _TYPE_ID_ARROW_BUFFER](
            buf^
        )
        var cache = _CAPI_CACHE.get_or_create_ptr()
        if Bool(cache[].arrow_wrapper_fn):
            var wrapper = PythonObject(from_borrowed=cache[].arrow_wrapper_fn)
            return _invoke_py_callable(wrapper, py_buf)
        return _CallResult(py_buf^)
    except e:
        return _CallResult(error=_make_py_error("RuntimeError", String(e)))


def _eval_arrow_ops[
    ops_orig: ImmOrigin
](
    ops_base: Pointer[_NativeOp, ops_orig],
    op_start: Int,
    op_len: Int,
    input: ArrowBuffer,
) -> _ArrowEvalResult:
    """Evaluate a single Arrow stage or fused chain of Arrow stages completely GIL-free."""
    var valid_status = _validate_native_chain_kinds(ops_base, op_start, op_len)
    if valid_status != 0:
        return _ArrowEvalResult(ArrowBuffer(), valid_status)
    if op_len <= 0:
        return _ArrowEvalResult(input.copy(), 0)

    var ops_imm = ops_base.unsafe_origin_cast[ImmUntrackedOrigin]()
    var has_gpu_accel = False
    var gpu_flt_fn: _GpuFloatChainFn = _dummy_gpu_float_chain
    var gpu_int_fn: _GpuIntLinearFn = _dummy_gpu_int_linear
    var has_gpu_dlpack = False
    var gpu_dlpack_fn: _GpuDlpackChainFn = _dummy_gpu_dlpack_chain
    try:
        var cache = _CAPI_CACHE.get_or_create_ptr()
        has_gpu_accel = cache[].has_gpu_backend
        gpu_flt_fn = cache[].gpu_float_chain_fn
        gpu_int_fn = cache[].gpu_int_linear_fn
        has_gpu_dlpack = cache[].has_gpu_dlpack_fn
        gpu_dlpack_fn = cache[].gpu_dlpack_chain_fn
    except:
        pass

    var use_owned = False
    var cur_owned = ArrowBuffer()
    var end_idx = op_start + op_len
    var idx = op_start

    # Fast check for pure CPU built-in Arrow chains on host-resident inputs
    if (
        not input.is_device
        and not has_gpu_accel
        and eval_arrow_ops_simd_supported(ops_imm, op_start, end_idx)
    ):
        var op0 = ops_imm[unsafe_offset=op_start]
        if op0.op_kind == _OP_ARROW_INT_LINEAR:
            if input.kind != NATIVE_KIND_ARROW_INT64:
                return _ArrowEvalResult(ArrowBuffer(), -2)
            var int_end = op_start + 1
            while (
                int_end < end_idx
                and ops_imm[unsafe_offset=int_end].op_kind == _OP_ARROW_INT_LINEAR
            ):
                int_end += 1
            var st: Int32 = 0
            var out_ints = eval_arrow_int_chain_simd(
                ops_imm,
                op_start,
                int_end,
                input.int_data.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmUntrackedOrigin](),
                len(input.int_data),
                Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin](),
            )
            if st != 0:
                return _ArrowEvalResult(ArrowBuffer(), st)
            if int_end == end_idx:
                return _ArrowEvalResult(ArrowBuffer(ints=out_ints^), 0)
            var out_flts = eval_arrow_int_to_float_chain_simd(
                ops_imm,
                int_end,
                end_idx,
                out_ints.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmUntrackedOrigin](),
                len(out_ints),
            )
            keep(out_ints)
            return _ArrowEvalResult(ArrowBuffer(floats=out_flts^), 0)
        else:
            if input.kind == NATIVE_KIND_ARROW_INT64:
                var out_flts = eval_arrow_int_to_float_chain_simd(
                    ops_imm,
                    op_start,
                    end_idx,
                    input.int_data.unsafe_ptr()
                    .as_imm()
                    .unsafe_origin_cast[ImmUntrackedOrigin](),
                    len(input.int_data),
                )
                return _ArrowEvalResult(ArrowBuffer(floats=out_flts^), 0)
            var out_flts = eval_arrow_float_chain_simd(
                ops_imm,
                op_start,
                end_idx,
                input.float_data.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmUntrackedOrigin](),
                len(input.float_data),
            )
            return _ArrowEvalResult(ArrowBuffer(floats=out_flts^), 0)

    while idx < end_idx:
        var op = ops_imm[unsafe_offset=idx]
        var expected_k = op.input_kind()
        if not _is_arrow_kind(expected_k):
            return _ArrowEvalResult(ArrowBuffer(), -2)

        var cur_kind = cur_owned.kind if use_owned else input.kind
        var cur_is_dev = cur_owned.is_device if use_owned else input.is_device

        if cur_kind != expected_k:
            if (
                cur_kind == NATIVE_KIND_ARROW_INT64
                and expected_k == NATIVE_KIND_ARROW_FLOAT64
            ):
                var can_fuse_widen = (
                    not cur_is_dev
                    and (
                        op.op_kind == _OP_ARROW_FLOAT_LINEAR
                        or op.op_kind == _OP_ARROW_FLOAT_POLY
                    )
                    and not (has_gpu_accel and op.uses_gpu())
                )
                if not can_fuse_widen:
                    if not use_owned:
                        cur_owned = input.copy()
                        use_owned = True
                    cur_owned.widen_to_float64()
                    cur_kind = cur_owned.kind
                    cur_is_dev = cur_owned.is_device
            else:
                return _ArrowEvalResult(ArrowBuffer(), -2)

        # Device-resident DLPack GPU fast-path (zero host staging)
        if cur_is_dev and has_gpu_accel and has_gpu_dlpack:
            var dev_ptr_addr = (
                cur_owned.dev_ptr_addr if use_owned else input.dev_ptr_addr
            )
            var dev_len = (
                cur_owned.dev_length if use_owned else input.dev_length
            )
            var dev_type = (
                cur_owned.dl_device_type if use_owned else input.dl_device_type
            )
            var dev_id = (
                cur_owned.dl_device_id if use_owned else input.dl_device_id
            )
            var dev_bits = (
                cur_owned.dev_dtype_bits if use_owned else input.dev_dtype_bits
            )
            if op.is_builtin_gpu_float():
                var run_end = idx + 1
                while (
                    run_end < end_idx
                    and ops_imm[unsafe_offset=run_end].is_builtin_gpu_float()
                ):
                    run_end += 1
                if dev_len == 0:
                    if not use_owned:
                        cur_owned = input.copy()
                        use_owned = True
                    idx = run_end
                    continue
                var out_desc = _GpuDeviceBufferDesc()
                var dlp_st = gpu_dlpack_fn(
                    ops_imm,
                    idx,
                    run_end,
                    dev_ptr_addr,
                    dev_len,
                    dev_type,
                    dev_id,
                    dev_bits,
                    False,
                    Pointer(to=out_desc).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ](),
                )
                if dlp_st == 0:
                    cur_owned = ArrowBuffer(
                        kind=NATIVE_KIND_ARROW_FLOAT64,
                        device_type=out_desc.device_type,
                        device_id=out_desc.device_id,
                        dev_ptr_addr=out_desc.dev_ptr_addr,
                        dev_length=out_desc.length,
                        dev_dtype_bits=out_desc.dtype_bits,
                        dev_owner_ctx=out_desc.owner_ctx,
                        dev_retain_fn=out_desc.retain_fn,
                        dev_release_fn=out_desc.release_fn,
                        dev_copy_to_host_fn=out_desc.copy_to_host_fn,
                    )
                    use_owned = True
                    idx = run_end
                    continue
                elif dlp_st != -1:
                    return _ArrowEvalResult(ArrowBuffer(), dlp_st)

            if op.op_kind == _OP_ARROW_INT_LINEAR and op.uses_gpu():
                if dev_len == 0:
                    if not use_owned:
                        cur_owned = input.copy()
                        use_owned = True
                    idx += 1
                    continue
                var out_desc = _GpuDeviceBufferDesc()
                var dlp_i_st = gpu_dlpack_fn(
                    ops_imm,
                    idx,
                    idx + 1,
                    dev_ptr_addr,
                    dev_len,
                    dev_type,
                    dev_id,
                    dev_bits,
                    True,
                    Pointer(to=out_desc).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ](),
                )
                if dlp_i_st == 0:
                    cur_owned = ArrowBuffer(
                        kind=NATIVE_KIND_ARROW_INT64,
                        device_type=out_desc.device_type,
                        device_id=out_desc.device_id,
                        dev_ptr_addr=out_desc.dev_ptr_addr,
                        dev_length=out_desc.length,
                        dev_dtype_bits=out_desc.dtype_bits,
                        dev_owner_ctx=out_desc.owner_ctx,
                        dev_retain_fn=out_desc.retain_fn,
                        dev_release_fn=out_desc.release_fn,
                        dev_copy_to_host_fn=out_desc.copy_to_host_fn,
                    )
                    use_owned = True
                    idx += 1
                    continue
                elif dlp_i_st != -1:
                    return _ArrowEvalResult(ArrowBuffer(), dlp_i_st)

        # Ensure host residency before host GPU staging or CPU execution
        if cur_is_dev:
            if not use_owned:
                cur_owned = input.copy()
                use_owned = True
            if cur_owned.ensure_host() != 0:
                return _ArrowEvalResult(ArrowBuffer(), -1)

        # Check for a contiguous run of built-in GPU stages when MAX GPU backend is active
        if has_gpu_accel:
            if op.is_builtin_gpu_float():
                var run_end = idx + 1
                while (
                    run_end < end_idx
                    and ops_imm[unsafe_offset=run_end].is_builtin_gpu_float()
                ):
                    run_end += 1
                var n_flt = (
                    len(cur_owned.float_data) if use_owned else len(
                        input.float_data
                    )
                )
                if n_flt > 0:
                    if not use_owned:
                        cur_owned = input.copy()
                        use_owned = True
                    var flt_ptr = Pointer(
                        to=cur_owned.float_data
                    ).unsafe_origin_cast[MutUntrackedOrigin]()
                    var gpu_st = gpu_flt_fn(
                        ops_imm,
                        idx,
                        run_end,
                        flt_ptr,
                    )
                    if gpu_st == 0:
                        idx = run_end
                        continue
                    elif gpu_st != -1:
                        return _ArrowEvalResult(ArrowBuffer(), gpu_st)

            if op.op_kind == _OP_ARROW_INT_LINEAR and op.uses_gpu():
                if not use_owned:
                    cur_owned = input.copy()
                    use_owned = True
                var int_ptr = Pointer(
                    to=cur_owned.int_data
                ).unsafe_origin_cast[MutUntrackedOrigin]()
                var gpu_i_st = gpu_int_fn(op.i_p0, op.i_p1, int_ptr)
                if gpu_i_st == 0:
                    idx += 1
                    continue
                elif gpu_i_st != -1:
                    return _ArrowEvalResult(ArrowBuffer(), gpu_i_st)

        # Single-pass tile-fused SIMD CPU built-in Arrow chains (zero upfront copy)
        if op.op_kind == _OP_ARROW_INT_LINEAR:
            var run_end = idx + 1
            while run_end < end_idx:
                var nxt = ops_imm[unsafe_offset=run_end]
                if nxt.op_kind != _OP_ARROW_INT_LINEAR or (
                    has_gpu_accel and nxt.uses_gpu()
                ):
                    break
                run_end += 1
            var n = (
                len(cur_owned.int_data) if use_owned else len(input.int_data)
            )
            var in_p = (
                cur_owned.int_data.unsafe_ptr() if use_owned else input.int_data.unsafe_ptr()
            ).as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
            var st: Int32 = 0
            var out_ints = eval_arrow_int_chain_simd(
                ops_imm,
                idx,
                run_end,
                in_p,
                n,
                Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin](),
            )
            keep(cur_owned)
            if st != 0:
                return _ArrowEvalResult(ArrowBuffer(), st)
            cur_owned = ArrowBuffer(ints=out_ints^)
            use_owned = True
            idx = run_end
            continue

        if (
            op.op_kind == _OP_ARROW_FLOAT_LINEAR
            or op.op_kind == _OP_ARROW_FLOAT_POLY
        ):
            var run_end = idx + 1
            while run_end < end_idx:
                var nxt = ops_imm[unsafe_offset=run_end]
                if (
                    nxt.op_kind != _OP_ARROW_FLOAT_LINEAR
                    and nxt.op_kind != _OP_ARROW_FLOAT_POLY
                ) or (has_gpu_accel and nxt.uses_gpu()):
                    break
                run_end += 1
            var out_flts: List[Float64]
            if cur_kind == NATIVE_KIND_ARROW_INT64:
                var n = (
                    len(cur_owned.int_data) if use_owned else len(
                        input.int_data
                    )
                )
                var in_p = (
                    cur_owned.int_data.unsafe_ptr() if use_owned else input.int_data.unsafe_ptr()
                ).as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
                out_flts = eval_arrow_int_to_float_chain_simd(
                    ops_imm, idx, run_end, in_p, n
                )
            else:
                var n = (
                    len(cur_owned.float_data) if use_owned else len(
                        input.float_data
                    )
                )
                var in_p = (
                    cur_owned.float_data.unsafe_ptr() if use_owned else input.float_data.unsafe_ptr()
                ).as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
                out_flts = eval_arrow_float_chain_simd(
                    ops_imm, idx, run_end, in_p, n
                )
            keep(cur_owned)
            cur_owned = ArrowBuffer(floats=out_flts^)
            use_owned = True
            idx = run_end
            continue

        # External C-ABI PyCapsule Arrow stage
        if op.fn_addr == 0:
            return _ArrowEvalResult(ArrowBuffer(), -1)
        var raw_fn = OpaquePointer[MutUntrackedOrigin](
            unsafe_from_address=op.fn_addr
        )
        var ctx_opt: Optional[OpaquePointer[MutUntrackedOrigin]] = None
        if op.ctx_addr != 0:
            ctx_opt = OpaquePointer[MutUntrackedOrigin](
                unsafe_from_address=op.ctx_addr
            )

        if op.desc_kind == NATIVE_KIND_ARROW_FLOAT64:
            var n = (
                len(cur_owned.float_data) if use_owned else len(
                    input.float_data
                )
            )
            var out_flts = List[Float64](unsafe_uninit_length=n)
            var in_p = (
                cur_owned.float_data.unsafe_ptr() if use_owned else input.float_data.unsafe_ptr()
            ).as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
            var out_p = out_flts.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var arrow_flt_fn = Pointer(to=raw_fn).unsafe_bitcast[
                NativeArrowFloatFn
            ]()[]
            var st = arrow_flt_fn(in_p, out_p, Int64(n), ctx_opt)
            keep(cur_owned)
            if st != 0:
                return _ArrowEvalResult(ArrowBuffer(), st)
            cur_owned = ArrowBuffer(floats=out_flts^)
            use_owned = True
            idx += 1
            continue

        if op.desc_kind == NATIVE_KIND_ARROW_INT64:
            var n = (
                len(cur_owned.int_data) if use_owned else len(input.int_data)
            )
            var out_ints = List[Int64](unsafe_uninit_length=n)
            var in_p = (
                cur_owned.int_data.unsafe_ptr() if use_owned else input.int_data.unsafe_ptr()
            ).as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
            var out_p = out_ints.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var arrow_int_fn = Pointer(to=raw_fn).unsafe_bitcast[
                NativeArrowIntFn
            ]()[]
            var st = arrow_int_fn(in_p, out_p, Int64(n), ctx_opt)
            keep(cur_owned)
            if st != 0:
                return _ArrowEvalResult(ArrowBuffer(), st)
            cur_owned = ArrowBuffer(ints=out_ints^)
            use_owned = True
            idx += 1
            continue

        return _ArrowEvalResult(ArrowBuffer(), -2)

    if use_owned:
        return _ArrowEvalResult(cur_owned^, 0)
    return _ArrowEvalResult(input.copy(), 0)


def _materialize_borrowed_arrow_buffer(
    ops_imm: Pointer[_NativeOp, ImmUntrackedOrigin],
    raw_addr: Int,
    n: Int,
    dk: Int32,
) -> ArrowBuffer:
    if n <= 0:
        if dk == BUF_DTYPE_INT64:
            return ArrowBuffer(ints=List[Int64]())
        return ArrowBuffer(floats=List[Float64]())
    var raw = OpaquePointer[ImmUntrackedOrigin](unsafe_from_address=raw_addr)
    if dk == BUF_DTYPE_INT64:
        return ArrowBuffer(ints=copy_i64_from_ptr(raw.unsafe_bitcast[Int64](), n))
    if dk == BUF_DTYPE_FLOAT32:
        return ArrowBuffer(
            floats=eval_arrow_f32_to_float_chain_simd(
                ops_imm, 0, 0, raw.unsafe_bitcast[Float32](), n
            )
        )
    return ArrowBuffer(floats=copy_f64_from_ptr(raw.unsafe_bitcast[Float64](), n))


def _eval_arrow_ops_borrowed_raw[
    ops_orig: ImmOrigin
](
    ops_base: Pointer[_NativeOp, ops_orig],
    op_start: Int,
    op_len: Int,
    raw_addr: Int,
    n: Int,
    dk: Int32,
) -> _ArrowEvalResult:
    """Evaluate an Arrow op chain directly on a borrowed contiguous buffer pointer."""
    var valid_status = _validate_native_chain_kinds(ops_base, op_start, op_len)
    if valid_status != 0:
        return _ArrowEvalResult(ArrowBuffer(), valid_status)
    var ops_imm = ops_base.unsafe_origin_cast[ImmUntrackedOrigin]()
    if op_len <= 0:
        return _ArrowEvalResult(
            _materialize_borrowed_arrow_buffer(ops_imm, raw_addr, n, dk), 0
        )

    var end_idx = op_start + op_len
    var op0 = ops_imm[unsafe_offset=op_start]
    var expected_k = op0.input_kind()
    if not _is_arrow_kind(expected_k):
        return _ArrowEvalResult(ArrowBuffer(), -2)
    if (
        dk == BUF_DTYPE_FLOAT64 or dk == BUF_DTYPE_FLOAT32
    ) and expected_k != NATIVE_KIND_ARROW_FLOAT64:
        return _ArrowEvalResult(ArrowBuffer(), -2)

    if n <= 0:
        var last_k = ops_imm[unsafe_offset=end_idx - 1].input_kind()
        if dk == BUF_DTYPE_INT64 and last_k == NATIVE_KIND_ARROW_INT64:
            return _ArrowEvalResult(ArrowBuffer(ints=List[Int64]()), 0)
        return _ArrowEvalResult(ArrowBuffer(floats=List[Float64]()), 0)

    var has_gpu_accel = False
    try:
        has_gpu_accel = _CAPI_CACHE.get_or_create_ptr()[].has_gpu_backend
    except:
        pass

    var raw = OpaquePointer[ImmUntrackedOrigin](unsafe_from_address=raw_addr)

    if not (has_gpu_accel and op0.uses_gpu()):
        if op0.op_kind == _OP_ARROW_INT_LINEAR:
            var run_end = op_start + 1
            while run_end < end_idx:
                var nxt = ops_imm[unsafe_offset=run_end]
                if nxt.op_kind != _OP_ARROW_INT_LINEAR or (
                    has_gpu_accel and nxt.uses_gpu()
                ):
                    break
                run_end += 1
            var st: Int32 = 0
            var out_ints = eval_arrow_int_chain_simd(
                ops_imm,
                op_start,
                run_end,
                raw.unsafe_bitcast[Int64](),
                n,
                Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin](),
            )
            if st != 0:
                return _ArrowEvalResult(ArrowBuffer(), st)
            var out_buf = ArrowBuffer(ints=out_ints^)
            if run_end == end_idx:
                return _ArrowEvalResult(out_buf^, 0)
            return _eval_arrow_ops(
                ops_imm, run_end, end_idx - run_end, out_buf
            )

        if (
            op0.op_kind == _OP_ARROW_FLOAT_LINEAR
            or op0.op_kind == _OP_ARROW_FLOAT_POLY
        ):
            var run_end = op_start + 1
            while run_end < end_idx:
                var nxt = ops_imm[unsafe_offset=run_end]
                if (
                    nxt.op_kind != _OP_ARROW_FLOAT_LINEAR
                    and nxt.op_kind != _OP_ARROW_FLOAT_POLY
                ) or (has_gpu_accel and nxt.uses_gpu()):
                    break
                run_end += 1
            var out_flts: List[Float64]
            if dk == BUF_DTYPE_FLOAT64:
                out_flts = eval_arrow_float_chain_simd(
                    ops_imm,
                    op_start,
                    run_end,
                    raw.unsafe_bitcast[Float64](),
                    n,
                )
            elif dk == BUF_DTYPE_FLOAT32:
                out_flts = eval_arrow_f32_to_float_chain_simd(
                    ops_imm,
                    op_start,
                    run_end,
                    raw.unsafe_bitcast[Float32](),
                    n,
                )
            else:
                out_flts = eval_arrow_int_to_float_chain_simd(
                    ops_imm,
                    op_start,
                    run_end,
                    raw.unsafe_bitcast[Int64](),
                    n,
                )
            var out_buf = ArrowBuffer(floats=out_flts^)
            if run_end == end_idx:
                return _ArrowEvalResult(out_buf^, 0)
            return _eval_arrow_ops(
                ops_imm, run_end, end_idx - run_end, out_buf
            )

        if op0.op_kind == _OP_CAPSULE:
            if op0.fn_addr == 0:
                return _ArrowEvalResult(ArrowBuffer(), -1)
            var raw_fn = OpaquePointer[MutUntrackedOrigin](
                unsafe_from_address=op0.fn_addr
            )
            var ctx_opt: Optional[OpaquePointer[MutUntrackedOrigin]] = None
            if op0.ctx_addr != 0:
                ctx_opt = OpaquePointer[MutUntrackedOrigin](
                    unsafe_from_address=op0.ctx_addr
                )
            if (
                dk == BUF_DTYPE_FLOAT64
                and op0.desc_kind == NATIVE_KIND_ARROW_FLOAT64
            ):
                var out_flts = List[Float64](unsafe_uninit_length=n)
                var out_p = out_flts.unsafe_ptr().unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
                var arrow_flt_fn = Pointer(to=raw_fn).unsafe_bitcast[
                    NativeArrowFloatFn
                ]()[]
                var st = arrow_flt_fn(
                    raw.unsafe_bitcast[Float64](), out_p, Int64(n), ctx_opt
                )
                if st != 0:
                    return _ArrowEvalResult(ArrowBuffer(), st)
                var out_buf = ArrowBuffer(floats=out_flts^)
                if op_len == 1:
                    return _ArrowEvalResult(out_buf^, 0)
                return _eval_arrow_ops(
                    ops_imm, op_start + 1, op_len - 1, out_buf
                )
            if (
                dk == BUF_DTYPE_INT64
                and op0.desc_kind == NATIVE_KIND_ARROW_INT64
            ):
                var out_ints = List[Int64](unsafe_uninit_length=n)
                var out_p = out_ints.unsafe_ptr().unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
                var arrow_int_fn = Pointer(to=raw_fn).unsafe_bitcast[
                    NativeArrowIntFn
                ]()[]
                var st = arrow_int_fn(
                    raw.unsafe_bitcast[Int64](), out_p, Int64(n), ctx_opt
                )
                if st != 0:
                    return _ArrowEvalResult(ArrowBuffer(), st)
                var out_buf = ArrowBuffer(ints=out_ints^)
                if op_len == 1:
                    return _ArrowEvalResult(out_buf^, 0)
                return _eval_arrow_ops(
                    ops_imm, op_start + 1, op_len - 1, out_buf
                )

    var mat_buf = _materialize_borrowed_arrow_buffer(ops_imm, raw_addr, n, dk)
    return _eval_arrow_ops(ops_imm, op_start, op_len, mat_buf)


def _eval_arrow_py_input[
    ops_orig: ImmOrigin
](
    ops_base: Pointer[_NativeOp, ops_orig],
    op_start: Int,
    op_len: Int,
    msg: PythonObject,
) -> _CallResult:
    """Evaluate an Arrow op chain on a Python input with zero-copy borrowing when possible."""
    var valid_st = _validate_native_chain_kinds(ops_base, op_start, op_len)
    if valid_st != 0:
        return _CallResult(error=_native_status_to_error(valid_st))
    if op_len <= 0:
        return _CallResult(msg)

    var expected_k = ops_base[unsafe_offset=op_start].input_kind()

    # 1. Direct ArrowBuffer or ArrowArray._buffer (zero copy)
    if case .some(ab_ptr) = _dual_try_downcast[
        ArrowBuffer, _TYPE_ID_ARROW_BUFFER
    ](msg):
        if (
            expected_k == NATIVE_KIND_ARROW_INT64
            and ab_ptr[].kind != NATIVE_KIND_ARROW_INT64
        ):
            return _CallResult(
                error=_make_py_error(
                    "TypeError",
                    "NativeStage (arrow_int64) expected an integer Arrow array or sequence",
                )
            )
        var arr_res: _ArrowEvalResult
        with _ConditionalGILReleased(Python()):
            arr_res = _eval_arrow_ops(ops_base, op_start, op_len, ab_ptr[])
        keep(msg)
        if arr_res.status != 0:
            return _CallResult(
                error=_native_status_to_error(arr_res.status)
            )
        return _box_from_arrow(arr_res^.take_buffer())

    ref cpython = Python().cpython()
    if cpython.PyObject_HasAttrString(msg._obj_ptr, "_buffer") != 0:
        try:
            var inner_obj = msg._buffer
            if case .some(ab_ptr) = _dual_try_downcast[
                ArrowBuffer, _TYPE_ID_ARROW_BUFFER
            ](inner_obj):
                if (
                    expected_k == NATIVE_KIND_ARROW_INT64
                    and ab_ptr[].kind != NATIVE_KIND_ARROW_INT64
                ):
                    return _CallResult(
                        error=_make_py_error(
                            "TypeError",
                            "NativeStage (arrow_int64) expected an integer Arrow array or sequence",
                        )
                    )
                var arr_res: _ArrowEvalResult
                with _ConditionalGILReleased(Python()):
                    arr_res = _eval_arrow_ops(
                        ops_base, op_start, op_len, ab_ptr[]
                    )
                keep(inner_obj)
                keep(msg)
                if arr_res.status != 0:
                    return _CallResult(
                        error=_native_status_to_error(arr_res.status)
                    )
                return _box_from_arrow(arr_res^.take_buffer())
        except:
            cpython.PyErr_Clear()

    # 2. Apache Arrow PyCapsule Interface (`__arrow_c_array__`)
    if cpython.PyObject_HasAttrString(msg._obj_ptr, "__arrow_c_array__") != 0:
        var unboxed_arrow = _unbox_for_arrow(msg, expected_k)
        if case .some(exc) = unboxed_arrow[1]:
            return _CallResult(error=exc)
        var arr_res: _ArrowEvalResult
        with _ConditionalGILReleased(Python()):
            arr_res = _eval_arrow_ops(
                ops_base, op_start, op_len, unboxed_arrow[0]
            )
        keep(unboxed_arrow)
        if arr_res.status != 0:
            return _CallResult(error=_native_status_to_error(arr_res.status))
        return _box_from_arrow(arr_res^.take_buffer())

    # 3. Reject str/bytes/dict before buffer protocol check
    if (
        cpython.PyObject_HasAttrString(msg._obj_ptr, "encode") != 0
        or cpython.PyObject_HasAttrString(msg._obj_ptr, "decode") != 0
        or cpython.PyObject_HasAttrString(msg._obj_ptr, "keys") != 0
    ):
        return _CallResult(
            error=_make_py_error(
                "TypeError",
                "Expected an ArrowArray, __arrow_c_array__ provider, or 1D numeric sequence",
            )
        )

    # 4. PEP 3118 / PEP 688 Buffer Protocol (borrowed zero-copy across GILReleased)
    if has_buffer_protocol(msg):
        var view = _PyBufferView()
        var acq_res = view.acquire(msg)
        if case .some(exc) = acq_res[1]:
            view.release()
            return _CallResult(error=exc)
        if acq_res[0]:
            var dk = view.dtype_kind()
            if expected_k == NATIVE_KIND_ARROW_INT64 and dk != BUF_DTYPE_INT64:
                view.release()
                return _CallResult(
                    error=_make_py_error(
                        "TypeError",
                        "NativeStage (arrow_int64) expected an int64 buffer or sequence",
                    )
                )
            var n = view.length()
            var raw_addr = 0
            if n > 0:
                if dk == BUF_DTYPE_FLOAT64:
                    raw_addr = Int(view.as_float64_ptr().value())
                elif dk == BUF_DTYPE_FLOAT32:
                    raw_addr = Int(view.as_float32_ptr().value())
                else:
                    raw_addr = Int(view.as_int64_ptr().value())
            var arr_res: _ArrowEvalResult
            with _ConditionalGILReleased(Python()):
                arr_res = _eval_arrow_ops_borrowed_raw(
                    ops_base, op_start, op_len, raw_addr, n, dk
                )
            view.release()
            keep(msg)
            if arr_res.status != 0:
                return _CallResult(
                    error=_native_status_to_error(arr_res.status)
                )
            return _box_from_arrow(arr_res^.take_buffer())

    # 5. DLPack Protocol (`__dlpack__`, borrowed zero-copy for CPU or device-resident GPU)
    if cpython.PyObject_HasAttrString(msg._obj_ptr, "__dlpack__") != 0:
        var cap: PythonObject
        try:
            cap = msg.__dlpack__()
        except:
            if cpython.PyErr_Occurred():
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return _CallResult(error=PythonObject(from_owned=exc_ptr))
            return _CallResult(
                error=_make_py_error("TypeError", "Failed to call __dlpack__()")
            )
        var dl = _DLPackConsumer()
        if case .some(exc) = dl.consume_capsule(cap):
            return _CallResult(error=exc)
        var dk = dl.dtype_kind()
        var is_src_int = dk == BUF_DTYPE_INT64 or dk == BUF_DTYPE_INT32
        if expected_k == NATIVE_KIND_ARROW_INT64 and not is_src_int:
            dl.release()
            return _CallResult(
                error=_make_py_error(
                    "TypeError",
                    "NativeStage (arrow_int64) expected an integer DLPack tensor",
                )
            )
        if dl.is_cpu_accessible() and dk != BUF_DTYPE_INT32:
            var n = dl.length()
            var raw_addr = dl.data_addr()
            var arr_res: _ArrowEvalResult
            with _ConditionalGILReleased(Python()):
                arr_res = _eval_arrow_ops_borrowed_raw(
                    ops_base, op_start, op_len, raw_addr, n, dk
                )
            dl.release()
            if arr_res.status != 0:
                return _CallResult(
                    error=_native_status_to_error(arr_res.status)
                )
            return _box_from_arrow(arr_res^.take_buffer())

        # Non-CPU device tensor (zero-copy device residency) or CPU int32 widening
        if not dl.is_cpu_accessible():
            var dev_t = dl.device_type()
            var dev_id = dl.device_id()
            var has_gpu_accel = False
            var copy_to_host_fn: Optional[_DevCopyToHostFn] = None
            try:
                var cache = _CAPI_CACHE.get_or_create_ptr()
                has_gpu_accel = cache[].has_gpu_backend
                copy_to_host_fn = cache[].gpu_copy_to_host_fn
            except:
                pass
            var supported_dev = (
                dev_t == kDLCUDA or dev_t == kDLMetal or dev_t == kDLROCM
            )
            if not has_gpu_accel or not supported_dev:
                dl.release()
                return _CallResult(
                    error=_make_py_error(
                        "ValueError",
                        String(
                            "Unsupported non-CPU DLPack device_type=",
                            Int(dev_t),
                            " (CPU devices 1, 3, 13 supported)",
                        ),
                    )
                )
            var out_is_int = expected_k == NATIVE_KIND_ARROW_INT64
            var bits: UInt8 = 64
            if out_is_int:
                if dk != BUF_DTYPE_INT64:
                    dl.release()
                    return _CallResult(
                        error=_make_py_error(
                            "TypeError",
                            "Device-resident DLPack arrow_int64 requires int64 tensor",
                        )
                    )
            else:
                if dk == BUF_DTYPE_FLOAT32:
                    bits = 32
                elif dk == BUF_DTYPE_FLOAT64:
                    bits = 64
                else:
                    dl.release()
                    return _CallResult(
                        error=_make_py_error(
                            "TypeError",
                            "Device-resident DLPack float tensor must be float32 or float64",
                        )
                    )
            var n = dl.length()
            var dev_buf: ArrowBuffer
            if n == 0:
                dl.release()
                dev_buf = ArrowBuffer(
                    kind=expected_k,
                    device_type=dev_t,
                    device_id=dev_id,
                    dev_ptr_addr=0,
                    dev_length=0,
                    dev_dtype_bits=bits,
                    dev_owner_ctx=None,
                    dev_retain_fn=None,
                    dev_release_fn=None,
                    dev_copy_to_host_fn=copy_to_host_fn,
                )
            else:
                var mp = dl._managed_ptr.value()
                dl._managed_ptr = None
                var owner_alloc = alloc(Layout[_DlpackDeviceOwner].single())
                var owner_ptr = owner_alloc^.unsafe_leak()
                owner_ptr.write(_DlpackDeviceOwner(mp))
                var owner_opaque = (
                    owner_ptr.unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                dev_buf = ArrowBuffer(
                    kind=expected_k,
                    device_type=dev_t,
                    device_id=dev_id,
                    dev_ptr_addr=dl.data_addr(),
                    dev_length=n,
                    dev_dtype_bits=bits,
                    dev_owner_ctx=Optional[OpaquePointer[MutUntrackedOrigin]](
                        owner_opaque
                    ),
                    dev_retain_fn=Optional[_DevRetainFn](_dlpack_dev_retain),
                    dev_release_fn=Optional[_DevReleaseFn](_dlpack_dev_release),
                    dev_copy_to_host_fn=copy_to_host_fn,
                )
            var arr_res: _ArrowEvalResult
            with _ConditionalGILReleased(Python()):
                arr_res = _eval_arrow_ops(ops_base, op_start, op_len, dev_buf)
            keep(dev_buf)
            if arr_res.status != 0:
                return _CallResult(
                    error=_native_status_to_error(arr_res.status)
                )
            return _box_from_arrow(arr_res^.take_buffer())

        # CPU int32 DLPack widening
        var n_i32 = dl.length()
        var out_is_int32 = expected_k == NATIVE_KIND_ARROW_INT64
        var raw_i32 = OpaquePointer[ImmUntrackedOrigin](
            unsafe_from_address=dl.data_addr()
        )
        var src_i32 = raw_i32.unsafe_bitcast[Int32]()
        var widened_buf: ArrowBuffer
        if out_is_int32:
            var ints = List[Int64](unsafe_uninit_length=n_i32)
            for i in range(n_i32):
                ints[i] = Int64(src_i32[unsafe_offset=i])
            widened_buf = ArrowBuffer(ints=ints^)
        else:
            var flts = List[Float64](unsafe_uninit_length=n_i32)
            for i in range(n_i32):
                flts[i] = Float64(src_i32[unsafe_offset=i])
            widened_buf = ArrowBuffer(floats=flts^)
        dl.release()
        var arr_res: _ArrowEvalResult
        with _ConditionalGILReleased(Python()):
            arr_res = _eval_arrow_ops(ops_base, op_start, op_len, widened_buf)
        keep(widened_buf)
        if arr_res.status != 0:
            return _CallResult(error=_native_status_to_error(arr_res.status))
        return _box_from_arrow(arr_res^.take_buffer())

    # 6. Python iterable fallback
    var unboxed_arr = _unbox_for_arrow(msg, expected_k)
    if case .some(exc) = unboxed_arr[1]:
        return _CallResult(error=exc)
    var arr_res: _ArrowEvalResult
    with _ConditionalGILReleased(Python()):
        arr_res = _eval_arrow_ops(
            ops_base, op_start, op_len, unboxed_arr[0]
        )
    keep(unboxed_arr)
    if arr_res.status != 0:
        return _CallResult(error=_native_status_to_error(arr_res.status))
    return _box_from_arrow(arr_res^.take_buffer())


def _native_status_to_error(status: Int32) -> PythonObject:
    """Convert a non-zero native stage error code to a Python exception."""
    if status == _NATIVE_STATUS_OVERFLOW:
        return _make_py_error(
            "OverflowError",
            "Int64 overflow in NativeStage",
        )
    if status == -2:
        return _make_py_error(
            "TypeError",
            "Incompatible types between consecutive fused NativeStages",
        )
    if status == -1:
        return _make_py_error(
            "RuntimeError",
            "NativeStage descriptor has null function pointer",
        )
    return _make_py_error(
        "RuntimeError",
        String("NativeStage failed with status code ", status),
    )


struct NativeStage(Copyable, Movable, Writable):
    """GIL-free Mojo or C-ABI native pipeline stage runnable inside `TaskGroup`."""

    var name: String
    """Human-readable stage name for introspection and tracing."""
    var op_kind: Int32
    """Built-in kernel opcode or `0` for an external PyCapsule descriptor."""
    var descriptor: NativeStageDescriptor
    """C-ABI function descriptor when `op_kind == 0`."""
    var capsule_ref: Optional[PythonObject]
    """Strong reference keeping the backing `PyCapsule` alive."""
    var i_p0: Int64
    """First integer kernel parameter."""
    var i_p1: Int64
    """Second integer kernel parameter."""
    var f_p0: Float64
    """First float64 kernel parameter."""
    var f_p1: Float64
    """Second float64 kernel parameter."""
    var f_p2: Float64
    """Third float64 kernel parameter."""

    def __init__(
        out self,
        var name: String,
        op_kind: Int32,
        descriptor: NativeStageDescriptor,
        var capsule_ref: Optional[PythonObject],
        i_p0: Int64 = 0,
        i_p1: Int64 = 0,
        f_p0: Float64 = 0.0,
        f_p1: Float64 = 0.0,
        f_p2: Float64 = 0.0,
    ):
        """Construct a `NativeStage` descriptor.

        Args:
            name: Stage display name.
            op_kind: Kernel opcode (`0` for capsule, `1..4` for built-ins).
            descriptor: C-ABI descriptor used when `op_kind == 0`.
            capsule_ref: Optional strong reference to the owning `PyCapsule`.
            i_p0: First integer parameter.
            i_p1: Second integer parameter.
            f_p0: First float64 parameter.
            f_p1: Second float64 parameter.
            f_p2: Third float64 parameter.
        """
        self.name = name^
        self.op_kind = op_kind
        self.descriptor = descriptor.copy()
        self.capsule_ref = capsule_ref^
        self.i_p0 = i_p0
        self.i_p1 = i_p1
        self.f_p0 = f_p0
        self.f_p1 = f_p1
        self.f_p2 = f_p2

    def input_kind(self) -> Int32:
        """Return the expected native input kind tag.

        Returns:
            One of `NATIVE_KIND_INT64`, `NATIVE_KIND_FLOAT64`, `NATIVE_KIND_VALUE`,
            `NATIVE_KIND_ARROW_FLOAT64`, or `NATIVE_KIND_ARROW_INT64`.
        """
        if self.op_kind == _OP_CAPSULE:
            return self.descriptor.kind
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

    def kind_name(self) -> String:
        """Return a human-readable string for the stage's ABI kind.

        Returns:
            `"int"`, `"float"`, `"value"`, `"arrow_float64"`, or `"arrow_int64"`.
        """
        var k = self.input_kind()
        if k == NATIVE_KIND_INT64:
            return "int"
        if k == NATIVE_KIND_FLOAT64:
            return "float"
        if k == NATIVE_KIND_ARROW_FLOAT64:
            return "arrow_float64"
        if k == NATIVE_KIND_ARROW_INT64:
            return "arrow_int64"
        return "value"

    def eval_native(self, input: NativeValue) -> _NativeEvalResult:
        """Execute this native stage completely GIL-free.

        Args:
            input: Pre-unboxed `NativeValue`.

        Returns:
            `_NativeEvalResult` containing output value and status code (`0` = ok).
        """
        return _native_op_from_stage(self).eval_native(input)

    def _call_result(self, msg: PythonObject) -> _CallResult:
        var op = _native_op_from_stage(self)
        var in_k = op.input_kind()
        if _is_arrow_kind(in_k):
            var op_ptr = Pointer(to=op).as_imm()
            var res = _eval_arrow_py_input(op_ptr, 0, 1, msg)
            keep(op)
            return res^

        var unboxed = _unbox_for_native(msg, in_k)
        if case .some(exc) = unboxed[1]:
            return _CallResult(error=exc)
        var in_val = unboxed[0]
        var eval_res: _NativeEvalResult
        if op.is_short_pure_arith():
            eval_res = op.eval_native(in_val)
        else:
            with _ConditionalGILReleased(Python()):
                eval_res = op.eval_native(in_val)
        if eval_res.status != 0:
            return _CallResult(error=_native_status_to_error(eval_res.status))
        return _box_from_native(eval_res.value)

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise representation of this `NativeStage`.

        Args:
            writer: Output writer.
        """
        writer.write("NativeStage(", self.name, ", kind=", self.kind_name(), ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        """Write a debug representation of this `NativeStage`.

        Args:
            writer: Output writer.
        """
        self.write_to(writer)

    def __repr__(self) -> String:
        """Return string representation of this `NativeStage`.

        Returns:
            Human-readable string representation.
        """
        return String("NativeStage(", self.name, ", kind=", self.kind_name(), ")")

    @staticmethod
    def py_init(
        out self: Self, args: PythonObject, kwargs: PythonObject
    ) raises:
        """Disallow direct unconfigured construction from Python.

        Args:
            args: Positional arguments.
            kwargs: Keyword arguments.

        Returns:
            Never returns; always raises an error.

        Raises:
            Error instructing callers to use factory constructors.
        """
        raise (
            "Use mojo_mostra.native_from_capsule or built-in native_* "
            "factories to construct a NativeStage."
        )

    @staticmethod
    def call(
        self_ptr: Pointer[Self, MutAnyOrigin], v: PythonObject
    ) raises -> PythonObject:
        """Execute this native stage on `v` without holding the GIL.

        Args:
            self_ptr: Pointer to self.
            v: Input Python scalar.

        Returns:
            Result Python scalar.

        Raises:
            Error on invalid input type or native execution failure.
        """
        var res = self_ptr[]._call_result(v)
        if case .some(exc) = res.error:
            return _restore_python_exception(exc)
        return res.value

    @staticmethod
    def get_name(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Return this native stage's name.

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python string containing the stage name.

        Raises:
            Error if Python string construction fails.
        """
        return PythonObject(self_ptr[].name)

    @staticmethod
    def get_kind(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Return this native stage's ABI input kind string.

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python string (`"int"`, `"float"`, or `"value"`).

        Raises:
            Error if Python string construction fails.
        """
        return PythonObject(self_ptr[].kind_name())

    @staticmethod
    def is_gil_free(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Return `True`, indicating this stage executes without the GIL.

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python `True`.

        Raises:
            Error if Python bool conversion fails.
        """
        return PythonObject(True)

    @staticmethod
    def map_list(
        self_ptr: Pointer[Self, MutAnyOrigin],
        items: PythonObject,
        max_concurrency: PythonObject,
    ) raises -> PythonObject:
        """Execute this native stage over a Python iterable completely GIL-free.

        Uses atomic work-stealing (`W - 1` Mojo worker tasks plus the caller thread)
        with a single GIL release and returns a Python `list` in input order.

        Args:
            self_ptr: Pointer to self.
            items: Python iterable of scalar inputs matching this stage's ABI kind.
            max_concurrency: Maximum concurrent workers (`0` = default core count, `1` = sequential).

        Returns:
            Python `list` of transformed outputs in input order.

        Raises:
            Error if `max_concurrency` is invalid or input unboxing / evaluation fails.
        """
        var op = _native_op_from_stage(self_ptr[])
        var ops = List[_NativeOp](capacity=1)
        ops.append(op)
        var out = _map_native_ops_py(
            ops, op.is_short_pure_arith(), items, max_concurrency
        )
        keep(self_ptr[])
        return out^


def _try_stage_from_capsule(
    obj: PythonObject, name: String = "native_capsule"
) -> Optional[NativeStage]:
    """Extract a `NativeStage` if `obj` is a valid `mostra.native_stage.v1` capsule."""
    if not _pycapsule_is_valid(
        obj._obj_ptr, String(NATIVE_STAGE_CAPSULE_NAME)
    ):
        return None
    ref cpython = Python().cpython()
    try:
        var raw_ptr = cpython.PyCapsule_GetPointer(
            obj._obj_ptr, String(NATIVE_STAGE_CAPSULE_NAME)
        )
        var desc_ptr = raw_ptr.unsafe_bitcast[NativeStageDescriptor]()
        var desc = desc_ptr[].copy()
        return NativeStage(name, _OP_CAPSULE, desc, obj)
    except:
        return None


def _try_extract_native_stage(obj: PythonObject) -> Optional[NativeStage]:
    """Return a `NativeStage` if `obj` is a `NativeStage` or valid capsule."""
    if case .some(ns_ptr) = _dual_try_downcast[
        NativeStage, _TYPE_ID_NATIVE_STAGE
    ](obj):
        return ns_ptr[].copy()
    return _try_stage_from_capsule(obj)


def _try_append_native_ops(
    obj: PythonObject, mut out_ops: List[_NativeOp]
) -> Bool:
    """Append compact `_NativeOp`s if `obj` is a NativeStage, valid capsule, or pure-native serial TaskGroup."""
    if case .some(ns_ptr) = _dual_try_downcast[
        NativeStage, _TYPE_ID_NATIVE_STAGE
    ](obj):
        out_ops.append(_native_op_from_stage(ns_ptr[]))
        return True

    if case .some(grp_ptr) = _dual_try_downcast[
        TaskGroup, _TYPE_ID_TASK_GROUP
    ](obj):
        if grp_ptr[].is_pure_native_serial():
            for op in grp_ptr[]._plan_ops:
                out_ops.append(op)
            return True
        return False

    ref cpython = Python().cpython()
    if _pycapsule_is_valid(
        obj._obj_ptr, String(NATIVE_STAGE_CAPSULE_NAME)
    ):
        try:
            var raw_ptr = cpython.PyCapsule_GetPointer(
                obj._obj_ptr, String(NATIVE_STAGE_CAPSULE_NAME)
            )
            var desc_ptr = raw_ptr.unsafe_bitcast[NativeStageDescriptor]()
            out_ops.append(_NativeOp.from_descriptor(desc_ptr[]))
            return True
        except:
            return False
    return False


def _is_nested_task_group(obj: PythonObject) -> Bool:
    """Return `True` if `obj` is a `mojo_mostra.TaskGroup` instance."""
    if case .some(_) = _dual_try_downcast[TaskGroup, _TYPE_ID_TASK_GROUP](obj):
        return True
    return False


def _invoke_py_callable(task: PythonObject, msg: PythonObject) -> _CallResult:
    """Invoke a plain Python callable directly via cached `PyObject_CallOneArg`.

    Must be called while holding the GIL. `PyObject_CallOneArg` borrows `msg`.
    """
    ref cpython = Python().cpython()
    var res_ptr = PyObjectPtr()
    var used_fast = False
    try:
        var cache = _CAPI_CACHE.get_or_create_ptr()
        if cache[].has_call_one_arg:
            res_ptr = cache[].call_one_arg(task._obj_ptr, msg._obj_ptr)
            used_fast = True
    except:
        pass
    if not used_fast:
        var args_ptr = cpython.PyTuple_New(1)
        if not args_ptr:
            var exc_ptr = cpython.PyErr_GetRaisedException()
            return _CallResult(error=PythonObject(from_owned=exc_ptr))
        var msg_owned = msg
        _ = cpython.PyTuple_SetItem(args_ptr, 0, msg_owned^.steal_data())
        var args = PythonObject(from_owned=args_ptr)
        res_ptr = cpython.PyObject_CallObject(task._obj_ptr, args._obj_ptr)

    if not res_ptr:
        var exc_ptr = cpython.PyErr_GetRaisedException()
        return _CallResult(error=PythonObject(from_owned=exc_ptr))
    return _CallResult(PythonObject(from_owned=res_ptr))


def _invoke_nested_group(task: PythonObject, msg: PythonObject) -> _CallResult:
    """Invoke a pre-classified nested `TaskGroup` directly while holding the GIL."""
    if case .some(grp_ptr) = _dual_try_downcast[
        TaskGroup, _TYPE_ID_TASK_GROUP
    ](task):
        return grp_ptr[]._call_result(msg)
    return _invoke_py_callable(task, msg)


def _invoke_py(task: PythonObject, msg: PythonObject) -> _CallResult:
    """Invoke a Python callable, NativeStage, or nested TaskGroup while preserving exceptions.

    Must be called while holding the GIL.
    """
    if case .some(grp_ptr) = _dual_try_downcast[
        TaskGroup, _TYPE_ID_TASK_GROUP
    ](task):
        return grp_ptr[]._call_result(msg)

    if case .some(native) = _try_extract_native_stage(task):
        return native._call_result(msg)

    return _invoke_py_callable(task, msg)


def _tp_call_native_stage(
    py_self_ptr: PyObjectPtr,
    args_ptr: PyObjectPtr,
    kwargs_ptr: PyObjectPtr,
) abi("C") -> PyObjectPtr:
    """CPython `tp_call` slot making `mojo_mostra.NativeStage` directly callable."""
    ref cpython = Python().cpython()
    if Bool(kwargs_ptr) and cpython.PyObject_Length(kwargs_ptr) > 0:
        var err_type = cpython.get_error_global("PyExc_TypeError")
        var msg = String("NativeStage.__call__() takes no keyword arguments")
        cpython.PyErr_SetString(err_type, msg.as_c_string_span().ptr())
        return PyObjectPtr()
    if cpython.PyObject_Length(args_ptr) != 1:
        var err_type = cpython.get_error_global("PyExc_TypeError")
        var msg = String(
            "NativeStage.__call__() takes exactly 1 positional argument"
        )
        cpython.PyErr_SetString(err_type, msg.as_c_string_span().ptr())
        return PyObjectPtr()
    var py_self = PythonObject(from_borrowed=py_self_ptr)
    var arg_ptr = cpython.PyTuple_GetItem(args_ptr, 0)
    if not arg_ptr:
        return PyObjectPtr()
    var arg = PythonObject(from_borrowed=arg_ptr)
    if case .some(ns_ptr) = _dual_try_downcast[
        NativeStage, _TYPE_ID_NATIVE_STAGE
    ](py_self):
        var res = ns_ptr[]._call_result(arg)
        if case .some(exc) = res.error:
            _ = _restore_python_exception(exc)
            return PyObjectPtr()
        var out = res.value
        return out^.steal_data()
    var err_type = cpython.get_error_global("PyExc_TypeError")
    var msg = String("Expected a mojo_mostra.NativeStage instance")
    cpython.PyErr_SetString(err_type, msg.as_c_string_span().ptr())
    return PyObjectPtr()


def _tp_init_task_group(
    py_self_ptr: PyObjectPtr,
    args_ptr: PyObjectPtr,
    kwargs_ptr: PyObjectPtr,
) abi("C") -> c_int:
    """CPython `tp_init` slot for `TaskGroup` with strict arg validation and `TypeError`."""
    ref cpython = Python().cpython()
    var n_args = cpython.PyObject_Length(args_ptr)
    var n_kwargs = cpython.PyObject_Length(kwargs_ptr) if Bool(kwargs_ptr) else 0
    if n_args < 0 or n_kwargs < 0:
        return -1

    var task_obj: PythonObject
    if n_args == 1 and n_kwargs == 0:
        var arg0 = cpython.PyTuple_GetItem(args_ptr, 0)
        if not arg0:
            return -1
        task_obj = PythonObject(from_borrowed=arg0)
    elif n_args == 0 and n_kwargs == 1:
        var kwargs = PythonObject(from_borrowed=kwargs_ptr)
        try:
            var key = PythonObject("task")
            if key not in kwargs:
                var err_type = cpython.get_error_global("PyExc_TypeError")
                var msg = String(
                    "TaskGroup() got an unexpected keyword argument"
                )
                cpython.PyErr_SetString(err_type, msg.as_c_string_span().ptr())
                return -1
            task_obj = kwargs[key]
        except:
            if not cpython.PyErr_Occurred():
                var err_type = cpython.get_error_global("PyExc_TypeError")
                var msg = String("TaskGroup() invalid keyword arguments")
                cpython.PyErr_SetString(err_type, msg.as_c_string_span().ptr())
            return -1
    else:
        var err_type = cpython.get_error_global("PyExc_TypeError")
        var msg = String("TaskGroup() takes exactly 1 argument ('task')")
        cpython.PyErr_SetString(err_type, msg.as_c_string_span().ptr())
        return -1

    _dual_init_mojo_obj(py_self_ptr, TaskGroup(task=task_obj))
    return 0


@fieldwise_init
struct _NativeMapCtx(Copyable, Movable):
    var ops_base: Pointer[_NativeOp, ImmUntrackedOrigin]
    var op_len: Int
    var in_base: Pointer[NativeValue, ImmUntrackedOrigin]
    var out_base: Pointer[_NativeEvalResult, MutUntrackedOrigin]


def _native_map_range_fn(
    start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var cptr = raw_ctx.unsafe_bitcast[_NativeMapCtx]()
    var ops_base = cptr[].ops_base
    var op_len = cptr[].op_len
    var in_base = cptr[].in_base
    var out_base = cptr[].out_base
    for idx in range(start, end):
        out_base[unsafe_offset=idx] = _eval_native_ops(
            ops_base, 0, op_len, in_base[unsafe_offset=idx]
        )


@fieldwise_init
struct _ArrowMapCtx(Copyable, Movable):
    var ops_base: Pointer[_NativeOp, ImmUntrackedOrigin]
    var op_len: Int
    var in_base: Pointer[ArrowBuffer, ImmUntrackedOrigin]
    var out_base: Pointer[_ArrowEvalResult, MutUntrackedOrigin]


def _arrow_map_range_fn(
    start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var cptr = raw_ctx.unsafe_bitcast[_ArrowMapCtx]()
    var ops_base = cptr[].ops_base
    var op_len = cptr[].op_len
    var in_base = cptr[].in_base
    var out_base = cptr[].out_base
    for idx in range(start, end):
        out_base[unsafe_offset=idx] = _eval_arrow_ops(
            ops_base, 0, op_len, in_base[unsafe_offset=idx]
        )


@fieldwise_init
struct _AllNativeParCtx(Copyable, Movable):
    var ops_base: Pointer[_NativeOp, ImmUntrackedOrigin]
    var entries_base: Pointer[_PlanEntry, ImmUntrackedOrigin]
    var kind_vals: Pointer[NativeValue, ImmUntrackedOrigin]
    var res_base: Pointer[_NativeEvalResult, MutUntrackedOrigin]


@always_inline
def _all_native_exec_one(
    idx: Int, cptr: Pointer[_AllNativeParCtx, MutUntrackedOrigin]
):
    var entry = cptr[].entries_base[unsafe_offset=idx]
    cptr[].res_base[unsafe_offset=idx] = _eval_native_ops(
        cptr[].ops_base,
        Int(entry.op_start),
        Int(entry.op_len),
        cptr[].kind_vals[unsafe_offset=Int(entry.input_kind)],
    )


def _all_native_branch_fn(
    idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    _all_native_exec_one(idx, raw_ctx.unsafe_bitcast[_AllNativeParCtx]())


def _all_native_range_fn(
    start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var cptr = raw_ctx.unsafe_bitcast[_AllNativeParCtx]()
    for idx in range(start, end):
        _all_native_exec_one(idx, cptr)


comptime _InvokeTaskFn = def(PythonObject, PythonObject) thin -> _CallResult


@fieldwise_init
struct _GeneralParCtx(Copyable, Movable):
    var ops_base: Pointer[_NativeOp, ImmUntrackedOrigin]
    var entries_base: Pointer[_PlanEntry, ImmUntrackedOrigin]
    var objects_base: Pointer[PythonObject, ImmUntrackedOrigin]
    var msg_ptr: Pointer[PythonObject, ImmUntrackedOrigin]
    var is_arrow_base: Pointer[Bool, ImmUntrackedOrigin]
    var has_spawned_base: Pointer[Bool, ImmUntrackedOrigin]
    var native_inputs_base: Pointer[NativeValue, ImmUntrackedOrigin]
    var native_results_base: Pointer[_NativeEvalResult, MutUntrackedOrigin]
    var arrow_inputs_base: Pointer[ArrowBuffer, ImmUntrackedOrigin]
    var arrow_results_base: Pointer[_ArrowEvalResult, MutUntrackedOrigin]
    var values_base: Pointer[PythonObject, MutUntrackedOrigin]
    var errors_base: Pointer[Optional[PythonObject], MutUntrackedOrigin]
    var nested_fn: _InvokeTaskFn
    var py_fn: _InvokeTaskFn


def _general_exec_one(
    idx: Int, cptr: Pointer[_GeneralParCtx, MutUntrackedOrigin]
):
    if not cptr[].has_spawned_base[unsafe_offset=idx]:
        return
    var entry = cptr[].entries_base[unsafe_offset=idx]
    if entry.kind == _ENTRY_NATIVE_CHAIN:
        if cptr[].is_arrow_base[unsafe_offset=idx]:
            cptr[].arrow_results_base[unsafe_offset=idx] = _eval_arrow_ops(
                cptr[].ops_base,
                Int(entry.op_start),
                Int(entry.op_len),
                cptr[].arrow_inputs_base[unsafe_offset=idx],
            )
        else:
            cptr[].native_results_base[unsafe_offset=idx] = _eval_native_ops(
                cptr[].ops_base,
                Int(entry.op_start),
                Int(entry.op_len),
                cptr[].native_inputs_base[unsafe_offset=idx],
            )
        return

    var inv_fn = (
        cptr[].nested_fn if entry.kind
        == _ENTRY_NESTED_GROUP else cptr[].py_fn
    )
    with _ConditionalGILAcquired(Python()):
        var task_obj = cptr[].objects_base[unsafe_offset=Int(entry.obj_idx)]
        var msg_obj = cptr[].msg_ptr[]
        var res = inv_fn(task_obj, msg_obj)
        if case .some(exc) = res.error:
            cptr[].errors_base[unsafe_offset=idx] = exc
        else:
            cptr[].values_base[unsafe_offset=idx] = res.value


def _general_branch_fn(
    idx: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    _general_exec_one(idx, raw_ctx.unsafe_bitcast[_GeneralParCtx]())


def _general_range_fn(
    start: Int, end: Int, raw_ctx: OpaquePointer[MutUntrackedOrigin]
):
    var cptr = raw_ctx.unsafe_bitcast[_GeneralParCtx]()
    for idx in range(start, end):
        _general_exec_one(idx, cptr)


def _map_arrow_ops_py(
    ops: List[_NativeOp],
    items: PythonObject,
    max_concurrency_obj: PythonObject,
) -> PythonObject:
    """Execute a pure-native Arrow `_NativeOp` chain across an iterable of Arrow columns GIL-free."""
    ref cpython = Python().cpython()
    var mc_ptr = max_concurrency_obj._obj_ptr
    if _py_bool_check(mc_ptr) or not _py_long_check(mc_ptr):
        return _restore_python_exception(
            _make_py_error(
                "TypeError",
                "map_list() max_concurrency must be an int (>= 0)",
            )
        )
    var mc_raw = cpython.PyLong_AsSsize_t(mc_ptr)
    if mc_raw == Py_ssize_t(-1) and cpython.PyErr_Occurred():
        var exc_ptr = cpython.PyErr_GetRaisedException()
        return _restore_python_exception(PythonObject(from_owned=exc_ptr))
    var max_conc = Int(mc_raw)
    if max_conc < 0:
        return _restore_python_exception(
            _make_py_error(
                "ValueError",
                "map_list() max_concurrency must be >= 0",
            )
        )

    var op_len = len(ops)
    var ops_base = ops.unsafe_ptr().as_imm()
    var valid_st = _validate_native_chain_kinds(ops_base, 0, op_len)
    if valid_st != 0:
        return _restore_python_exception(_native_status_to_error(valid_st))

    var iter_ptr = cpython.PyObject_GetIter(items._obj_ptr)
    if not iter_ptr:
        return PythonObject(from_owned=PyObjectPtr())
    var iter_obj = PythonObject(from_owned=iter_ptr)

    var cap_hint = Int(cpython.PyObject_Length(items._obj_ptr))
    if cap_hint < 0:
        cpython.PyErr_Clear()
        cap_hint = 0

    var inputs = List[ArrowBuffer](capacity=cap_hint)
    var expected_kind = ops[0].input_kind()
    while True:
        var next_item_ptr = cpython.PyIter_Next(iter_obj._obj_ptr)
        if not next_item_ptr:
            if cpython.PyErr_Occurred():
                return PythonObject(from_owned=PyObjectPtr())
            break
        var item_obj = PythonObject(from_owned=next_item_ptr)
        var unboxed = _unbox_for_arrow(item_obj, expected_kind)
        if case .some(exc) = unboxed[1]:
            return _restore_python_exception(exc)
        inputs.append(unboxed[0].copy())

    var n = len(inputs)
    if n == 0:
        var empty_ptr = cpython.PyList_New(0)
        if not empty_ptr:
            return PythonObject(from_owned=PyObjectPtr())
        return PythonObject(from_owned=empty_ptr)

    var in_base = inputs.unsafe_ptr().as_imm()
    var outputs = List[_ArrowEvalResult](length=n, fill=_ArrowEvalResult())
    var out_base = outputs.unsafe_ptr()

    var pool = WorkStealingPool.global_pool()
    var pool_workers = pool[].num_workers()
    var workers = min(max_conc, n) if max_conc > 0 else min(pool_workers, n)
    if workers <= 1 or n == 1:
        with _ConditionalGILReleased(Python()):
            for i in range(n):
                out_base[unsafe_offset=i] = _eval_arrow_ops(
                    ops_base, 0, op_len, in_base[unsafe_offset=i]
                )
    else:
        var max_w = max_conc if max_conc > 0 else 0
        var map_ctx = _ArrowMapCtx(
            ops_base=ops_base.unsafe_origin_cast[ImmUntrackedOrigin](),
            op_len=op_len,
            in_base=in_base.unsafe_origin_cast[ImmUntrackedOrigin](),
            out_base=out_base.unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var map_ctx_opaque = (
            Pointer(to=map_ctx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        with _ConditionalGILReleased(Python()):
            pool[].parallel_for[_arrow_map_range_fn](
                n, 1, map_ctx_opaque, max_workers=max_w
            )
        keep(map_ctx)
        keep(ops)
        keep(inputs)
        keep(outputs)

    var list_ptr = cpython.PyList_New(Py_ssize_t(n))
    if not list_ptr:
        return PythonObject(from_owned=PyObjectPtr())
    for i in range(n):
        var eval_res = outputs[i].copy()
        if eval_res.status != 0:
            _ = PythonObject(from_owned=list_ptr)
            return _restore_python_exception(
                _native_status_to_error(eval_res.status)
            )
        var boxed = _box_from_arrow(eval_res.buffer.copy())
        if case .some(exc) = boxed.error:
            _ = PythonObject(from_owned=list_ptr)
            return _restore_python_exception(exc)
        var val_obj = boxed.value
        _ = cpython.PyList_SetItem(
            list_ptr, Py_ssize_t(i), val_obj^.steal_data()
        )
    return PythonObject(from_owned=list_ptr)


def _map_native_ops_py(
    ops: List[_NativeOp],
    all_short_arith: Bool,
    items: PythonObject,
    max_concurrency_obj: PythonObject,
) -> PythonObject:
    """Execute a pure-native `_NativeOp` chain across a Python iterable GIL-free."""
    if len(ops) > 0 and _is_arrow_kind(ops[0].input_kind()):
        return _map_arrow_ops_py(ops, items, max_concurrency_obj)
    var ops_base_chk = ops.unsafe_ptr().as_imm()
    var valid_st = _validate_native_chain_kinds(ops_base_chk, 0, len(ops))
    if valid_st != 0:
        return _restore_python_exception(_native_status_to_error(valid_st))
    ref cpython = Python().cpython()
    var mc_ptr = max_concurrency_obj._obj_ptr
    if _py_bool_check(mc_ptr) or not _py_long_check(mc_ptr):
        return _restore_python_exception(
            _make_py_error(
                "TypeError",
                "map_list() max_concurrency must be an int (>= 0)",
            )
        )
    var mc_raw = cpython.PyLong_AsSsize_t(mc_ptr)
    if mc_raw == Py_ssize_t(-1) and cpython.PyErr_Occurred():
        var exc_ptr = cpython.PyErr_GetRaisedException()
        return _restore_python_exception(PythonObject(from_owned=exc_ptr))
    var max_conc = Int(mc_raw)
    if max_conc < 0:
        return _restore_python_exception(
            _make_py_error(
                "ValueError",
                "map_list() max_concurrency must be >= 0",
            )
        )

    var iter_ptr = cpython.PyObject_GetIter(items._obj_ptr)
    if not iter_ptr:
        return PythonObject(from_owned=PyObjectPtr())
    var iter_obj = PythonObject(from_owned=iter_ptr)

    var cap_hint = Int(cpython.PyObject_Length(items._obj_ptr))
    if cap_hint < 0:
        cpython.PyErr_Clear()
        cap_hint = 0

    var inputs = List[NativeValue](capacity=cap_hint)
    var expected_kind = ops[0].input_kind()
    while True:
        var next_item_ptr = cpython.PyIter_Next(iter_obj._obj_ptr)
        if not next_item_ptr:
            if cpython.PyErr_Occurred():
                return PythonObject(from_owned=PyObjectPtr())
            break
        var item_obj = PythonObject(from_owned=next_item_ptr)
        var unboxed = _unbox_for_native(item_obj, expected_kind)
        if case .some(exc) = unboxed[1]:
            return _restore_python_exception(exc)
        inputs.append(unboxed[0])

    var n = len(inputs)
    if n == 0:
        var empty_ptr = cpython.PyList_New(0)
        if not empty_ptr:
            return PythonObject(from_owned=PyObjectPtr())
        return PythonObject(from_owned=empty_ptr)

    var op_len = len(ops)
    var ops_base = ops.unsafe_ptr().as_imm()
    var in_base = inputs.unsafe_ptr().as_imm()
    var outputs = List[_NativeEvalResult](unsafe_uninit_length=n)
    var out_base = outputs.unsafe_ptr()

    var pool = WorkStealingPool.global_pool()
    var pool_workers = pool[].num_workers()
    var workers = min(max_conc, n) if max_conc > 0 else min(pool_workers, n)
    if workers <= 1 or n == 1:
        if all_short_arith and n <= 64:
            for i in range(n):
                out_base[unsafe_offset=i] = _eval_native_ops(
                    ops_base, 0, op_len, in_base[unsafe_offset=i]
                )
        else:
            with _ConditionalGILReleased(Python()):
                for i in range(n):
                    out_base[unsafe_offset=i] = _eval_native_ops(
                        ops_base, 0, op_len, in_base[unsafe_offset=i]
                    )
    else:
        var max_w = max_conc if max_conc > 0 else 0
        var grain = (
            min(256, max(1, n // max(pool_workers * 4, 1)))
            if all_short_arith
            else 1
        )
        var map_ctx = _NativeMapCtx(
            ops_base=ops_base.unsafe_origin_cast[ImmUntrackedOrigin](),
            op_len=op_len,
            in_base=in_base.unsafe_origin_cast[ImmUntrackedOrigin](),
            out_base=out_base.unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var map_ctx_opaque = (
            Pointer(to=map_ctx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        with _ConditionalGILReleased(Python()):
            pool[].parallel_for[_native_map_range_fn](
                n, grain, map_ctx_opaque, max_workers=max_w
            )
        keep(map_ctx)
        keep(ops)
        keep(inputs)
        keep(outputs)

    var list_ptr = cpython.PyList_New(Py_ssize_t(n))
    if not list_ptr:
        return PythonObject(from_owned=PyObjectPtr())
    for i in range(n):
        var eval_res = outputs[i]
        if eval_res.status != 0:
            _ = PythonObject(from_owned=list_ptr)
            return _restore_python_exception(
                _native_status_to_error(eval_res.status)
            )
        var boxed = _box_from_native(eval_res.value)
        if case .some(exc) = boxed.error:
            _ = PythonObject(from_owned=list_ptr)
            return _restore_python_exception(exc)
        var val_obj = boxed.value
        _ = cpython.PyList_SetItem(
            list_ptr, Py_ssize_t(i), val_obj^.steal_data()
        )
    return PythonObject(from_owned=list_ptr)


# ===----------------------------------------------------------------------=== #
# Capsule & Factory Helpers Exported to Python
# ===----------------------------------------------------------------------=== #


def _destroy_int_linear_capsule(capsule: PyObjectPtr) abi("C"):
    ref cpython = Python().cpython()
    var saved_exc = cpython.PyErr_GetRaisedException()
    try:
        var raw_ptr = cpython.PyCapsule_GetPointer(
            capsule, String(NATIVE_STAGE_CAPSULE_NAME)
        )
        var desc_ptr = raw_ptr.unsafe_bitcast[NativeStageDescriptor]()
        if case .some(deleter) = desc_ptr[].ctx_deleter:
            if case .some(raw_ctx) = desc_ptr[].ctx:
                deleter(raw_ctx)
        elif case .some(raw_ctx) = desc_ptr[].ctx:
            _delete_int_linear_ctx(raw_ctx)
        dealloc(
            ThinAllocation(
                unsafe_owned_ptr=desc_ptr
            ).unsafe_with_layout(Layout[NativeStageDescriptor].single())
        )
    except:
        pass
    _restore_raised_exception(saved_exc)


def native_from_capsule(
    capsule: PythonObject, name: PythonObject
) raises -> PythonObject:
    """Wrap a `mostra.native_stage.v1` PyCapsule into a GIL-free `NativeStage`.

    Args:
        capsule: CPython `PyCapsule` named `"mostra.native_stage.v1"`.
        name: Human-readable stage name string.

    Returns:
        A `mojo_mostra.NativeStage` executing the capsule without the GIL.

    Raises:
        Error if `capsule` is not a valid `mostra.native_stage.v1` PyCapsule.
    """
    var stage_name = String(py=name)
    if case .some(stage) = _try_stage_from_capsule(capsule, stage_name):
        var owned_stage = stage.copy()
        return _dual_alloc_mojo_obj[NativeStage, _TYPE_ID_NATIVE_STAGE](
            owned_stage^
        )
    return _restore_python_exception(
        _make_py_error(
            "TypeError",
            "Expected a valid PyCapsule named 'mostra.native_stage.v1'",
        )
    )


def native_int_linear(
    scale: PythonObject, bias: PythonObject, name: PythonObject
) raises -> PythonObject:
    """Construct a built-in GIL-free integer linear stage (`scale * x + bias`).

    Args:
        scale: Integer multiplier.
        bias: Integer offset.
        name: Stage display name.

    Returns:
        A `mojo_mostra.NativeStage` for `int -> int`.

    Raises:
        Error if argument conversion fails.
    """
    var s_res = _extract_int64_arg(scale, "scale")
    if case .some(exc) = s_res[1]:
        return _restore_python_exception(exc)
    var b_res = _extract_int64_arg(bias, "bias")
    if case .some(exc) = b_res[1]:
        return _restore_python_exception(exc)
    var s = s_res[0]
    var b = b_res[0]
    var stage_name = String(py=name)
    var stage = NativeStage(
        stage_name^,
        _OP_INT_LINEAR,
        NativeStageDescriptor(),
        None,
        i_p0=s,
        i_p1=b,
    )
    return _dual_alloc_mojo_obj[NativeStage, _TYPE_ID_NATIVE_STAGE](stage^)


def native_float_linear(
    scale: PythonObject, bias: PythonObject, name: PythonObject
) raises -> PythonObject:
    """Construct a built-in GIL-free float64 linear stage (`scale * x + bias`).

    Args:
        scale: Float64 multiplier.
        bias: Float64 offset.
        name: Stage display name.

    Returns:
        A `mojo_mostra.NativeStage` for `float -> float`.

    Raises:
        Error if argument conversion fails.
    """
    var s = Float64(py=scale)
    var b = Float64(py=bias)
    var stage_name = String(py=name)
    var stage = NativeStage(
        stage_name^,
        _OP_FLOAT_LINEAR,
        NativeStageDescriptor(),
        None,
        f_p0=s,
        f_p1=b,
    )
    return _dual_alloc_mojo_obj[NativeStage, _TYPE_ID_NATIVE_STAGE](stage^)


def native_float_poly(
    c0: PythonObject, c1: PythonObject, c2: PythonObject, name: PythonObject
) raises -> PythonObject:
    """Construct a built-in GIL-free quadratic stage (`c2*x^2 + c1*x + c0`).

    Args:
        c0: Constant coefficient.
        c1: Linear coefficient.
        c2: Quadratic coefficient.
        name: Stage display name.

    Returns:
        A `mojo_mostra.NativeStage` for `float -> float`.

    Raises:
        Error if argument conversion fails.
    """
    var p0 = Float64(py=c0)
    var p1 = Float64(py=c1)
    var p2 = Float64(py=c2)
    var stage_name = String(py=name)
    var stage = NativeStage(
        stage_name^,
        _OP_FLOAT_POLY,
        NativeStageDescriptor(),
        None,
        f_p0=p0,
        f_p1=p1,
        f_p2=p2,
    )
    return _dual_alloc_mojo_obj[NativeStage, _TYPE_ID_NATIVE_STAGE](stage^)


def native_cpu_work(
    iterations: PythonObject, name: PythonObject
) raises -> PythonObject:
    """Construct a deterministic GIL-free Mojo CPU kernel (`int -> int`).

    Args:
        iterations: Number of 64-bit mixing iterations to perform per call.
        name: Stage display name.

    Returns:
        A `mojo_mostra.NativeStage` performing pure-Mojo arithmetic without the GIL.

    Raises:
        Error if argument conversion fails.
    """
    var iters = Int64(Int(py=iterations))
    if iters < 0:
        iters = 0
    var stage_name = String(py=name)
    var stage = NativeStage(
        stage_name^,
        _OP_CPU_WORK,
        NativeStageDescriptor(),
        None,
        i_p0=iters,
    )
    return _dual_alloc_mojo_obj[NativeStage, _TYPE_ID_NATIVE_STAGE](stage^)


def make_int_linear_capsule(
    scale: PythonObject, bias: PythonObject
) raises -> PythonObject:
    """Create a `mostra.native_stage.v1` PyCapsule implementing `scale * x + bias`.

    Args:
        scale: Integer multiplier.
        bias: Integer offset.

    Returns:
        A CPython `PyCapsule` conforming to the `mostra.native_stage.v1` ABI.

    Raises:
        Error if argument conversion or capsule allocation fails.
    """
    var s_res = _extract_int64_arg(scale, "scale")
    if case .some(exc) = s_res[1]:
        return _restore_python_exception(exc)
    var b_res = _extract_int64_arg(bias, "bias")
    if case .some(exc) = b_res[1]:
        return _restore_python_exception(exc)
    var s = s_res[0]
    var b = b_res[0]
    var ctx_alloc = alloc(Layout[_IntLinearCtx].single())
    var ctx_ptr = ctx_alloc^.unsafe_leak()
    ctx_ptr.write(_IntLinearCtx(s, b))
    var desc_alloc = alloc(Layout[NativeStageDescriptor].single())
    var desc_ptr = desc_alloc^.unsafe_leak()
    var fn_val: NativeIntFn = _capsule_int_linear_fn
    var fn_opaque = Pointer(to=fn_val).unsafe_bitcast[
        OpaquePointer[MutUntrackedOrigin]
    ]()[]
    desc_ptr.write(
        NativeStageDescriptor(
            NATIVE_KIND_INT64,
            0,
            fn_opaque,
            ctx_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            Optional[NativeCtxDeleter](_delete_int_linear_ctx),
        )
    )
    ref cpython = Python().cpython()
    var cap_ptr = cpython.PyCapsule_New(
        desc_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
            MutUntrackedOrigin
        ](),
        NATIVE_STAGE_CAPSULE_NAME,
        _destroy_int_linear_capsule,
    )
    if not cap_ptr:
        dealloc(
            ThinAllocation(unsafe_owned_ptr=ctx_ptr).unsafe_with_layout(
                Layout[_IntLinearCtx].single()
            )
        )
        dealloc(
            ThinAllocation(unsafe_owned_ptr=desc_ptr).unsafe_with_layout(
                Layout[NativeStageDescriptor].single()
            )
        )
        var exc_ptr = cpython.PyErr_GetRaisedException()
        return _restore_python_exception(PythonObject(from_owned=exc_ptr))
    return PythonObject(from_owned=cap_ptr)


def _set_arrow_wrapper(wrapper_fn: PythonObject) raises -> PythonObject:
    """Register the Python `mostra.ArrowArray._from_buffer` factory hook."""
    ref cpython = Python().cpython()
    var cache = _CAPI_CACHE.get_or_create_ptr()
    if Bool(cache[].arrow_wrapper_fn):
        cpython.Py_DecRef(cache[].arrow_wrapper_fn)
    cpython.Py_IncRef(wrapper_fn._obj_ptr)
    cache[].arrow_wrapper_fn = wrapper_fn._obj_ptr
    return Python.none()


def has_gpu() raises -> PythonObject:
    """Return `True` if a supported GPU accelerator and MAX GPU runtime are active.

    Returns:
        Python `bool` indicating GPU accelerator availability.

    Raises:
        Error if Python bool construction fails.
    """
    var avail = False
    try:
        var cache = _CAPI_CACHE.get_or_create_ptr()
        avail = cache[].has_gpu_backend
    except:
        pass
    return PythonObject(avail)


def native_arrow_int_linear(
    scale: PythonObject,
    bias: PythonObject,
    use_gpu: PythonObject,
    name: PythonObject,
) raises -> PythonObject:
    """Construct a GIL-free (CPU or GPU) Arrow `int64` linear stage (`scale * x + bias`).

    Args:
        scale: Integer multiplier.
        bias: Integer offset.
        use_gpu: Boolean flag enabling GPU execution when available.
        name: Stage display name.

    Returns:
        A `mojo_mostra.NativeStage` for Arrow `int64` columns.

    Raises:
        Error if argument conversion fails.
    """
    var s_res = _extract_int64_arg(scale, "scale")
    if case .some(exc) = s_res[1]:
        return _restore_python_exception(exc)
    var b_res = _extract_int64_arg(bias, "bias")
    if case .some(exc) = b_res[1]:
        return _restore_python_exception(exc)
    var gpu_flag = 1.0 if Bool(py=use_gpu) else 0.0
    var stage_name = String(py=name)
    var stage = NativeStage(
        stage_name^,
        _OP_ARROW_INT_LINEAR,
        NativeStageDescriptor(),
        None,
        i_p0=s_res[0],
        i_p1=b_res[0],
        f_p0=gpu_flag,
    )
    return _dual_alloc_mojo_obj[NativeStage, _TYPE_ID_NATIVE_STAGE](stage^)


def native_arrow_float_linear(
    scale: PythonObject,
    bias: PythonObject,
    use_gpu: PythonObject,
    name: PythonObject,
) raises -> PythonObject:
    """Construct a GIL-free (CPU or GPU) Arrow `float64` linear stage (`scale * x + bias`).

    Args:
        scale: Float64 multiplier.
        bias: Float64 offset.
        use_gpu: Boolean flag enabling GPU execution when available.
        name: Stage display name.

    Returns:
        A `mojo_mostra.NativeStage` for Arrow `float64` columns.

    Raises:
        Error if argument conversion fails.
    """
    var s = Float64(py=scale)
    var b = Float64(py=bias)
    var gpu_flag: Int64 = 1 if Bool(py=use_gpu) else 0
    var stage_name = String(py=name)
    var stage = NativeStage(
        stage_name^,
        _OP_ARROW_FLOAT_LINEAR,
        NativeStageDescriptor(),
        None,
        i_p0=gpu_flag,
        f_p0=s,
        f_p1=b,
    )
    return _dual_alloc_mojo_obj[NativeStage, _TYPE_ID_NATIVE_STAGE](stage^)


def native_arrow_float_poly(
    c0: PythonObject,
    c1: PythonObject,
    c2: PythonObject,
    use_gpu: PythonObject,
    name: PythonObject,
) raises -> PythonObject:
    """Construct a GIL-free (CPU or GPU) Arrow `float64` quadratic stage (`c2*x^2 + c1*x + c0`).

    Args:
        c0: Constant coefficient.
        c1: Linear coefficient.
        c2: Quadratic coefficient.
        use_gpu: Boolean flag enabling GPU execution when available.
        name: Stage display name.

    Returns:
        A `mojo_mostra.NativeStage` for Arrow `float64` columns.

    Raises:
        Error if argument conversion fails.
    """
    var p0 = Float64(py=c0)
    var p1 = Float64(py=c1)
    var p2 = Float64(py=c2)
    var gpu_flag: Int64 = 1 if Bool(py=use_gpu) else 0
    var stage_name = String(py=name)
    var stage = NativeStage(
        stage_name^,
        _OP_ARROW_FLOAT_POLY,
        NativeStageDescriptor(),
        None,
        i_p0=gpu_flag,
        f_p0=p0,
        f_p1=p1,
        f_p2=p2,
    )
    return _dual_alloc_mojo_obj[NativeStage, _TYPE_ID_NATIVE_STAGE](stage^)


struct _ArrowFloatLinearCtx(Copyable, Movable):
    var scale: Float64
    var bias: Float64
    var use_gpu: Bool

    def __init__(out self, scale: Float64, bias: Float64, use_gpu: Bool):
        self.scale = scale
        self.bias = bias
        self.use_gpu = use_gpu


def _capsule_arrow_float_linear_fn(
    in_ptr: Pointer[Float64, ImmUntrackedOrigin],
    out_ptr: Pointer[Float64, MutUntrackedOrigin],
    length: Int64,
    ctx: Optional[OpaquePointer[MutUntrackedOrigin]],
) abi("C") -> Int32:
    var n = Int(length)
    var scale: Float64 = 1.0
    var bias: Float64 = 0.0
    var use_gpu = False
    if case .some(raw_ctx) = ctx:
        var p = raw_ctx.unsafe_bitcast[_ArrowFloatLinearCtx]()
        scale = p[].scale
        bias = p[].bias
        use_gpu = p[].use_gpu

    if n <= 0:
        return 0

    if use_gpu:
        var has_gpu_accel = False
        var gpu_buf_fn: _GpuFloatLinearBufFn = _dummy_gpu_float_linear_buf
        try:
            var cache = _CAPI_CACHE.get_or_create_ptr()
            has_gpu_accel = cache[].has_gpu_backend
            gpu_buf_fn = cache[].gpu_float_linear_buf_fn
        except:
            pass
        if has_gpu_accel:
            var gpu_st = gpu_buf_fn(in_ptr, out_ptr, n, scale, bias)
            if gpu_st == 0:
                return 0
            elif gpu_st != -1:
                return gpu_st

    for i in range(n):
        out_ptr[unsafe_offset=i] = scale * in_ptr[unsafe_offset=i] + bias
    return 0


def _delete_arrow_float_linear_ctx(
    raw_ctx: OpaquePointer[MutUntrackedOrigin]
) abi("C"):
    dealloc(
        ThinAllocation(
            unsafe_owned_ptr=raw_ctx.unsafe_bitcast[_ArrowFloatLinearCtx]()
        ).unsafe_with_layout(Layout[_ArrowFloatLinearCtx].single())
    )


def make_arrow_float_linear_capsule(
    scale: PythonObject, bias: PythonObject, use_gpu: PythonObject
) raises -> PythonObject:
    """Create a `mostra.native_stage.v1` PyCapsule of kind `NATIVE_KIND_ARROW_FLOAT64`.

    Args:
        scale: Float64 multiplier.
        bias: Float64 offset.
        use_gpu: Boolean flag enabling GPU execution when available.

    Returns:
        A CPython `PyCapsule` conforming to the `mostra.native_stage.v1` Arrow ABI.

    Raises:
        Error if argument conversion or capsule allocation fails.
    """
    var s = Float64(py=scale)
    var b = Float64(py=bias)
    var g = Bool(py=use_gpu)
    var ctx_alloc = alloc(Layout[_ArrowFloatLinearCtx].single())
    var ctx_ptr = ctx_alloc^.unsafe_leak()
    ctx_ptr.write(_ArrowFloatLinearCtx(s, b, g))
    var desc_alloc = alloc(Layout[NativeStageDescriptor].single())
    var desc_ptr = desc_alloc^.unsafe_leak()
    var fn_val: NativeArrowFloatFn = _capsule_arrow_float_linear_fn
    var fn_opaque = Pointer(to=fn_val).unsafe_bitcast[
        OpaquePointer[MutUntrackedOrigin]
    ]()[]
    desc_ptr.write(
        NativeStageDescriptor(
            NATIVE_KIND_ARROW_FLOAT64,
            0,
            fn_opaque,
            ctx_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            Optional[NativeCtxDeleter](_delete_arrow_float_linear_ctx),
        )
    )
    ref cpython = Python().cpython()
    var cap_ptr = cpython.PyCapsule_New(
        desc_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
            MutUntrackedOrigin
        ](),
        NATIVE_STAGE_CAPSULE_NAME,
        _destroy_int_linear_capsule,
    )
    if not cap_ptr:
        dealloc(
            ThinAllocation(unsafe_owned_ptr=ctx_ptr).unsafe_with_layout(
                Layout[_ArrowFloatLinearCtx].single()
            )
        )
        dealloc(
            ThinAllocation(unsafe_owned_ptr=desc_ptr).unsafe_with_layout(
                Layout[NativeStageDescriptor].single()
            )
        )
        var exc_ptr = cpython.PyErr_GetRaisedException()
        return _restore_python_exception(PythonObject(from_owned=exc_ptr))
    return PythonObject(from_owned=cap_ptr)


def _register_gpu_backend(
    has_accel: Bool,
    float_chain_fn: _GpuFloatChainFn,
    int_linear_fn: _GpuIntLinearFn,
    float_linear_buf_fn: _GpuFloatLinearBufFn,
    dlpack_chain_fn: Optional[_GpuDlpackChainFn] = None,
    copy_to_host_fn: Optional[_DevCopyToHostFn] = None,
):
    """Register optional MAX GPU kernel dispatch callbacks during module initialization.

    Args:
        has_accel: Whether a GPU accelerator is available in the active MAX runtime.
        float_chain_fn: Callback executing fused float64 Arrow chains on the GPU.
        int_linear_fn: Callback executing int64 Arrow linear stages on the GPU.
        float_linear_buf_fn: Callback executing pointer-to-pointer float64 linear stages on the GPU.
        dlpack_chain_fn: Optional callback executing device-resident DLPack chains on the GPU.
        copy_to_host_fn: Optional callback copying device-resident buffers back to host memory.
    """
    try:
        var cache = _CAPI_CACHE.get_or_create_ptr()
        cache[].gpu_backend_registered = True
        cache[].has_gpu_backend = has_accel
        cache[].gpu_float_chain_fn = float_chain_fn
        cache[].gpu_int_linear_fn = int_linear_fn
        cache[].gpu_float_linear_buf_fn = float_linear_buf_fn
        if case .some(dlp_fn) = dlpack_chain_fn:
            cache[].has_gpu_dlpack_fn = True
            cache[].gpu_dlpack_chain_fn = dlp_fn
        else:
            cache[].has_gpu_dlpack_fn = False
            cache[].gpu_dlpack_chain_fn = _dummy_gpu_dlpack_chain
        cache[].gpu_copy_to_host_fn = copy_to_host_fn
    except:
        pass


def _is_gpu_backend_registered() raises -> PythonObject:
    """Return `True` if a MAX GPU backend has been registered with `mojo_mostra`.

    Returns:
        Python `bool` indicating whether a GPU backend has been registered.

    Raises:
        Error if Python bool construction fails.
    """
    var registered = False
    try:
        var cache = _CAPI_CACHE.get_or_create_ptr()
        registered = cache[].gpu_backend_registered
    except:
        pass
    return PythonObject(registered)


def _register_gpu_backend_capsule(
    capsule_obj: PythonObject,
) raises -> PythonObject:
    """Register a dynamically loaded MAX GPU backend from a `mostra.gpu_backend.v1` PyCapsule.

    Args:
        capsule_obj: PyCapsule named `"mostra.gpu_backend.v1"` pointing to a
            `_GpuBackendDescriptor`.

    Returns:
        Python `bool` indicating whether a supported GPU accelerator is active.

    Raises:
        Error if the capsule is invalid or registration fails.
    """
    ref cpython = Python().cpython()
    var raw_ptr = cpython.PyCapsule_GetPointer(
        capsule_obj._obj_ptr, String(_GPU_BACKEND_CAPSULE_NAME)
    )
    var desc_ptr = raw_ptr.unsafe_bitcast[_GpuBackendDescriptor]()
    _register_gpu_backend(
        desc_ptr[].has_accel,
        desc_ptr[].float_chain_fn,
        desc_ptr[].int_linear_fn,
        desc_ptr[].float_linear_buf_fn,
        desc_ptr[].dlpack_chain_fn,
        desc_ptr[].copy_to_host_fn,
    )
    return PythonObject(desc_ptr[].has_accel)


def runtime_backend_info() raises -> PythonObject:
    """Return active Mostra native runtime backend metadata.

    Returns:
        Python dictionary containing `"backend"`, `"pool_workers"`, and
        `"gil_disabled"`.

    Raises:
        Error if Python dictionary construction fails.
    """
    var workers = WorkStealingPool.global_pool()[].num_workers()
    var gil_dis = _is_gil_disabled()
    return Python.dict(
        backend=PythonObject("work_stealing"),
        pool_workers=PythonObject(workers),
        gil_disabled=PythonObject(gil_dis),
    )


def _init_mojo_mostra_module() -> PythonObject:
    """Build and finalize the `mojo_mostra` CPython extension module (dual-ABI: GIL & PEP 703).

    Returns:
        The initialized Python module object.
    """
    try:
        initialize_runtime()
        _ = _CAPI_CACHE.get_or_create_ptr()

        var mod_methods = List[PyMethodDef]()
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_1[_set_arrow_wrapper],
                "_set_arrow_wrapper",
                _METH_O,
                "Register the Python ArrowArray wrapper constructor.",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_0[has_gpu],
                "has_gpu",
                _METH_NOARGS,
                "Return True if a supported GPU accelerator is available.",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_0[_is_gpu_backend_registered],
                "_is_gpu_backend_registered",
                _METH_NOARGS,
                "Return True if a MAX GPU backend has been registered.",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_1[_register_gpu_backend_capsule],
                "_register_gpu_backend_capsule",
                _METH_O,
                "Register a dynamically loaded mostra.gpu_backend.v1 PyCapsule.",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_0[runtime_backend_info],
                "runtime_backend_info",
                _METH_NOARGS,
                "Return Mostra native runtime backend metadata.",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_2[native_from_capsule],
                "native_from_capsule",
                _METH_VARARGS,
                "Wrap a mostra.native_stage.v1 PyCapsule into a NativeStage.",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_3[native_int_linear],
                "native_int_linear",
                _METH_VARARGS,
                "Create a GIL-free integer linear NativeStage (scale * x + bias).",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_3[native_float_linear],
                "native_float_linear",
                _METH_VARARGS,
                "Create a GIL-free float64 linear NativeStage (scale * x + bias).",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_4[native_float_poly],
                "native_float_poly",
                _METH_VARARGS,
                "Create a GIL-free quadratic float64 NativeStage (c2*x^2 + c1*x + c0).",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_2[native_cpu_work],
                "native_cpu_work",
                _METH_VARARGS,
                "Create a deterministic GIL-free Mojo CPU compute NativeStage.",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_4[native_arrow_int_linear],
                "native_arrow_int_linear",
                _METH_VARARGS,
                "Create a GIL-free (CPU or GPU) Arrow int64 linear NativeStage.",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_4[native_arrow_float_linear],
                "native_arrow_float_linear",
                _METH_VARARGS,
                "Create a GIL-free (CPU or GPU) Arrow float64 linear NativeStage.",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_5[native_arrow_float_poly],
                "native_arrow_float_poly",
                _METH_VARARGS,
                "Create a GIL-free (CPU or GPU) Arrow float64 polynomial NativeStage.",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_2[make_int_linear_capsule],
                "make_int_linear_capsule",
                _METH_VARARGS,
                "Create a mostra.native_stage.v1 PyCapsule implementing scale * x + bias.",
            )
        )
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_3[make_arrow_float_linear_capsule],
                "make_arrow_float_linear_capsule",
                _METH_VARARGS,
                "Create a mostra.native_stage.v1 Arrow float64 PyCapsule implementing scale * x + bias.",
            )
        )

        var mod = _create_dual_abi_module("mojo_mostra", mod_methods)

        # Register mojo_mostra.TaskGroup
        var tg_methods = List[PyMethodDef]()
        tg_methods.append(
            _make_cfunc_def(
                _wrap_fn_2[TaskGroup.from_tasks],
                "from_tasks",
                _METH_VARARGS | _METH_STATIC,
                "Build a TaskGroup from a sequence of tasks and mode (0 serial, 1 parallel) in O(N).",
            )
        )
        tg_methods.append(
            _make_cfunc_def(
                _wrap_method_2[TaskGroup, _TYPE_ID_TASK_GROUP, TaskGroup.with_task],
                "with_task",
                _METH_VARARGS,
                "Return a new TaskGroup with an additional task without mutating self.",
            )
        )
        tg_methods.append(
            _make_cfunc_def(
                _wrap_o_method[TaskGroup, _TYPE_ID_TASK_GROUP, TaskGroup.call],
                "call",
                _METH_O,
                "Execute this task group.",
            )
        )
        tg_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[TaskGroup, _TYPE_ID_TASK_GROUP, TaskGroup.get_mode],
                "get_mode",
                _METH_NOARGS,
                "Return this task group's execution mode (-1 undefined, 0 serial, 1 parallel).",
            )
        )
        tg_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[TaskGroup, _TYPE_ID_TASK_GROUP, TaskGroup.get_tasks],
                "get_tasks",
                _METH_NOARGS,
                "Return a shallow Python list of tasks contained in this group.",
            )
        )
        tg_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[
                    TaskGroup, _TYPE_ID_TASK_GROUP, TaskGroup.is_pure_native
                ],
                "is_pure_native",
                _METH_NOARGS,
                "Return True if this TaskGroup is a pure-native serial chain supporting GIL-free map_list.",
            )
        )
        tg_methods.append(
            _make_cfunc_def(
                _wrap_method_2[TaskGroup, _TYPE_ID_TASK_GROUP, TaskGroup.map_list],
                "map_list",
                _METH_VARARGS,
                "Execute a pure-native serial TaskGroup over an iterable completely GIL-free.",
            )
        )
        var tg_slots = List[PyType_Slot]()
        tg_slots.append(PyType_Slot.tp_init(_tp_init_task_group))
        _register_dual_abi_type[TaskGroup, _TYPE_ID_TASK_GROUP](
            mod, "mojo_mostra.TaskGroup", "TaskGroup", tg_methods, tg_slots
        )

        # Register mojo_mostra.NativeStage
        var ns_methods = List[PyMethodDef]()
        ns_methods.append(
            _make_cfunc_def(
                _wrap_o_method[NativeStage, _TYPE_ID_NATIVE_STAGE, NativeStage.call],
                "call",
                _METH_O,
                "Execute this native stage without holding the GIL.",
            )
        )
        ns_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[
                    NativeStage, _TYPE_ID_NATIVE_STAGE, NativeStage.get_name
                ],
                "get_name",
                _METH_NOARGS,
                "Return this native stage's name.",
            )
        )
        ns_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[
                    NativeStage, _TYPE_ID_NATIVE_STAGE, NativeStage.get_kind
                ],
                "get_kind",
                _METH_NOARGS,
                "Return this native stage's ABI input kind.",
            )
        )
        ns_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[
                    NativeStage, _TYPE_ID_NATIVE_STAGE, NativeStage.is_gil_free
                ],
                "is_gil_free",
                _METH_NOARGS,
                "Return True for GIL-free native stages.",
            )
        )
        ns_methods.append(
            _make_cfunc_def(
                _wrap_method_2[
                    NativeStage, _TYPE_ID_NATIVE_STAGE, NativeStage.map_list
                ],
                "map_list",
                _METH_VARARGS,
                "Execute this native stage over an iterable completely GIL-free.",
            )
        )
        var ns_slots = List[PyType_Slot]()
        ns_slots.append(
            PyType_Slot.tp_init(
                _tp_init_disallow[
                    "Use mojo_mostra.native_from_capsule or built-in native_* factories to construct a NativeStage."
                ]
            )
        )
        var ns_call_fn = _tp_call_native_stage
        var ns_call_opaque = Pointer(to=ns_call_fn).unsafe_bitcast[
            OpaquePointer[MutUntrackedOrigin]
        ]()[]
        ns_slots.append(PyType_Slot(_PY_TP_CALL, ns_call_opaque))
        _register_dual_abi_type[NativeStage, _TYPE_ID_NATIVE_STAGE](
            mod, "mojo_mostra.NativeStage", "NativeStage", ns_methods, ns_slots
        )

        # Register mojo_mostra.ArrowBuffer
        var ab_methods = List[PyMethodDef]()
        ab_methods.append(
            _make_cfunc_def(
                _wrap_fn_2[ArrowBuffer.from_py],
                "from_py",
                _METH_VARARGS | _METH_STATIC,
                "Construct an ArrowBuffer from a Python sequence, ArrowArray, or __arrow_c_array__ object.",
            )
        )
        ab_methods.append(
            _make_kw_cfunc_def(
                _wrap_kw_method[ArrowBuffer.from_buffer],
                "from_buffer",
                _METH_VARARGS | _METH_KEYWORDS | _METH_STATIC,
                "Construct an ArrowBuffer from a PEP 3118 / PEP 688 buffer object.",
            )
        )
        ab_methods.append(
            _make_kw_cfunc_def(
                _wrap_kw_method[ArrowBuffer.from_dlpack],
                "from_dlpack",
                _METH_VARARGS | _METH_KEYWORDS | _METH_STATIC,
                "Construct an ArrowBuffer from a __dlpack__ provider or 'dltensor' PyCapsule.",
            )
        )
        ab_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[
                    ArrowBuffer, _TYPE_ID_ARROW_BUFFER, ArrowBuffer.length
                ],
                "length",
                _METH_NOARGS,
                "Return number of elements.",
            )
        )
        ab_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[
                    ArrowBuffer, _TYPE_ID_ARROW_BUFFER, ArrowBuffer.get_dtype
                ],
                "get_dtype",
                _METH_NOARGS,
                "Return dtype string ('float64' or 'int64').",
            )
        )
        ab_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[
                    ArrowBuffer, _TYPE_ID_ARROW_BUFFER, ArrowBuffer.nbytes
                ],
                "nbytes",
                _METH_NOARGS,
                "Return data buffer size in bytes.",
            )
        )
        ab_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[
                    ArrowBuffer, _TYPE_ID_ARROW_BUFFER, ArrowBuffer.data_ptr
                ],
                "data_ptr",
                _METH_NOARGS,
                "Return raw memory address of contiguous buffer.",
            )
        )
        ab_methods.append(
            _make_cfunc_def(
                _wrap_o_method[
                    ArrowBuffer, _TYPE_ID_ARROW_BUFFER, ArrowBuffer.get_item
                ],
                "get_item",
                _METH_O,
                "Return element at index.",
            )
        )
        ab_methods.append(
            _make_cfunc_def(
                _wrap_method_3[
                    ArrowBuffer, _TYPE_ID_ARROW_BUFFER, ArrowBuffer.slice_buffer
                ],
                "slice_buffer",
                _METH_VARARGS,
                "Return a sliced ArrowBuffer.",
            )
        )
        ab_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[
                    ArrowBuffer, _TYPE_ID_ARROW_BUFFER, ArrowBuffer.to_list
                ],
                "to_list",
                _METH_NOARGS,
                "Convert ArrowBuffer to a Python list.",
            )
        )
        ab_methods.append(
            _make_cfunc_def(
                _wrap_noargs_pyobj_method[ArrowBuffer.export_c_capsules],
                "export_c_capsules",
                _METH_NOARGS,
                "Export ('arrow_schema', 'arrow_array') PyCapsules.",
            )
        )
        ab_methods.append(
            _make_cfunc_def(
                _wrap_noargs_pyobj_method[ArrowBuffer.export_dlpack],
                "export_dlpack",
                _METH_NOARGS,
                "Export an unconsumed 'dltensor' DLPack PyCapsule.",
            )
        )
        ab_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[
                    ArrowBuffer, _TYPE_ID_ARROW_BUFFER, ArrowBuffer.dlpack_device
                ],
                "dlpack_device",
                _METH_NOARGS,
                "Return (device_type, device_id) DLPack residency tuple.",
            )
        )
        ab_methods.append(
            _make_kw_cfunc_def(
                _wrap_kw_method[ArrowBuffer.__dlpack__],
                "__dlpack__",
                _METH_VARARGS | _METH_KEYWORDS,
                "Export an unconsumed 'dltensor' DLPack PyCapsule.",
            )
        )
        ab_methods.append(
            _make_cfunc_def(
                _wrap_noargs_method[
                    ArrowBuffer,
                    _TYPE_ID_ARROW_BUFFER,
                    ArrowBuffer.__dlpack_device__,
                ],
                "__dlpack_device__",
                _METH_NOARGS,
                "Return (device_type, device_id) DLPack residency tuple.",
            )
        )
        var ab_slots = List[PyType_Slot]()
        ab_slots.append(
            PyType_Slot.tp_init(
                _tp_init_disallow[
                    "Use mostra.ArrowArray(...) or mojo_mostra.ArrowBuffer.from_py(...) to construct an ArrowBuffer."
                ]
            )
        )
        var ab_getbuf_fn: PyGetBufferProc = _arrow_buffer_getbuffer
        var ab_getbuf_opaque = Pointer(to=ab_getbuf_fn).unsafe_bitcast[
            OpaquePointer[MutUntrackedOrigin]
        ]()[]
        ab_slots.append(PyType_Slot(Py_bf_getbuffer, ab_getbuf_opaque))
        var ab_relbuf_fn: PyReleaseBufferProc = _arrow_buffer_releasebuffer
        var ab_relbuf_opaque = Pointer(to=ab_relbuf_fn).unsafe_bitcast[
            OpaquePointer[MutUntrackedOrigin]
        ]()[]
        ab_slots.append(PyType_Slot(Py_bf_releasebuffer, ab_relbuf_opaque))
        _register_dual_abi_type[ArrowBuffer, _TYPE_ID_ARROW_BUFFER](
            mod, "mojo_mostra.ArrowBuffer", "ArrowBuffer", ab_methods, ab_slots
        )

        return mod
    except e:
        abort(String("failed to create Python module: ", e))


@export
def PyInit_mojo_mostra() abi("C") -> PythonObject:
    """Initialize the CPython extension module for mojo_mostra.

    Returns:
        The initialized Python module object.
    """
    return _init_mojo_mostra_module()


struct TaskGroup(Movable, Writable):
    """Python-interoperable task group managing serial or parallel task pipelines."""

    comptime undefined = TaskGroup(-1)
    """Undefined group mode constant."""
    comptime Serial = TaskGroup(0)
    """Serial execution group mode constant."""
    comptime Parallel = TaskGroup(1)
    """Parallel execution group mode constant."""

    var mode: Int
    """Execution mode of the task group (-1: undefined, 0: serial, 1: parallel)."""
    var objects: List[PythonObject]
    """List of task PythonObjects in the group."""
    var _plan_kind: Int32
    """Precomputed dispatch plan tag (`_PLAN_ALL_NATIVE`, `_PLAN_ALL_PYTHON`, or `_PLAN_HYBRID`)."""
    var _plan_ops: List[_NativeOp]
    """Flattened compact native operations referenced by `_plan_entries`."""
    var _plan_entries: List[_PlanEntry]
    """Precomputed serial segments or parallel branches."""
    var _all_same_input_kind: Int32
    """Shared input kind across all native branches in `ALL_NATIVE` parallel mode, or `-1`."""

    def __init__(out self, task: PythonObject):
        """Construct a TaskGroup with a single initial task.

        Args:
            task: Initial Python task object.
        """
        self.mode = -1
        self.objects = [task]
        self._plan_kind = _PLAN_ALL_PYTHON
        self._plan_ops = List[_NativeOp]()
        self._plan_entries = List[_PlanEntry]()
        self._all_same_input_kind = -1
        self._rebuild_plan()

    def __init__(out self, mode: Int):
        """Construct an empty TaskGroup with a specific execution mode.

        Args:
            mode: Mode integer (0 for serial, 1 for parallel).
        """
        self.mode = mode
        self.objects = []
        self._plan_kind = _PLAN_ALL_PYTHON
        self._plan_ops = List[_NativeOp]()
        self._plan_entries = List[_PlanEntry]()
        self._all_same_input_kind = -1

    def copy(self, out o: Self):
        """Copy the TaskGroup.

        Returns:
            A cloned copy of this TaskGroup.
        """
        o = Self(mode=self.mode)
        o.objects = self.objects.copy()
        o._plan_kind = self._plan_kind
        o._plan_ops = self._plan_ops.copy()
        o._plan_entries = self._plan_entries.copy()
        o._all_same_input_kind = self._all_same_input_kind

    def is_pure_native_serial(self) -> Bool:
        """Return `True` if this group is a pure-native serial or single-stage chain.

        Returns:
            `True` when every child is a pure-native stage/serial group and mode is serial or undefined.
        """
        return (
            self._plan_kind == _PLAN_ALL_NATIVE
            and (
                self.mode == Self.Serial.mode
                or self.mode == Self.undefined.mode
            )
            and len(self._plan_ops) > 0
        )

    def _rebuild_plan(mut self):
        """Eagerly precompute the immutable execution plan for this TaskGroup."""
        self._plan_ops.clear()
        self._plan_entries.clear()
        self._all_same_input_kind = -1

        var count = len(self.objects)
        if count == 0:
            self._plan_kind = _PLAN_ALL_PYTHON
            return

        if self.mode == Self.Serial.mode or self.mode == Self.undefined.mode:
            var has_native = False
            var has_python = False
            var idx = 0
            while idx < count:
                var op_start = len(self._plan_ops)
                if _try_append_native_ops(self.objects[idx], self._plan_ops):
                    has_native = True
                    var next_idx = idx + 1
                    # Fuse maximal contiguous native runs at construction time
                    while next_idx < count:
                        if _try_append_native_ops(
                            self.objects[next_idx], self._plan_ops
                        ):
                            next_idx += 1
                        else:
                            break
                    var op_len = len(self._plan_ops) - op_start
                    var short_arith = True
                    for k in range(op_start, op_start + op_len):
                        if not self._plan_ops[k].is_short_pure_arith():
                            short_arith = False
                            break
                    self._plan_entries.append(
                        _PlanEntry(
                            _ENTRY_NATIVE_CHAIN,
                            Int32(idx),
                            Int32(op_start),
                            Int32(op_len),
                            self._plan_ops[op_start].input_kind(),
                            short_arith,
                        )
                    )
                    idx = next_idx
                else:
                    has_python = True
                    var entry_kind = (
                        _ENTRY_NESTED_GROUP if _is_nested_task_group(
                            self.objects[idx]
                        ) else _ENTRY_PY_CALLABLE
                    )
                    self._plan_entries.append(
                        _PlanEntry(
                            entry_kind,
                            Int32(idx),
                            0,
                            0,
                            NATIVE_KIND_INT64,
                            False,
                        )
                    )
                    idx += 1

            if has_native and not has_python:
                self._plan_kind = _PLAN_ALL_NATIVE
                self._all_same_input_kind = self._plan_entries[0].input_kind
            elif has_python and not has_native:
                self._plan_kind = _PLAN_ALL_PYTHON
            else:
                self._plan_kind = _PLAN_HYBRID
            return

        # Parallel mode: one entry per branch in self.objects
        var has_native = False
        var has_python = False
        var shared_kind: Int32 = -2
        for idx in range(count):
            var op_start = len(self._plan_ops)
            if _try_append_native_ops(self.objects[idx], self._plan_ops):
                has_native = True
                var op_len = len(self._plan_ops) - op_start
                var in_kind = self._plan_ops[op_start].input_kind()
                if shared_kind == -2:
                    shared_kind = in_kind
                elif shared_kind != in_kind:
                    shared_kind = -1
                var short_arith = True
                for k in range(op_start, op_start + op_len):
                    if not self._plan_ops[k].is_short_pure_arith():
                        short_arith = False
                        break
                self._plan_entries.append(
                    _PlanEntry(
                        _ENTRY_NATIVE_CHAIN,
                        Int32(idx),
                        Int32(op_start),
                        Int32(op_len),
                        in_kind,
                        short_arith,
                    )
                )
            else:
                has_python = True
                var entry_kind = (
                    _ENTRY_NESTED_GROUP if _is_nested_task_group(
                        self.objects[idx]
                    ) else _ENTRY_PY_CALLABLE
                )
                self._plan_entries.append(
                    _PlanEntry(
                        entry_kind,
                        Int32(idx),
                        0,
                        0,
                        NATIVE_KIND_INT64,
                        False,
                    )
                )

        if has_native and not has_python:
            self._plan_kind = _PLAN_ALL_NATIVE
            self._all_same_input_kind = shared_kind if shared_kind >= 0 else -1
        elif has_python and not has_native:
            self._plan_kind = _PLAN_ALL_PYTHON
        else:
            self._plan_kind = _PLAN_HYBRID

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise representation of this `TaskGroup`.

        Args:
            writer: Output writer.
        """
        writer.write(self.__repr__())

    def write_repr_to(self, mut writer: Some[Writer]):
        """Write a debug representation of this `TaskGroup`.

        Args:
            writer: Output writer.
        """
        writer.write(self.__repr__())

    def __repr__(self) -> String:
        """Return string representation of the TaskGroup.

        Returns:
            A string describing mode and contained tasks.
        """
        var objs = "[" + String(", ").join(self.objects) + "]"
        var mode = (
            "undefined" if self.mode
            == Self.undefined.mode else "Serial" if self.mode
            == Self.Serial.mode else "Parallel"
        )
        return String("TaskGroup(mode:", mode, ", objects:", objs, ")")

    def _append_parallel_or_single(
        mut self, t: PythonObject, mode: Int
    ) raises:
        if mode == Self.Parallel.mode:
            if case .some(rhs_ptr) = _dual_try_downcast[
                TaskGroup, _TYPE_ID_TASK_GROUP
            ](t):
                if rhs_ptr[].mode == Self.Parallel.mode:
                    for obj in rhs_ptr[].objects:
                        self.objects.append(obj)
                    return
        self.objects.append(t)

    def _add_task(mut self, t: PythonObject, mode: Int) raises:
        if self.mode == Self.undefined.mode:
            self.mode = mode

        if self.mode == mode:
            self._append_parallel_or_single(t, mode)
            self._rebuild_plan()
            return

        var new_group = TaskGroup(mode=mode)
        new_group.objects.append(
            _dual_alloc_mojo_obj[TaskGroup, _TYPE_ID_TASK_GROUP](self.copy())
        )
        new_group._append_parallel_or_single(t, mode)
        new_group._rebuild_plan()
        self = new_group^

    def _with_task(self, t: PythonObject, mode: Int) raises -> Self:
        var cloned = self.copy()
        cloned._add_task(t, mode)
        return cloned^

    @staticmethod
    def _build_exception_group(failed: List[PythonObject]) -> _CallResult:
        if len(failed) == 1:
            return _CallResult(error=failed[0])
        try:
            var builtins = Python.import_module("builtins")
            var py_errs = Python.list()
            for exc in failed:
                _ = py_errs.append(exc)
            var group = builtins.BaseExceptionGroup(
                "Parallel task failures", py_errs
            )
            return _CallResult(error=group^)
        except:
            return _CallResult(error=failed[0])

    def _call_parallel_all_native(self, msg: PythonObject) -> _CallResult:
        """Ultra-fast zero-Python-list path for `ALL_NATIVE` parallel fan-outs."""
        var count = len(self._plan_entries)
        var ops_base = self._plan_ops.unsafe_ptr().as_imm()

        # Deduplicated unboxing (1 unbox when all branches share input_kind)
        var has_kind_val = Array[Bool, 3](fill=False)
        var kind_vals = Array[NativeValue, 3](fill=NativeValue())

        if self._all_same_input_kind >= 0:
            var k = Int(self._all_same_input_kind)
            var unboxed = _unbox_for_native(msg, self._all_same_input_kind)
            if case .some(exc) = unboxed[1]:
                # Preserve PEP 654 per-branch exception semantics (count errors)
                if count == 1:
                    return _CallResult(error=exc)
                var failed = List[PythonObject](capacity=count)
                failed.append(exc)
                for _ in range(1, count):
                    var dup = _unbox_for_native(msg, self._all_same_input_kind)
                    if case .some(e2) = dup[1]:
                        failed.append(e2)
                return Self._build_exception_group(failed)
            has_kind_val[k] = True
            kind_vals[k] = unboxed[0]
        else:
            for idx in range(count):
                var k = Int(self._plan_entries[idx].input_kind)
                if not has_kind_val[k]:
                    var unboxed = _unbox_for_native(
                        msg, self._plan_entries[idx].input_kind
                    )
                    if case .some(_) = unboxed[1]:
                        # Mixed-kind partial unboxing failure: fall back to general
                        # parallel path so valid branches & per-branch errors match exactly.
                        return self._call_parallel_general(msg)
                    has_kind_val[k] = True
                    kind_vals[k] = unboxed[0]

        if count == 1:
            var e0 = self._plan_entries[0]
            var in0 = kind_vals[Int(e0.input_kind)]
            var eval0: _NativeEvalResult
            with _ConditionalGILReleased(Python()):
                eval0 = _eval_native_ops(
                    ops_base, Int(e0.op_start), Int(e0.op_len), in0
                )
            if eval0.status != 0:
                return _CallResult(error=_native_status_to_error(eval0.status))
            var boxed0 = _box_from_native(eval0.value)
            if case .some(exc) = boxed0.error:
                return _CallResult(error=exc)
            ref cpython = Python().cpython()
            var tp_ptr = cpython.PyTuple_New(1)
            if not tp_ptr:
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return _CallResult(error=PythonObject(from_owned=exc_ptr))
            var item0 = boxed0.value
            _ = cpython.PyTuple_SetItem(tp_ptr, 0, item0^.steal_data())
            return _CallResult(PythonObject(from_owned=tp_ptr))

        var pool = WorkStealingPool.global_pool()
        var entries_base = (
            self._plan_entries.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        var kind_vals_ptr = (
            kind_vals.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )

        if count <= _STACK_PAR_LIMIT:
            var res_arr = Array[_NativeEvalResult, _STACK_PAR_LIMIT](
                fill=_NativeEvalResult()
            )
            var par_ctx = _AllNativeParCtx(
                ops_base=ops_base.unsafe_origin_cast[ImmUntrackedOrigin](),
                entries_base=entries_base,
                kind_vals=kind_vals_ptr,
                res_base=res_arr.unsafe_ptr().unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
            )
            var par_ctx_opaque = (
                Pointer(to=par_ctx)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            with _ConditionalGILReleased(Python()):
                if count == 2:
                    pool[].fork_join[2, _all_native_branch_fn](par_ctx_opaque)
                elif count == 3:
                    pool[].fork_join[3, _all_native_branch_fn](par_ctx_opaque)
                elif count == 4:
                    pool[].fork_join[4, _all_native_branch_fn](par_ctx_opaque)
                else:
                    pool[].parallel_for[_all_native_range_fn](
                        count, 1, par_ctx_opaque
                    )
            keep(par_ctx)
            keep(kind_vals)
            keep(res_arr)
            keep(self)
            keep(msg)

            var has_err = False
            for idx in range(count):
                if res_arr[idx].status != 0:
                    has_err = True
                    break
            if has_err:
                var failed = List[PythonObject]()
                for idx in range(count):
                    if res_arr[idx].status != 0:
                        failed.append(
                            _native_status_to_error(res_arr[idx].status)
                        )
                return Self._build_exception_group(failed)

            ref cpython = Python().cpython()
            var tp_ptr = cpython.PyTuple_New(Py_ssize_t(count))
            if not tp_ptr:
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return _CallResult(error=PythonObject(from_owned=exc_ptr))
            for idx in range(count):
                var boxed = _box_from_native(res_arr[idx].value)
                if case .some(exc) = boxed.error:
                    _ = PythonObject(from_owned=tp_ptr)
                    return _CallResult(error=exc)
                var item = boxed.value
                _ = cpython.PyTuple_SetItem(
                    tp_ptr, Py_ssize_t(idx), item^.steal_data()
                )
            return _CallResult(PythonObject(from_owned=tp_ptr))

        # Heap path for count > 16
        var res_list = List[_NativeEvalResult](unsafe_uninit_length=count)
        var par_ctx = _AllNativeParCtx(
            ops_base=ops_base.unsafe_origin_cast[ImmUntrackedOrigin](),
            entries_base=entries_base,
            kind_vals=kind_vals_ptr,
            res_base=res_list.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
        )
        var par_ctx_opaque = (
            Pointer(to=par_ctx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        with _ConditionalGILReleased(Python()):
            pool[].parallel_for[_all_native_range_fn](
                count, 1, par_ctx_opaque
            )
        keep(par_ctx)
        keep(kind_vals)
        keep(self)
        keep(msg)
        keep(res_list)

        var has_err = False
        for idx in range(count):
            if res_list[idx].status != 0:
                has_err = True
                break
        if has_err:
            var failed = List[PythonObject]()
            for idx in range(count):
                if res_list[idx].status != 0:
                    failed.append(_native_status_to_error(res_list[idx].status))
            return Self._build_exception_group(failed)

        ref cpython = Python().cpython()
        var tp_ptr = cpython.PyTuple_New(Py_ssize_t(count))
        if not tp_ptr:
            var exc_ptr = cpython.PyErr_GetRaisedException()
            return _CallResult(error=PythonObject(from_owned=exc_ptr))
        for idx in range(count):
            var boxed = _box_from_native(res_list[idx].value)
            if case .some(exc) = boxed.error:
                _ = PythonObject(from_owned=tp_ptr)
                return _CallResult(error=exc)
            var item = boxed.value
            _ = cpython.PyTuple_SetItem(
                tp_ptr, Py_ssize_t(idx), item^.steal_data()
            )
        return _CallResult(PythonObject(from_owned=tp_ptr))

    def _call_parallel_general(self, msg: PythonObject) -> _CallResult:
        """Parallel dispatch for `ALL_PYTHON`, `HYBRID`, Arrow, or mixed-unbox-error groups."""
        var count = len(self._plan_entries)
        var values = List[PythonObject](length=count, fill=PythonObject())
        var errors = List[Optional[PythonObject]](length=count, fill=None)
        var native_inputs = List[NativeValue](
            length=count, fill=NativeValue()
        )
        var native_results = List[_NativeEvalResult](
            length=count, fill=_NativeEvalResult()
        )
        var arrow_inputs = List[ArrowBuffer](
            length=count, fill=ArrowBuffer()
        )
        var arrow_results = List[_ArrowEvalResult](
            length=count, fill=_ArrowEvalResult()
        )
        var is_arrow_branch = List[Bool](length=count, fill=False)
        var has_spawned = List[Bool](length=count, fill=False)
        var ops_base = self._plan_ops.unsafe_ptr().as_imm()

        for idx in range(count):
            var entry = self._plan_entries[idx]
            if entry.kind == _ENTRY_NATIVE_CHAIN:
                var valid_st = _validate_native_chain_kinds(
                    ops_base, Int(entry.op_start), Int(entry.op_len)
                )
                if valid_st != 0:
                    errors[idx] = _native_status_to_error(valid_st)
                    continue
                if _is_arrow_kind(entry.input_kind):
                    is_arrow_branch[idx] = True
                    var unboxed_arr = _unbox_for_arrow(msg, entry.input_kind)
                    if case .some(exc) = unboxed_arr[1]:
                        errors[idx] = exc
                    else:
                        arrow_inputs[idx] = unboxed_arr[0].copy()
                        has_spawned[idx] = True
                else:
                    var unboxed = _unbox_for_native(msg, entry.input_kind)
                    if case .some(exc) = unboxed[1]:
                        errors[idx] = exc
                    else:
                        native_inputs[idx] = unboxed[0]
                        has_spawned[idx] = True
            else:
                has_spawned[idx] = True

        var par_ctx = _GeneralParCtx(
            ops_base=ops_base.unsafe_origin_cast[ImmUntrackedOrigin](),
            entries_base=self._plan_entries.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUntrackedOrigin](),
            objects_base=self.objects.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUntrackedOrigin](),
            msg_ptr=Pointer(to=msg).as_imm().unsafe_origin_cast[
                ImmUntrackedOrigin
            ](),
            is_arrow_base=is_arrow_branch.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUntrackedOrigin](),
            has_spawned_base=has_spawned.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUntrackedOrigin](),
            native_inputs_base=native_inputs.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUntrackedOrigin](),
            native_results_base=native_results.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            arrow_inputs_base=arrow_inputs.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUntrackedOrigin](),
            arrow_results_base=arrow_results.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            values_base=values.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            errors_base=errors.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            nested_fn=_invoke_nested_group,
            py_fn=_invoke_py_callable,
        )
        var par_ctx_ptr = Pointer(to=par_ctx).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var par_ctx_opaque = par_ctx_ptr.unsafe_bitcast[NoneType]()
        var pool = WorkStealingPool.global_pool()

        with _ConditionalGILReleased(Python()):
            if count == 1:
                _general_exec_one(0, par_ctx_ptr)
            elif count == 2:
                pool[].fork_join[2, _general_branch_fn](par_ctx_opaque)
            elif count == 3:
                pool[].fork_join[3, _general_branch_fn](par_ctx_opaque)
            elif count == 4:
                pool[].fork_join[4, _general_branch_fn](par_ctx_opaque)
            else:
                pool[].parallel_for[_general_range_fn](
                    count, 1, par_ctx_opaque
                )

        # Keep buffers referenced by untracked pointers alive across parallel execution.
        keep(par_ctx)
        keep(self)
        keep(values)
        keep(errors)
        keep(native_inputs)
        keep(native_results)
        keep(arrow_inputs)
        keep(arrow_results)
        keep(is_arrow_branch)
        keep(has_spawned)
        keep(msg)

        # Box native outputs back to Python while holding the GIL
        for idx in range(count):
            if (
                self._plan_entries[idx].kind == _ENTRY_NATIVE_CHAIN
                and has_spawned[idx]
            ):
                if is_arrow_branch[idx]:
                    if arrow_results[idx].status != 0:
                        errors[idx] = _native_status_to_error(
                            arrow_results[idx].status
                        )
                    else:
                        var boxed_arr = _box_from_arrow(
                            arrow_results[idx].buffer.copy()
                        )
                        if case .some(exc) = boxed_arr.error:
                            errors[idx] = exc
                        else:
                            values[idx] = boxed_arr.value
                else:
                    if native_results[idx].status != 0:
                        errors[idx] = _native_status_to_error(
                            native_results[idx].status
                        )
                    else:
                        var boxed = _box_from_native(native_results[idx].value)
                        if case .some(exc) = boxed.error:
                            errors[idx] = exc
                        else:
                            values[idx] = boxed.value

        var failed = List[PythonObject]()
        for idx in range(count):
            if case .some(exc) = errors[idx]:
                failed.append(exc)

        if len(failed) > 0:
            return Self._build_exception_group(failed)

        ref cpython = Python().cpython()
        var tp_ptr = cpython.PyTuple_New(Py_ssize_t(count))
        if not tp_ptr:
            var exc_ptr = cpython.PyErr_GetRaisedException()
            return _CallResult(error=PythonObject(from_owned=exc_ptr))
        for idx in range(count):
            var item = values[idx]
            _ = cpython.PyTuple_SetItem(
                tp_ptr, Py_ssize_t(idx), item^.steal_data()
            )
        return _CallResult(PythonObject(from_owned=tp_ptr))

    def _eval_native_chain_entry(
        self, entry: _PlanEntry, msg: PythonObject
    ) -> _CallResult:
        """Evaluate a single `_ENTRY_NATIVE_CHAIN` (scalar or Arrow) in serial/undefined mode."""
        var ops_base = self._plan_ops.unsafe_ptr().as_imm()
        var valid_st = _validate_native_chain_kinds(
            ops_base, Int(entry.op_start), Int(entry.op_len)
        )
        if valid_st != 0:
            return _CallResult(error=_native_status_to_error(valid_st))

        if _is_arrow_kind(entry.input_kind):
            return _eval_arrow_py_input(
                ops_base, Int(entry.op_start), Int(entry.op_len), msg
            )

        var unboxed = _unbox_for_native(msg, entry.input_kind)
        if case .some(exc) = unboxed[1]:
            return _CallResult(error=exc)
        var eval_res: _NativeEvalResult
        if entry.all_short_arith:
            eval_res = _eval_native_ops(
                ops_base,
                Int(entry.op_start),
                Int(entry.op_len),
                unboxed[0],
            )
        else:
            with _ConditionalGILReleased(Python()):
                eval_res = _eval_native_ops(
                    ops_base,
                    Int(entry.op_start),
                    Int(entry.op_len),
                    unboxed[0],
                )
        if eval_res.status != 0:
            return _CallResult(error=_native_status_to_error(eval_res.status))
        return _box_from_native(eval_res.value)

    def _call_result(self, msg: PythonObject) -> _CallResult:
        var count = len(self.objects)
        if count == 0:
            return _CallResult(msg)

        if self.mode == Self.undefined.mode:
            if count != 1:
                return _CallResult(
                    error=_make_py_error("ValueError", "Group mode not set up")
                )
            var entry = self._plan_entries[0]
            if entry.kind == _ENTRY_NATIVE_CHAIN:
                return self._eval_native_chain_entry(entry, msg)
            if entry.kind == _ENTRY_NESTED_GROUP:
                return _invoke_nested_group(self.objects[0], msg)
            return _invoke_py_callable(self.objects[0], msg)

        if self.mode == Self.Serial.mode:
            var iv = msg
            var num_entries = len(self._plan_entries)
            for e_idx in range(num_entries):
                var entry = self._plan_entries[e_idx]
                if entry.kind == _ENTRY_NATIVE_CHAIN:
                    var res = self._eval_native_chain_entry(entry, iv)
                    if case .some(exc) = res.error:
                        return _CallResult(error=exc)
                    iv = res.value
                elif entry.kind == _ENTRY_NESTED_GROUP:
                    var res = _invoke_nested_group(
                        self.objects[Int(entry.obj_idx)], iv
                    )
                    if case .some(exc) = res.error:
                        return _CallResult(error=exc)
                    iv = res.value
                else:
                    var res = _invoke_py_callable(
                        self.objects[Int(entry.obj_idx)], iv
                    )
                    if case .some(exc) = res.error:
                        return _CallResult(error=exc)
                    iv = res.value
            return _CallResult(iv^)

        if self._plan_kind == _PLAN_ALL_NATIVE:
            var has_arrow = False
            for idx in range(len(self._plan_entries)):
                if _is_arrow_kind(self._plan_entries[idx].input_kind):
                    has_arrow = True
                    break
            if not has_arrow:
                return self._call_parallel_all_native(msg)
        return self._call_parallel_general(msg)

    @staticmethod
    def from_tasks(
        tasks: PythonObject, _mode: PythonObject
    ) raises -> PythonObject:
        """Construct a `TaskGroup` from a Python iterable of tasks in O(N).

        Args:
            tasks: Non-empty Python iterable of callables, `NativeStage`s, capsules, or `TaskGroup`s.
            _mode: Execution mode integer (`0` for serial, `1` for parallel).

        Returns:
            A new `TaskGroup` containing all tasks with its execution plan precomputed once.

        Raises:
            Error if `_mode` is not an int in `{0, 1}` or `tasks` is empty/not iterable.
        """
        ref cpython = Python().cpython()
        var mode_ptr = _mode._obj_ptr
        if _py_bool_check(mode_ptr) or not _py_long_check(mode_ptr):
            return _restore_python_exception(
                _make_py_error(
                    "TypeError",
                    "TaskGroup.from_tasks() mode must be an int (0 or 1)",
                )
            )
        var mode_raw = cpython.PyLong_AsSsize_t(mode_ptr)
        if mode_raw == Py_ssize_t(-1) and cpython.PyErr_Occurred():
            var exc_ptr = cpython.PyErr_GetRaisedException()
            return _restore_python_exception(PythonObject(from_owned=exc_ptr))
        var mode_val = Int(mode_raw)
        if mode_val != Self.Serial.mode and mode_val != Self.Parallel.mode:
            return _restore_python_exception(
                _make_py_error(
                    "ValueError",
                    "TaskGroup.from_tasks() mode must be 0 (serial) or 1 (parallel)",
                )
            )

        var iter_ptr = cpython.PyObject_GetIter(tasks._obj_ptr)
        if not iter_ptr:
            return PythonObject(from_owned=PyObjectPtr())
        var iter_obj = PythonObject(from_owned=iter_ptr)

        var grp = TaskGroup(mode=mode_val)
        while True:
            var item_ptr = cpython.PyIter_Next(iter_obj._obj_ptr)
            if not item_ptr:
                if cpython.PyErr_Occurred():
                    return PythonObject(from_owned=PyObjectPtr())
                break
            var item_obj = PythonObject(from_owned=item_ptr)
            grp._append_parallel_or_single(item_obj, mode_val)

        if len(grp.objects) == 0:
            return _restore_python_exception(
                _make_py_error(
                    "ValueError",
                    "TaskGroup.from_tasks() requires at least one task",
                )
            )
        grp._rebuild_plan()
        return _dual_alloc_mojo_obj[TaskGroup, _TYPE_ID_TASK_GROUP](grp^)

    @staticmethod
    def is_pure_native(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Return `True` if this `TaskGroup` is a pure-native serial chain.

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python `bool` indicating whether `map_list` can execute this group GIL-free.

        Raises:
            Error if Python bool conversion fails.
        """
        return PythonObject(self_ptr[].is_pure_native_serial())

    @staticmethod
    def map_list(
        self_ptr: Pointer[Self, MutAnyOrigin],
        items: PythonObject,
        max_concurrency: PythonObject,
    ) raises -> PythonObject:
        """Execute a pure-native serial `TaskGroup` over a Python iterable completely GIL-free.

        Args:
            self_ptr: Pointer to self.
            items: Python iterable of scalar inputs matching the chain's first stage ABI kind.
            max_concurrency: Maximum concurrent workers (`0` = default core count, `1` = sequential).

        Returns:
            Python `list` of transformed outputs in input order.

        Raises:
            Error if this group is not a pure-native serial chain or execution fails.
        """
        if not self_ptr[].is_pure_native_serial():
            return _restore_python_exception(
                _make_py_error(
                    "TypeError",
                    "TaskGroup.map_list() requires a pure-native serial TaskGroup",
                )
            )
        var all_short = self_ptr[]._plan_entries[0].all_short_arith
        var out = _map_native_ops_py(
            self_ptr[]._plan_ops, all_short, items, max_concurrency
        )
        keep(self_ptr[])
        return out^

    @staticmethod
    def py_init(
        out self: Self, args: PythonObject, kwargs: PythonObject
    ) raises:
        """Initialize from Python arguments.

        Args:
            args: Positional Python arguments.
            kwargs: Keyword Python arguments.

        Returns:
            The initialized TaskGroup.

        Raises:
            Error if invalid arguments are passed.
        """
        var has_kwargs = Bool(kwargs._obj_ptr)
        var n_kwargs = len(kwargs) if has_kwargs else 0
        var n_args = len(args)
        var task_obj: PythonObject
        if n_args == 1 and n_kwargs == 0:
            task_obj = args[0]
        elif n_args == 0 and n_kwargs == 1 and PythonObject("task") in kwargs:
            task_obj = kwargs[PythonObject("task")]
        else:
            raise "TaskGroup() takes exactly 1 argument ('task')"

        self = Self(task=task_obj)

    @staticmethod
    def with_task(
        self_ptr: Pointer[Self, MutAnyOrigin],
        t: PythonObject,
        _mode: PythonObject,
    ) raises -> PythonObject:
        """Return a new TaskGroup with `t` added, without mutating `self`.

        Args:
            self_ptr: Pointer to self.
            t: Python task to add.
            _mode: Mode integer (0 for serial, 1 for parallel).

        Returns:
            A new TaskGroup PythonObject containing the appended task.

        Raises:
            Error if task addition fails or `_mode` is not an int in `{0, 1}`.
        """
        ref cpython = Python().cpython()
        var mode_ptr = _mode._obj_ptr
        if _py_bool_check(mode_ptr) or not _py_long_check(mode_ptr):
            return _restore_python_exception(
                _make_py_error(
                    "TypeError",
                    "TaskGroup.with_task() mode must be an int (0 or 1)",
                )
            )
        var mode_raw = cpython.PyLong_AsSsize_t(mode_ptr)
        if mode_raw == Py_ssize_t(-1) and cpython.PyErr_Occurred():
            var exc_ptr = cpython.PyErr_GetRaisedException()
            return _restore_python_exception(PythonObject(from_owned=exc_ptr))
        var mode_val = Int(mode_raw)
        if mode_val != Self.Serial.mode and mode_val != Self.Parallel.mode:
            return _restore_python_exception(
                _make_py_error(
                    "ValueError",
                    "TaskGroup.with_task() mode must be 0 (serial) or 1 (parallel)",
                )
            )
        var next_group = self_ptr[]._with_task(t, mode_val)
        return _dual_alloc_mojo_obj[TaskGroup, _TYPE_ID_TASK_GROUP](next_group^)

    @staticmethod
    def call(
        self_ptr: Pointer[Self, MutAnyOrigin], v: PythonObject
    ) raises -> PythonObject:
        """Invoke the task group from Python.

        Args:
            self_ptr: Pointer to self.
            v: Input argument.

        Returns:
            Output from group execution.

        Raises:
            Error if execution fails.
        """
        var res = self_ptr[]._call_result(v)
        if case .some(exc) = res.error:
            return _restore_python_exception(exc)
        return res.value

    @staticmethod
    def get_mode(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Return this task group's mode integer to Python.

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python int (`-1` undefined, `0` serial, `1` parallel).

        Raises:
            Error if Python conversion fails.
        """
        return PythonObject(self_ptr[].mode)

    @staticmethod
    def get_tasks(
        self_ptr: Pointer[Self, MutAnyOrigin]
    ) raises -> PythonObject:
        """Return a shallow Python list of tasks stored in this group.

        Args:
            self_ptr: Pointer to self.

        Returns:
            Python list of child task objects and nested `TaskGroup`s.

        Raises:
            Error if Python list construction fails.
        """
        var out = Python.list()
        for obj in self_ptr[].objects:
            _ = out.append(obj)
        return out^
