"""PEP 3118 Python Buffer Protocol and DLPack v0.8/v1.0 zero-copy C-ABI helpers."""

from std.ffi import _Global, c_char, c_int
from std.memory import OpaquePointer, unsafe_memcpy
from std.memory.alloc import Layout, ThinAllocation, alloc, dealloc
from std.python import Python, PythonObject
from std.python._cpython import GILAcquired, Py_ssize_t, PyObjectPtr
from std.sys.info import size_of


# ===----------------------------------------------------------------------=== #
# PEP 3118 Buffer Protocol Constants & C-ABI Layout
# ===----------------------------------------------------------------------=== #

comptime PyBUF_SIMPLE: c_int = 0
"""Buffer request flag for simple contiguous byte-level access."""
comptime PyBUF_WRITABLE: c_int = 0x0001
"""Buffer request flag requiring writable access."""
comptime PyBUF_FORMAT: c_int = 0x0004
"""Buffer request flag requesting PEP 3118 format string metadata."""
comptime PyBUF_ND: c_int = 0x0008
"""Buffer request flag requesting `ndim` and `shape` metadata."""
comptime PyBUF_STRIDES: c_int = 0x0010 | PyBUF_ND
"""Buffer request flag requesting `strides` metadata."""
comptime PyBUF_C_CONTIGUOUS: c_int = 0x0020 | PyBUF_STRIDES
"""Buffer request flag requiring C-contiguous layout."""
comptime PyBUF_F_CONTIGUOUS: c_int = 0x0040 | PyBUF_STRIDES
"""Buffer request flag requiring Fortran-contiguous layout."""
comptime PyBUF_ANY_CONTIGUOUS: c_int = 0x0080 | PyBUF_STRIDES
"""Buffer request flag requiring either C- or Fortran-contiguous layout."""
comptime PyBUF_INDIRECT: c_int = 0x0100 | PyBUF_STRIDES
"""Buffer request flag allowing indirect `suboffsets`."""
comptime PyBUF_RECORDS_RO: c_int = PyBUF_STRIDES | PyBUF_FORMAT
"""Read-only strided buffer request with format metadata."""
comptime PyBUF_FULL_RO: c_int = PyBUF_INDIRECT | PyBUF_FORMAT
"""Full read-only buffer request matching CPython `memoryview`."""

comptime Py_bf_getbuffer: c_int = 1
"""CPython `PyType_Slot` ID for `bf_getbuffer` (`Py_bf_getbuffer`)."""
comptime Py_bf_releasebuffer: c_int = 2
"""CPython `PyType_Slot` ID for `bf_releasebuffer` (`Py_bf_releasebuffer`)."""

comptime BUF_DTYPE_FLOAT64: Int32 = 0
"""Normalized buffer dtype tag for IEEE-754 `float64`."""
comptime BUF_DTYPE_INT64: Int32 = 1
"""Normalized buffer dtype tag for signed `int64`."""
comptime BUF_DTYPE_FLOAT32: Int32 = 2
"""Normalized buffer dtype tag for IEEE-754 `float32`."""
comptime BUF_DTYPE_INT32: Int32 = 3
"""Normalized buffer dtype tag for signed `int32`."""

comptime _FMT_FLOAT64 = StaticString("d\0")
comptime _FMT_INT64 = StaticString("l\0")
comptime _EMPTY_BUF_SENTINEL = StaticString("\0")


comptime PyGetBufferProc = def(
    PyObjectPtr,
    Pointer[Py_buffer, MutUntrackedOrigin],
    c_int,
) thin abi("C") -> c_int
"""C-ABI callback signature for CPython `getbufferproc`."""

comptime PyReleaseBufferProc = def(
    PyObjectPtr,
    Pointer[Py_buffer, MutUntrackedOrigin],
) thin abi("C") -> None
"""C-ABI callback signature for CPython `releasebufferproc`."""


@fieldwise_init
struct Py_buffer(Copyable, Defaultable, Movable):
    """Exact 64-bit C-ABI layout matching CPython's `Py_buffer` (80 bytes)."""

    var buf: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Pointer to the start of the logical buffer memory."""
    var obj: PyObjectPtr
    """Owned reference to the exporting Python object."""
    var len: Py_ssize_t
    """Total byte length (`num_elements * itemsize`)."""
    var itemsize: Py_ssize_t
    """Byte size of a single element."""
    var readonly: c_int
    """Non-zero if the buffer is read-only."""
    var ndim: c_int
    """Number of dimensions."""
    var format: Optional[Pointer[c_char, ImmUntrackedOrigin]]
    """Optional null-terminated PEP 3118 format string."""
    var shape: Optional[Pointer[Py_ssize_t, MutUntrackedOrigin]]
    """Optional pointer to `ndim`-element shape array."""
    var strides: Optional[Pointer[Py_ssize_t, MutUntrackedOrigin]]
    """Optional pointer to `ndim`-element byte-strides array."""
    var suboffsets: Optional[Pointer[Py_ssize_t, MutUntrackedOrigin]]
    """Optional pointer to `ndim`-element suboffsets array."""
    var internal: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Exporter-private allocation released by `bf_releasebuffer`."""

    def __init__(out self):
        """Construct a zero-initialized `Py_buffer`."""
        comptime assert (
            size_of[Py_buffer]() == 80
        ), "Py_buffer C-ABI layout must be 80 bytes on 64-bit targets"
        self.buf = None
        self.obj = PyObjectPtr()
        self.len = 0
        self.itemsize = 0
        self.readonly = 0
        self.ndim = 0
        self.format = None
        self.shape = None
        self.strides = None
        self.suboffsets = None
        self.internal = None


@fieldwise_init
struct _ExportedBufMeta(Copyable, Defaultable, Movable):
    """Heap-allocated 1D shape/stride pair stored in `Py_buffer.internal`."""

    var shape0: Py_ssize_t
    var stride0: Py_ssize_t

    def __init__(out self):
        self.shape0 = 0
        self.stride0 = 0


# ===----------------------------------------------------------------------=== #
# DLPack v0.8 / v1.0 Constants & C-ABI Layouts
# ===----------------------------------------------------------------------=== #

comptime kDLCPU: Int32 = 1
"""DLPack device type for host CPU memory."""
comptime kDLCUDA: Int32 = 2
"""DLPack device type for NVIDIA CUDA device memory."""
comptime kDLCUDAHost: Int32 = 3
"""DLPack device type for pinned CUDA host memory."""
comptime kDLMetal: Int32 = 8
"""DLPack device type for Apple Metal device memory."""
comptime kDLROCM: Int32 = 10
"""DLPack device type for AMD ROCm device memory."""
comptime kDLCUDAManaged: Int32 = 13
"""DLPack device type for CUDA unified/managed memory."""

comptime kDLInt: UInt8 = 0
"""DLPack data type code for signed integers."""
comptime kDLUInt: UInt8 = 1
"""DLPack data type code for unsigned integers."""
comptime kDLFloat: UInt8 = 2
"""DLPack data type code for IEEE-754 floating-point values."""

comptime DLPACK_CAPSULE_NAME = StaticString("dltensor")
"""Standard PyCapsule name for an unconsumed DLPack `DLManagedTensor`."""
comptime DLPACK_USED_CAPSULE_NAME = StaticString("used_dltensor\0")
"""Immortal null-terminated PyCapsule name assigned upon DLPack consumption."""


@fieldwise_init
struct DLDevice(Copyable, Defaultable, Movable, TrivialRegisterPassable):
    """C-ABI layout matching DLPack `DLDevice` (8 bytes)."""

    var device_type: Int32
    """DLPack device kind (`kDLCPU = 1`, `kDLCUDA = 2`, `kDLMetal = 8`, etc.)."""
    var device_id: Int32
    """Zero-based device ordinal."""

    def __init__(out self):
        """Construct a default CPU `DLDevice(kDLCPU, 0)`."""
        comptime assert (
            size_of[DLDevice]() == 8
        ), "DLDevice C-ABI layout must be 8 bytes"
        self.device_type = kDLCPU
        self.device_id = 0


@fieldwise_init
struct DLDataType(Copyable, Defaultable, Movable, TrivialRegisterPassable):
    """C-ABI layout matching DLPack `DLDataType` (4 bytes)."""

    var code: UInt8
    """Type category (`kDLInt = 0`, `kDLUInt = 1`, `kDLFloat = 2`)."""
    var bits: UInt8
    """Bit width per lane (e.g. `32` or `64`)."""
    var lanes: UInt16
    """Number of SIMD lanes (`1` for scalar elements)."""

    def __init__(out self):
        """Construct a default `float64` `DLDataType`."""
        comptime assert (
            size_of[DLDataType]() == 4
        ), "DLDataType C-ABI layout must be 4 bytes"
        self.code = kDLFloat
        self.bits = 64
        self.lanes = 1


@fieldwise_init
struct DLTensor(Copyable, Defaultable, Movable):
    """C-ABI layout matching DLPack `DLTensor` (48 bytes, zero padding after `ndim`)."""

    var data: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Base data pointer (combined with `byte_offset`)."""
    var device: DLDevice
    """Memory residency device descriptor."""
    var ndim: Int32
    """Number of tensor dimensions."""
    var dtype: DLDataType
    """Element scalar/vector data type."""
    var shape: Optional[Pointer[Int64, MutUntrackedOrigin]]
    """Pointer to `ndim`-element shape array."""
    var strides: Optional[Pointer[Int64, MutUntrackedOrigin]]
    """Optional pointer to `ndim`-element element-strides array (`None` = compact)."""
    var byte_offset: UInt64
    """Byte offset added to `data`."""

    def __init__(out self):
        """Construct a zero-initialized `DLTensor`."""
        comptime assert (
            size_of[DLTensor]() == 48
        ), "DLTensor C-ABI layout must be 48 bytes"
        self.data = None
        self.device = DLDevice()
        self.ndim = 0
        self.dtype = DLDataType()
        self.shape = None
        self.strides = None
        self.byte_offset = 0


comptime DLManagedTensorDeleter = def(
    Pointer[DLManagedTensor, MutUntrackedOrigin]
) thin abi("C") -> None
"""C-ABI deleter callback signature for `DLManagedTensor`."""


@fieldwise_init
struct DLManagedTensor(Copyable, Defaultable, Movable):
    """C-ABI layout matching DLPack `DLManagedTensor` (64 bytes)."""

    var dl_tensor: DLTensor
    """Embedded tensor descriptor."""
    var manager_ctx: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Producer-private context keeping backing storage alive."""
    var deleter: Optional[OpaquePointer[MutUntrackedOrigin]]
    """Producer callback (`void (*)(DLManagedTensor*)`) invoked on tensor release."""

    def __init__(out self):
        """Construct a zero-initialized `DLManagedTensor`."""
        comptime assert (
            size_of[DLManagedTensor]() == 64
        ), "DLManagedTensor C-ABI layout must be 64 bytes"
        self.dl_tensor = DLTensor()
        self.manager_ctx = None
        self.deleter = None

    @staticmethod
    def invoke_deleter(self_ptr: Pointer[Self, MutUntrackedOrigin]):
        """Invoke `self_ptr[].deleter` if non-NULL.

        Args:
            self_ptr: Heap pointer to the `DLManagedTensor` to release.
        """
        if case .some(raw_del) = self_ptr[].deleter:
            var del_fn = Pointer(to=raw_del).unsafe_bitcast[
                DLManagedTensorDeleter
            ]()[]
            del_fn(self_ptr)


@fieldwise_init
struct _DLPackExportCtx(Copyable, Defaultable, Movable):
    """Owner reference and 1D shape/stride metadata for an exported `DLManagedTensor`."""

    var owner_py_obj: PyObjectPtr
    var shape0: Int64
    var stride0: Int64

    def __init__(out self):
        self.owner_py_obj = PyObjectPtr()
        self.shape0 = 0
        self.stride0 = 1


# ===----------------------------------------------------------------------=== #
# Dynamic CPython Buffer & PyCapsule Symbol Cache
# ===----------------------------------------------------------------------=== #

comptime _PyObjectCheckBufferFn = def(PyObjectPtr) thin abi("C") -> c_int
comptime _PyObjectGetBufferFn = def(
    PyObjectPtr, Pointer[Py_buffer, MutUntrackedOrigin], c_int
) thin abi("C") -> c_int
comptime _PyBufferReleaseFn = def(
    Pointer[Py_buffer, MutUntrackedOrigin]
) thin abi("C") -> None
comptime _PyCapsuleIsValidFn = def(
    PyObjectPtr, Optional[Pointer[c_char, ImmUntrackedOrigin]]
) thin abi("C") -> c_int
comptime _PyCapsuleSetNameFn = def(
    PyObjectPtr, Optional[Pointer[c_char, ImmUntrackedOrigin]]
) thin abi("C") -> c_int
comptime _PyCapsuleGetNameFn = def(
    PyObjectPtr
) thin abi("C") -> Optional[Pointer[c_char, ImmUntrackedOrigin]]
comptime _PySetRaisedExcFn = def(PyObjectPtr) thin abi("C") -> None
comptime _PyCallOneArgFn = def(PyObjectPtr, PyObjectPtr) thin abi("C") -> PyObjectPtr


def _dummy_check_buffer(obj: PyObjectPtr) abi("C") -> c_int:
    return 0


def _dummy_get_buffer(
    obj: PyObjectPtr,
    view: Pointer[Py_buffer, MutUntrackedOrigin],
    flags: c_int,
) abi("C") -> c_int:
    return -1


def _dummy_release_buffer(
    view: Pointer[Py_buffer, MutUntrackedOrigin]
) abi("C"):
    pass


def _dummy_capsule_is_valid(
    cap: PyObjectPtr, name: Optional[Pointer[c_char, ImmUntrackedOrigin]]
) abi("C") -> c_int:
    return 0


def _dummy_capsule_set_name(
    cap: PyObjectPtr, name: Optional[Pointer[c_char, ImmUntrackedOrigin]]
) abi("C") -> c_int:
    return -1


def _dummy_capsule_get_name(
    cap: PyObjectPtr,
) abi("C") -> Optional[Pointer[c_char, ImmUntrackedOrigin]]:
    return None


def _dummy_set_raised_exc(exc: PyObjectPtr) abi("C"):
    pass


def _dummy_call_one_arg(a: PyObjectPtr, b: PyObjectPtr) abi("C") -> PyObjectPtr:
    return PyObjectPtr()


struct _BufDlpackCapi(Movable):
    """Cached CPython buffer-protocol and PyCapsule C-API function pointers."""

    var has_buffer_api: Bool
    var check_buffer: _PyObjectCheckBufferFn
    var get_buffer: _PyObjectGetBufferFn
    var release_buffer: _PyBufferReleaseFn
    var has_capsule_is_valid: Bool
    var capsule_is_valid: _PyCapsuleIsValidFn
    var has_capsule_set_name: Bool
    var capsule_set_name: _PyCapsuleSetNameFn
    var has_capsule_get_name: Bool
    var capsule_get_name: _PyCapsuleGetNameFn
    var has_set_raised_exc: Bool
    var set_raised_exc: _PySetRaisedExcFn
    var has_call_one_arg: Bool
    var call_one_arg: _PyCallOneArgFn

    def __init__(out self):
        ref cpython = Python().cpython()
        var dl = cpython.lib.borrow()
        if (
            dl.check_symbol("PyObject_CheckBuffer")
            and dl.check_symbol("PyObject_GetBuffer")
            and dl.check_symbol("PyBuffer_Release")
        ):
            self.has_buffer_api = True
            self.check_buffer = dl.get_function[_PyObjectCheckBufferFn](
                "PyObject_CheckBuffer"
            )
            self.get_buffer = dl.get_function[_PyObjectGetBufferFn](
                "PyObject_GetBuffer"
            )
            self.release_buffer = dl.get_function[_PyBufferReleaseFn](
                "PyBuffer_Release"
            )
        else:
            self.has_buffer_api = False
            self.check_buffer = _dummy_check_buffer
            self.get_buffer = _dummy_get_buffer
            self.release_buffer = _dummy_release_buffer

        if dl.check_symbol("PyCapsule_IsValid"):
            self.has_capsule_is_valid = True
            self.capsule_is_valid = dl.get_function[_PyCapsuleIsValidFn](
                "PyCapsule_IsValid"
            )
        else:
            self.has_capsule_is_valid = False
            self.capsule_is_valid = _dummy_capsule_is_valid

        if dl.check_symbol("PyCapsule_SetName"):
            self.has_capsule_set_name = True
            self.capsule_set_name = dl.get_function[_PyCapsuleSetNameFn](
                "PyCapsule_SetName"
            )
        else:
            self.has_capsule_set_name = False
            self.capsule_set_name = _dummy_capsule_set_name

        if dl.check_symbol("PyCapsule_GetName"):
            self.has_capsule_get_name = True
            self.capsule_get_name = dl.get_function[_PyCapsuleGetNameFn](
                "PyCapsule_GetName"
            )
        else:
            self.has_capsule_get_name = False
            self.capsule_get_name = _dummy_capsule_get_name

        if dl.check_symbol("PyErr_SetRaisedException"):
            self.has_set_raised_exc = True
            self.set_raised_exc = dl.get_function[_PySetRaisedExcFn](
                "PyErr_SetRaisedException"
            )
        else:
            self.has_set_raised_exc = False
            self.set_raised_exc = _dummy_set_raised_exc

        if dl.check_symbol("PyObject_CallOneArg"):
            self.has_call_one_arg = True
            self.call_one_arg = dl.get_function[_PyCallOneArgFn](
                "PyObject_CallOneArg"
            )
        else:
            self.has_call_one_arg = False
            self.call_one_arg = _dummy_call_one_arg


def _init_buf_dlpack_capi() -> _BufDlpackCapi:
    return _BufDlpackCapi()


comptime _BUF_DLPACK_CAPI = _Global[
    StorageType=_BufDlpackCapi,
    "MOSTRA_BUF_DLPACK_CAPI",
    _init_buf_dlpack_capi,
]


def _restore_exc_ptr(exc_ptr: PyObjectPtr):
    if not Bool(exc_ptr):
        Python().cpython().PyErr_Clear()
        return
    try:
        var capi = _BUF_DLPACK_CAPI.get_or_create_ptr()
        if capi[].has_set_raised_exc:
            capi[].set_raised_exc(exc_ptr)
            return
    except:
        pass
    ref cpython = Python().cpython()
    var exc_type = cpython.PyObject_Type(exc_ptr)
    var restore_fn = cpython.lib.borrow().get_function[
        def(PyObjectPtr, PyObjectPtr, PyObjectPtr) thin abi("C") -> None
    ]("PyErr_Restore")
    restore_fn(exc_type, exc_ptr, PyObjectPtr())


def _make_err(exc_name: String, message: String) -> PythonObject:
    ref cpython = Python().cpython()
    var exc_type: PyObjectPtr
    if exc_name == "TypeError":
        exc_type = cpython.get_error_global("PyExc_TypeError")
    elif exc_name == "ValueError":
        exc_type = cpython.get_error_global("PyExc_ValueError")
    elif exc_name == "BufferError":
        exc_type = cpython.get_error_global("PyExc_BufferError")
    else:
        exc_type = cpython.get_error_global("PyExc_RuntimeError")

    var msg_ptr = cpython.PyUnicode_DecodeUTF8(message)
    if Bool(msg_ptr):
        var msg_obj = PythonObject(from_owned=msg_ptr)
        try:
            var capi = _BUF_DLPACK_CAPI.get_or_create_ptr()
            if capi[].has_call_one_arg:
                var exc_ptr = capi[].call_one_arg(exc_type, msg_obj._obj_ptr)
                if Bool(exc_ptr):
                    return PythonObject(from_owned=exc_ptr)
                var raised_ptr = cpython.PyErr_GetRaisedException()
                if Bool(raised_ptr):
                    return PythonObject(from_owned=raised_ptr)
        except:
            pass
    var msg_copy = message
    cpython.PyErr_SetString(exc_type, msg_copy.as_c_string_span().ptr())
    var fallback_ptr = cpython.PyErr_GetRaisedException()
    if Bool(fallback_ptr):
        return PythonObject(from_owned=fallback_ptr)
    return PythonObject(from_owned=PyObjectPtr())


def _cstr_eq(
    ptr: Optional[Pointer[c_char, ImmUntrackedOrigin]],
    expected: StaticString,
) -> Bool:
    if case .some(p) = ptr:
        var exp_bytes = expected.as_bytes()
        var n = len(exp_bytes)
        for i in range(n):
            if UInt8(p[unsafe_offset=i]) != exp_bytes[i]:
                return False
        return UInt8(p[unsafe_offset=n]) == 0
    return False


def _release_py_buffer_ptr_safe(
    view_ptr: Pointer[Py_buffer, MutUntrackedOrigin]
):
    """Release and deallocate a heap `Py_buffer` while holding the GIL / `PyThreadState`."""
    ref cpython = Python().cpython()
    try:
        var capi = _BUF_DLPACK_CAPI.get_or_create_ptr()
        if capi[].has_buffer_api:
            var release_fn = capi[].release_buffer
            if cpython.PyGILState_Check():
                release_fn(view_ptr)
            else:
                with GILAcquired(Python()):
                    release_fn(view_ptr)
    except:
        pass
    dealloc(
        ThinAllocation(unsafe_owned_ptr=view_ptr).unsafe_with_layout(
            Layout[Py_buffer].single()
        )
    )


# ===----------------------------------------------------------------------=== #
# PEP 3118 Consumer RAII Guard & Exporter Helpers
# ===----------------------------------------------------------------------=== #


def has_buffer_protocol(obj: PythonObject) -> Bool:
    """Return `True` if `obj` supports the CPython Buffer Protocol (PEP 3118).

    Must be called while holding the GIL / a valid `PyThreadState`.

    Args:
        obj: Python object to inspect.

    Returns:
        `True` if `PyObject_CheckBuffer` returns non-zero.
    """
    if not Bool(obj._obj_ptr):
        return False
    try:
        var capi = _BUF_DLPACK_CAPI.get_or_create_ptr()
        if not capi[].has_buffer_api:
            return False
        return capi[].check_buffer(obj._obj_ptr) != 0
    except:
        return False


def _parse_pep3118_format(
    fmt_opt: Optional[Pointer[c_char, ImmUntrackedOrigin]],
    itemsize: Int,
) -> Tuple[Int32, Bool]:
    """Parse a 1D numeric PEP 3118 format string into `(dtype_kind, ok)`."""
    if not fmt_opt:
        return (BUF_DTYPE_FLOAT64, False)
    var p = fmt_opt.value()
    var b0 = UInt8(p[unsafe_offset=0])
    if b0 == 0:
        return (BUF_DTYPE_FLOAT64, False)

    var code_byte: UInt8
    var term_byte: UInt8
    # Allow native little-endian / standard-size prefixes ('<', '=', '@')
    if (
        b0 == UInt8(ord("<"))
        or b0 == UInt8(ord("="))
        or b0 == UInt8(ord("@"))
    ):
        code_byte = UInt8(p[unsafe_offset=1])
        term_byte = UInt8(p[unsafe_offset=2]) if code_byte != 0 else UInt8(1)
    else:
        code_byte = b0
        term_byte = UInt8(p[unsafe_offset=1])

    if term_byte != 0:
        return (BUF_DTYPE_FLOAT64, False)
    if code_byte == UInt8(ord("d")) and itemsize == 8:
        return (BUF_DTYPE_FLOAT64, True)
    if code_byte == UInt8(ord("f")) and itemsize == 4:
        return (BUF_DTYPE_FLOAT32, True)
    if (
        code_byte == UInt8(ord("q")) or code_byte == UInt8(ord("l"))
    ) and itemsize == 8:
        return (BUF_DTYPE_INT64, True)
    return (BUF_DTYPE_FLOAT64, False)


struct _PyBufferView(Movable):
    """RAII guard holding an acquired 1D C-contiguous PEP 3118 `Py_buffer`.

    Guarantees `PyBuffer_Release` executes only while the GIL / `PyThreadState`
    is held (even when destroyed on early-return or error unwinding paths).
    """

    var _view_ptr: Optional[Pointer[Py_buffer, MutUntrackedOrigin]]
    var _len: Int
    var _dtype_kind: Int32

    def __init__(out self):
        """Construct an inactive empty `_PyBufferView`."""
        self._view_ptr = None
        self._len = 0
        self._dtype_kind = BUF_DTYPE_FLOAT64

    def __deinit__(deinit self):
        """Release the acquired `Py_buffer` while holding the GIL / `PyThreadState`."""
        if case .some(vp) = self._view_ptr:
            _release_py_buffer_ptr_safe(vp)

    def release(mut self):
        """Explicitly release the underlying `Py_buffer` under the GIL."""
        if case .some(vp_ref) = self._view_ptr:
            var vp = vp_ref
            self._view_ptr = None
            _release_py_buffer_ptr_safe(vp)

    def acquire(
        mut self,
        obj: PythonObject,
    ) -> Tuple[Bool, Optional[PythonObject]]:
        """Acquire and validate a 1D C-contiguous buffer view from `obj` in place.

        Must be called while holding the GIL / a valid `PyThreadState`.

        Args:
            obj: Python object implementing PEP 3118 / PEP 688.

        Returns:
            `(True, None)` on success, `(False, None)` if `obj` does not support
            the buffer protocol, or `(False, exc)` on acquisition/validation error.
        """
        comptime assert (
            size_of[Py_buffer]() == 80
        ), "Py_buffer C-ABI layout must be 80 bytes on 64-bit targets"
        self.release()
        ref cpython = Python().cpython()
        var capi: Pointer[_BufDlpackCapi, MutUntrackedOrigin]
        try:
            capi = _BUF_DLPACK_CAPI.get_or_create_ptr()
        except e:
            return (False, _make_err("RuntimeError", String(e)))

        if not capi[].has_buffer_api or not Bool(obj._obj_ptr):
            return (False, None)
        if capi[].check_buffer(obj._obj_ptr) == 0:
            return (False, None)

        var view_alloc = alloc(Layout[Py_buffer].single())
        var view_ptr = view_alloc^.unsafe_leak()
        view_ptr.write(Py_buffer())

        var rc = capi[].get_buffer(obj._obj_ptr, view_ptr, PyBUF_FULL_RO)
        if rc != 0:
            dealloc(
                ThinAllocation(unsafe_owned_ptr=view_ptr).unsafe_with_layout(
                    Layout[Py_buffer].single()
                )
            )
            if cpython.PyErr_Occurred():
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return (False, PythonObject(from_owned=exc_ptr))
            return (
                False,
                _make_err("BufferError", "PyObject_GetBuffer() failed"),
            )
        self._view_ptr = view_ptr

        if Bool(view_ptr[].suboffsets):
            self.release()
            return (
                False,
                _make_err(
                    "BufferError",
                    "Indirect buffers with suboffsets are not supported",
                ),
            )

        if view_ptr[].ndim != 1:
            var got_ndim = Int(view_ptr[].ndim)
            self.release()
            return (
                False,
                _make_err(
                    "ValueError",
                    String("Expected a 1D buffer, got ndim=", got_ndim),
                ),
            )

        var itemsize = Int(view_ptr[].itemsize)
        if itemsize <= 0:
            self.release()
            return (
                False,
                _make_err("ValueError", "Invalid buffer itemsize <= 0"),
            )

        var n: Int
        if case .some(shape_ptr) = view_ptr[].shape:
            n = Int(shape_ptr[unsafe_offset=0])
        else:
            n = Int(view_ptr[].len) // itemsize

        if n < 0:
            self.release()
            return (
                False,
                _make_err("ValueError", "Invalid negative buffer length"),
            )

        var fmt_res = _parse_pep3118_format(view_ptr[].format, itemsize)
        if not fmt_res[1]:
            self.release()
            return (
                False,
                _make_err(
                    "TypeError",
                    "Unsupported buffer format; expected 1D float64 ('d'), float32 ('f'), or int64 ('q'/'l')",
                ),
            )

        if n > 1:
            if case .some(strides_ptr) = view_ptr[].strides:
                if Int(strides_ptr[unsafe_offset=0]) != itemsize:
                    self.release()
                    return (
                        False,
                        _make_err(
                            "ValueError",
                            "Buffer must be 1D C-contiguous (stride != itemsize)",
                        ),
                    )
        if n > 0 and not Bool(view_ptr[].buf):
            self.release()
            return (
                False,
                _make_err(
                    "BufferError",
                    "Non-empty buffer exported NULL data pointer",
                ),
            )

        self._len = n
        self._dtype_kind = fmt_res[0]
        return (True, None)

    @always_inline
    def length(self) -> Int:
        """Return the number of elements in the 1D buffer.

        Returns:
            Element count.
        """
        return self._len

    @always_inline
    def dtype_kind(self) -> Int32:
        """Return the normalized buffer dtype tag.

        Returns:
            One of `BUF_DTYPE_FLOAT64`, `BUF_DTYPE_INT64`, or `BUF_DTYPE_FLOAT32`.
        """
        return self._dtype_kind

    @always_inline
    def needs_f32_widen(self) -> Bool:
        """Return `True` if this buffer stores `float32` requiring widening to `float64`.

        Returns:
            `True` for `float32` buffers, `False` otherwise.
        """
        return self._dtype_kind == BUF_DTYPE_FLOAT32

    @always_inline
    def as_float64_ptr(self) -> Optional[Pointer[Float64, ImmUntrackedOrigin]]:
        """Return a borrowed `Float64` pointer to the buffer data (`None` if empty).

        Returns:
            Immutable pointer to contiguous `Float64` elements, or `None`.
        """
        if self._len <= 0:
            return None
        if case .some(vp) = self._view_ptr:
            if case .some(raw) = vp[].buf:
                return (
                    raw.unsafe_bitcast[Float64]()
                    .as_imm()
                    .unsafe_origin_cast[ImmUntrackedOrigin]()
                )
        return None

    @always_inline
    def as_float32_ptr(self) -> Optional[Pointer[Float32, ImmUntrackedOrigin]]:
        """Return a borrowed `Float32` pointer to the buffer data (`None` if empty).

        Returns:
            Immutable pointer to contiguous `Float32` elements, or `None`.
        """
        if self._len <= 0:
            return None
        if case .some(vp) = self._view_ptr:
            if case .some(raw) = vp[].buf:
                return (
                    raw.unsafe_bitcast[Float32]()
                    .as_imm()
                    .unsafe_origin_cast[ImmUntrackedOrigin]()
                )
        return None

    @always_inline
    def as_int64_ptr(self) -> Optional[Pointer[Int64, ImmUntrackedOrigin]]:
        """Return a borrowed `Int64` pointer to the buffer data (`None` if empty).

        Returns:
            Immutable pointer to contiguous `Int64` elements, or `None`.
        """
        if self._len <= 0:
            return None
        if case .some(vp) = self._view_ptr:
            if case .some(raw) = vp[].buf:
                return (
                    raw.unsafe_bitcast[Int64]()
                    .as_imm()
                    .unsafe_origin_cast[ImmUntrackedOrigin]()
                )
        return None


def fill_readonly_1d_buffer(
    exporter: PyObjectPtr,
    view: Pointer[Py_buffer, MutUntrackedOrigin],
    flags: c_int,
    data_ptr: Optional[OpaquePointer[ImmUntrackedOrigin]],
    num_elements: Int,
    is_int64: Bool,
) -> c_int:
    """Populate a PEP 3118 `Py_buffer` for a read-only 1D 8-byte-element exporter.

    Must be called with the GIL / `PyThreadState` held (CPython `bf_getbuffer`).

    Args:
        exporter: Exporting Python object pointer.
        view: Output `Py_buffer*` provided by CPython.
        flags: Consumer buffer request flags (`PyBUF_*`).
        data_ptr: Contiguous 8-byte-element data pointer (or `None` when empty).
        num_elements: Number of elements in the 1D buffer.
        is_int64: `True` for `int64` (`"l"`), `False` for `float64` (`"d"`).

    Returns:
        `0` on success, or `-1` with `BufferError` set if `PyBUF_WRITABLE` was requested.
    """
    ref cpython = Python().cpython()
    if (flags & PyBUF_WRITABLE) != 0:
        var err_type = cpython.get_error_global("PyExc_BufferError")
        var msg = String("ArrowBuffer is read-only and cannot be writable-mapped")
        cpython.PyErr_SetString(err_type, msg.as_c_string_span().ptr())
        return -1

    var meta_alloc = alloc(Layout[_ExportedBufMeta].single())
    var meta_ptr = meta_alloc^.unsafe_leak()
    meta_ptr.write(_ExportedBufMeta(Py_ssize_t(num_elements), Py_ssize_t(8)))

    var raw_buf: OpaquePointer[MutUntrackedOrigin]
    if num_elements > 0 and Bool(data_ptr):
        raw_buf = data_ptr.value().unsafe_mut_cast[True]().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
    else:
        raw_buf = (
            _EMPTY_BUF_SENTINEL.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    var fmt_ptr: Optional[Pointer[c_char, ImmUntrackedOrigin]] = None
    if (flags & PyBUF_FORMAT) != 0:
        fmt_ptr = (
            _FMT_INT64.unsafe_ptr()
            .unsafe_bitcast[c_char]()
            .unsafe_origin_cast[ImmUntrackedOrigin]() if is_int64 else _FMT_FLOAT64.unsafe_ptr()
            .unsafe_bitcast[c_char]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )

    cpython.Py_IncRef(exporter)
    view[].buf = raw_buf
    view[].obj = exporter
    view[].len = Py_ssize_t(num_elements * 8)
    view[].itemsize = Py_ssize_t(8)
    view[].readonly = c_int(1)
    view[].ndim = c_int(1)
    view[].format = fmt_ptr
    view[].shape = Pointer(to=meta_ptr[].shape0).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    view[].strides = Pointer(to=meta_ptr[].stride0).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    view[].suboffsets = None
    view[].internal = meta_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    return 0


def release_readonly_1d_buffer(
    exporter: PyObjectPtr,
    view: Pointer[Py_buffer, MutUntrackedOrigin],
):
    """Release exporter-private metadata in `Py_buffer.internal`.

    NEVER calls `Py_DecRef(view[].obj)` because CPython's `PyBuffer_Release`
    decrements `view->obj` immediately after calling `bf_releasebuffer`.

    Args:
        exporter: Exporting Python object pointer (unused).
        view: `Py_buffer*` previously populated by `fill_readonly_1d_buffer`.
    """
    _ = exporter
    if case .some(raw_meta) = view[].internal:
        var meta_ptr = raw_meta.unsafe_bitcast[_ExportedBufMeta]()
        dealloc(
            ThinAllocation(unsafe_owned_ptr=meta_ptr).unsafe_with_layout(
                Layout[_ExportedBufMeta].single()
            )
        )
        view[].internal = None
        view[].shape = None
        view[].strides = None


# ===----------------------------------------------------------------------=== #
# DLPack Capsule Export & Consumption Helpers
# ===----------------------------------------------------------------------=== #


def _dlpack_managed_deleter(
    self_ptr: Pointer[DLManagedTensor, MutUntrackedOrigin]
) abi("C"):
    """DLPack `DLManagedTensor.deleter` safe on both GIL and non-GIL threads."""
    var ctx_opt = self_ptr[].manager_ctx
    self_ptr[].manager_ctx = None
    self_ptr[].deleter = None
    dealloc(
        ThinAllocation(unsafe_owned_ptr=self_ptr).unsafe_with_layout(
            Layout[DLManagedTensor].single()
        )
    )
    if case .some(raw_ctx) = ctx_opt:
        var ctx_ptr = raw_ctx.unsafe_bitcast[_DLPackExportCtx]()
        var owner_obj = ctx_ptr[].owner_py_obj
        dealloc(
            ThinAllocation(unsafe_owned_ptr=ctx_ptr).unsafe_with_layout(
                Layout[_DLPackExportCtx].single()
            )
        )
        if Bool(owner_obj):
            ref cpython = Python().cpython()
            if cpython.PyGILState_Check():
                var saved_exc = cpython.PyErr_GetRaisedException()
                cpython.Py_DecRef(owner_obj)
                _restore_exc_ptr(saved_exc)
            else:
                with GILAcquired(Python()):
                    var saved_exc = cpython.PyErr_GetRaisedException()
                    cpython.Py_DecRef(owner_obj)
                    _restore_exc_ptr(saved_exc)


def _dlpack_capsule_destructor(capsule: PyObjectPtr) abi("C"):
    """PyCapsule destructor invoking `deleter` ONLY if capsule name is still `"dltensor"`."""
    ref cpython = Python().cpython()
    var saved_exc = cpython.PyErr_GetRaisedException()
    try:
        var capi = _BUF_DLPACK_CAPI.get_or_create_ptr()
        if capi[].has_capsule_get_name:
            var cap_name = capi[].capsule_get_name(capsule)
            if _cstr_eq(cap_name, DLPACK_CAPSULE_NAME):
                var raw_ptr = cpython.PyCapsule_GetPointer(
                    capsule, String(DLPACK_CAPSULE_NAME)
                )
                var managed_ptr = raw_ptr.unsafe_bitcast[DLManagedTensor]()
                DLManagedTensor.invoke_deleter(managed_ptr)
    except:
        pass
    _restore_exc_ptr(saved_exc)


def export_dlpack_capsule(
    owner_py_obj: PyObjectPtr,
    data_ptr: Optional[OpaquePointer[MutUntrackedOrigin]],
    num_elements: Int,
    device_type: Int32,
    device_id: Int32,
    dtype_code: UInt8,
    dtype_bits: UInt8,
) raises -> PythonObject:
    """Create an unconsumed `"dltensor"` PyCapsule sharing `owner_py_obj`'s buffer.

    Must be called while holding the GIL / a valid `PyThreadState`.

    Args:
        owner_py_obj: Owning Python object whose refcount is held via `manager_ctx`.
        data_ptr: Base data pointer (may be `None` when `num_elements == 0`).
        num_elements: Logical 1D element count.
        device_type: DLPack `DLDeviceType` (`kDLCPU = 1`, `kDLMetal = 8`, etc.).
        device_id: Device ordinal.
        dtype_code: DLPack `DLDataTypeCode` (`kDLInt = 0`, `kDLFloat = 2`).
        dtype_bits: Element bit width (`32` or `64`).

    Returns:
        A CPython `PyCapsule` named `"dltensor"`.

    Raises:
        Error if `PyCapsule_New` fails.
    """
    comptime assert (
        size_of[DLTensor]() == 48
    ), "DLTensor C-ABI layout must be 48 bytes"
    comptime assert (
        size_of[DLManagedTensor]() == 64
    ), "DLManagedTensor C-ABI layout must be 64 bytes"

    ref cpython = Python().cpython()
    cpython.Py_IncRef(owner_py_obj)

    var ctx_alloc = alloc(Layout[_DLPackExportCtx].single())
    var ctx_ptr = ctx_alloc^.unsafe_leak()
    ctx_ptr.write(_DLPackExportCtx(owner_py_obj, Int64(num_elements), Int64(1)))

    var tensor = DLTensor(
        data_ptr,
        DLDevice(device_type, device_id),
        Int32(1),
        DLDataType(dtype_code, dtype_bits, UInt16(1)),
        Pointer(to=ctx_ptr[].shape0).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=ctx_ptr[].stride0).unsafe_origin_cast[MutUntrackedOrigin](),
        UInt64(0),
    )

    var del_fn: DLManagedTensorDeleter = _dlpack_managed_deleter
    var del_opaque = Pointer(to=del_fn).unsafe_bitcast[
        OpaquePointer[MutUntrackedOrigin]
    ]()[]

    var managed_alloc = alloc(Layout[DLManagedTensor].single())
    var managed_ptr = managed_alloc^.unsafe_leak()
    managed_ptr.write(
        DLManagedTensor(
            tensor^,
            ctx_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            Optional[OpaquePointer[MutUntrackedOrigin]](del_opaque),
        )
    )

    var cap_ptr = cpython.PyCapsule_New(
        managed_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
            MutUntrackedOrigin
        ](),
        DLPACK_CAPSULE_NAME,
        _dlpack_capsule_destructor,
    )
    if not cap_ptr:
        _dlpack_managed_deleter(managed_ptr)
        raise cpython.get_error()

    return PythonObject(from_owned=cap_ptr)


struct _DLPackConsumer(Movable):
    """RAII guard consuming a `"dltensor"` PyCapsule and invoking its deleter on exit."""

    var _managed_ptr: Optional[Pointer[DLManagedTensor, MutUntrackedOrigin]]
    var _device_type: Int32
    var _device_id: Int32
    var _dtype_kind: Int32
    var _len: Int
    var _data_addr: Int

    def __init__(out self):
        """Construct an empty inactive `_DLPackConsumer`."""
        self._managed_ptr = None
        self._device_type = kDLCPU
        self._device_id = 0
        self._dtype_kind = BUF_DTYPE_FLOAT64
        self._len = 0
        self._data_addr = 0

    def __deinit__(deinit self):
        """Invoke `DLManagedTensor.deleter` if still held."""
        if case .some(mp) = self._managed_ptr:
            DLManagedTensor.invoke_deleter(mp)

    def release(mut self):
        """Explicitly invoke `DLManagedTensor.deleter` and clear ownership."""
        if case .some(mp_ref) = self._managed_ptr:
            var mp = mp_ref
            self._managed_ptr = None
            DLManagedTensor.invoke_deleter(mp)

    def consume_capsule(
        mut self,
        capsule: PythonObject,
    ) -> Optional[PythonObject]:
        """Consume a `"dltensor"` PyCapsule in place, rename to `"used_dltensor"`, and validate 1D layout.

        Must be called while holding the GIL / a valid `PyThreadState`.

        Args:
            capsule: CPython `PyCapsule` named `"dltensor"`.

        Returns:
            `None` on success, or an exception `PythonObject` on failure.
        """
        comptime assert (
            size_of[DLTensor]() == 48
        ), "DLTensor C-ABI layout must be 48 bytes"
        comptime assert (
            size_of[DLManagedTensor]() == 64
        ), "DLManagedTensor C-ABI layout must be 64 bytes"
        self.release()

        ref cpython = Python().cpython()
        var capi: Pointer[_BufDlpackCapi, MutUntrackedOrigin]
        try:
            capi = _BUF_DLPACK_CAPI.get_or_create_ptr()
        except e:
            return _make_err("RuntimeError", String(e))

        if not Bool(capsule._obj_ptr):
            return _make_err(
                "TypeError", "Expected a DLPack 'dltensor' PyCapsule"
            )

        if capi[].has_capsule_get_name:
            var cur_name = capi[].capsule_get_name(capsule._obj_ptr)
            if cpython.PyErr_Occurred():
                cpython.PyErr_Clear()
                return _make_err(
                    "TypeError",
                    "Expected a DLPack 'dltensor' PyCapsule",
                )
            if _cstr_eq(cur_name, StaticString("used_dltensor")):
                return _make_err(
                    "ValueError",
                    "DLPack PyCapsule has already been consumed ('used_dltensor')",
                )
            if not _cstr_eq(cur_name, DLPACK_CAPSULE_NAME):
                return _make_err(
                    "TypeError",
                    "Expected a PyCapsule named 'dltensor'",
                )
        elif capi[].has_capsule_is_valid:
            var valid = capi[].capsule_is_valid(
                capsule._obj_ptr,
                DLPACK_CAPSULE_NAME.as_c_string_span()
                .ptr()
                .unsafe_origin_cast[ImmUntrackedOrigin](),
            )
            if valid == 0:
                return _make_err(
                    "TypeError",
                    "Expected an unconsumed PyCapsule named 'dltensor'",
                )

        var raw_ptr: OpaquePointer[MutUntrackedOrigin]
        try:
            raw_ptr = cpython.PyCapsule_GetPointer(
                capsule._obj_ptr, String(DLPACK_CAPSULE_NAME)
            )
        except:
            if cpython.PyErr_Occurred():
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return PythonObject(from_owned=exc_ptr)
            return _make_err(
                "TypeError", "Failed to extract DLManagedTensor pointer"
            )

        if not capi[].has_capsule_set_name:
            return _make_err(
                "RuntimeError",
                "PyCapsule_SetName symbol unavailable in CPython runtime",
            )

        var used_name_ptr = (
            DLPACK_USED_CAPSULE_NAME.unsafe_ptr()
            .unsafe_bitcast[c_char]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        if capi[].capsule_set_name(capsule._obj_ptr, used_name_ptr) != 0:
            if cpython.PyErr_Occurred():
                var exc_ptr = cpython.PyErr_GetRaisedException()
                return PythonObject(from_owned=exc_ptr)
            return _make_err(
                "RuntimeError", "PyCapsule_SetName('used_dltensor') failed"
            )

        var managed_ptr = raw_ptr.unsafe_bitcast[DLManagedTensor]()
        self._managed_ptr = managed_ptr

        ref dt = managed_ptr[].dl_tensor
        self._device_type = dt.device.device_type
        self._device_id = dt.device.device_id

        if dt.ndim != 1:
            var got_ndim = Int(dt.ndim)
            self.release()
            return _make_err(
                "ValueError",
                String("Expected a 1D DLPack tensor, got ndim=", got_ndim),
            )

        if dt.dtype.lanes != 1:
            self.release()
            return _make_err(
                "TypeError",
                "Vectorized DLPack dtypes (lanes != 1) are not supported",
            )

        if dt.dtype.code == kDLFloat and dt.dtype.bits == 64:
            self._dtype_kind = BUF_DTYPE_FLOAT64
        elif dt.dtype.code == kDLFloat and dt.dtype.bits == 32:
            self._dtype_kind = BUF_DTYPE_FLOAT32
        elif dt.dtype.code == kDLInt and dt.dtype.bits == 64:
            self._dtype_kind = BUF_DTYPE_INT64
        elif dt.dtype.code == kDLInt and dt.dtype.bits == 32:
            self._dtype_kind = BUF_DTYPE_INT32
        else:
            var code_val = Int(dt.dtype.code)
            var bits_val = Int(dt.dtype.bits)
            self.release()
            return _make_err(
                "TypeError",
                String(
                    "Unsupported DLPack dtype (code=",
                    code_val,
                    ", bits=",
                    bits_val,
                    "); expected float64, float32, int64, or int32",
                ),
            )

        if not Bool(dt.shape):
            self.release()
            return _make_err(
                "ValueError", "DLPack 1D tensor has NULL shape pointer"
            )
        var n = Int(dt.shape.value()[unsafe_offset=0])
        if n < 0:
            self.release()
            return _make_err(
                "ValueError", "Invalid negative DLPack tensor length"
            )
        self._len = n

        if n > 1:
            if case .some(strides_ptr) = dt.strides:
                if Int(strides_ptr[unsafe_offset=0]) != 1:
                    self.release()
                    return _make_err(
                        "ValueError",
                        "DLPack tensor must be 1D contiguous (strides[0] != 1)",
                    )

        if n > 0:
            if case .some(base_ptr) = dt.data:
                self._data_addr = Int(base_ptr) + Int(dt.byte_offset)
            else:
                self.release()
                return _make_err(
                    "ValueError",
                    "Non-empty DLPack tensor has NULL data pointer",
                )

        return None

    @always_inline
    def is_cpu_accessible(self) -> Bool:
        """Return `True` if tensor memory is directly readable from host CPU.

        Returns:
            `True` for `kDLCPU`, `kDLCUDAHost`, or `kDLCUDAManaged`.
        """
        return (
            self._device_type == kDLCPU
            or self._device_type == kDLCUDAHost
            or self._device_type == kDLCUDAManaged
        )

    @always_inline
    def device_type(self) -> Int32:
        """Return the DLPack `device_type` code.

        Returns:
            DLPack device type integer (`kDLCPU = 1`, etc.).
        """
        return self._device_type

    @always_inline
    def device_id(self) -> Int32:
        """Return the DLPack `device_id` ordinal.

        Returns:
            Zero-based device ordinal.
        """
        return self._device_id

    @always_inline
    def dtype_kind(self) -> Int32:
        """Return the normalized `BUF_DTYPE_*` code.

        Returns:
            Normalized dtype kind tag.
        """
        return self._dtype_kind

    @always_inline
    def length(self) -> Int:
        """Return the 1D element count.

        Returns:
            Number of elements in the tensor.
        """
        return self._len

    @always_inline
    def data_addr(self) -> Int:
        """Return the byte-offset-adjusted base data address (`0` if empty).

        Returns:
            Raw memory address as integer (`0` when empty).
        """
        return self._data_addr


def copy_f64_from_ptr(
    src: Pointer[Float64, ImmUntrackedOrigin], n: Int
) -> List[Float64]:
    """Copy `n` contiguous `Float64` elements into a new `List[Float64]`.

    Args:
        src: Source `Float64` pointer.
        n: Number of elements.

    Returns:
        Owned `List[Float64]` containing copied values.
    """
    var out = List[Float64](unsafe_uninit_length=n)
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src, count=n)
    return out^


def widen_f32_to_f64(
    src: Pointer[Float32, ImmUntrackedOrigin], n: Int
) -> List[Float64]:
    """Widen `n` contiguous `Float32` elements into a new `List[Float64]`.

    Args:
        src: Source `Float32` pointer.
        n: Number of elements.

    Returns:
        Owned `List[Float64]` containing widened values.
    """
    var out = List[Float64](unsafe_uninit_length=n)
    for i in range(n):
        out[i] = Float64(src[unsafe_offset=i])
    return out^


def copy_i64_from_ptr(
    src: Pointer[Int64, ImmUntrackedOrigin], n: Int
) -> List[Int64]:
    """Copy `n` contiguous `Int64` elements into a new `List[Int64]`.

    Args:
        src: Source `Int64` pointer.
        n: Number of elements.

    Returns:
        Owned `List[Int64]` containing copied values.
    """
    var out = List[Int64](unsafe_uninit_length=n)
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src, count=n)
    return out^
