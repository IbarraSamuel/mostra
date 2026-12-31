"""Dual-ABI CPython extension module and heap-type helpers (GIL and PEP 703 free-threaded).

Mojo's `std.python.bindings` currently hardcodes CPython's 16-byte GIL `PyObject`
header layout (`PyModuleDef`, `PyMojoObject[T]`, `Py_TYPE`). On free-threaded
CPython (`Py_GIL_DISABLED`, Python 3.13t / 3.14t / 3.15t), `PyObject` is 32 bytes
with `ob_type` at byte offset 24 and an immortal `ob_ref_local` sentinel in
`PyModuleDef_HEAD_INIT`.

This module detects the active CPython ABI once at runtime (`_is_free_threaded_abi()`)
and builds modules, heap types, object allocations, and downcasts using the exact
matching layout—allowing a single `mojo_mostra.so` binary to run natively on both
standard GIL and free-threaded CPython builds without re-enabling the GIL.
"""

from std.benchmark import keep
from std.ffi import CStringSpan, c_char, c_int, c_uint
from std.memory import OpaquePointer
from std.memory.alloc import Layout, alloc
from std.python import Python, PythonObject
from std.python._cpython import (
    Py_TPFLAGS_DEFAULT,
    Py_ssize_t,
    PyCFunction,
    PyCFunctionWithKeywords,
    PyMethodDef,
    PyObject,
    PyObjectPtr,
    PyType_Slot,
    PyType_Spec,
    PyTypeObject,
    PyTypeObjectPtr,
)
from std.sys import size_of

from ._py_capi import (
    _CAPI_CACHE,
    _is_free_threaded_abi,
    _py_type,
    mark_module_gil_not_used,
)

comptime _METH_VARARGS: c_int = 0x0001
comptime _METH_KEYWORDS: c_int = 0x0002
comptime _METH_NOARGS: c_int = 0x0004
comptime _METH_O: c_int = 0x0008
comptime _METH_STATIC: c_int = 0x0020

comptime _TYPE_ID_TASK_GROUP: Int = 0
comptime _TYPE_ID_NATIVE_STAGE: Int = 1
comptime _TYPE_ID_ARROW_BUFFER: Int = 2


# ===----------------------------------------------------------------------=== #
# Free-Threaded 32-Byte PyObject & PyModuleDef Layouts (3.13t / 3.14t / 3.15t)
# ===----------------------------------------------------------------------=== #


struct _PyObjectFT(Defaultable, Movable):
    """CPython `Py_GIL_DISABLED` 32-byte `PyObject` header layout."""

    var ob_tid: UInt64
    var ob_flags: UInt16
    var ob_mutex: UInt8
    var ob_gc_bits: UInt8
    var ob_ref_local: UInt32
    var ob_ref_shared: Int64
    var ob_type: PyTypeObjectPtr

    def __init__(out self):
        self.ob_tid = 0
        # `_Py_STATICALLY_ALLOCATED_FLAG` (1 << 2) on 3.14t/3.15t; unused padding on 3.13t.
        self.ob_flags = 4
        self.ob_mutex = 0
        self.ob_gc_bits = 0
        # `_Py_IMMORTAL_REFCNT_LOCAL` (`UINT32_MAX`) required by `PyModuleDef_HEAD_INIT`.
        self.ob_ref_local = 0xFFFFFFFF
        self.ob_ref_shared = 0
        self.ob_type = {}


struct _PyModuleDefFT(Movable):
    """CPython `Py_GIL_DISABLED` `PyModuleDef` layout (120 bytes)."""

    var object_base: _PyObjectFT
    var m_init: Optional[OpaquePointer[MutUntrackedOrigin]]
    var m_index: Py_ssize_t
    var m_copy: PyObjectPtr
    var m_name: Optional[CStringSpan[ImmStaticOrigin]]
    var m_doc: Optional[CStringSpan[ImmStaticOrigin]]
    var m_size: Py_ssize_t
    var m_methods: Optional[Pointer[PyMethodDef, MutUntrackedOrigin]]
    var m_slots: Optional[OpaquePointer[MutUntrackedOrigin]]
    var m_traverse: Optional[OpaquePointer[MutUntrackedOrigin]]
    var m_clear: Optional[OpaquePointer[MutUntrackedOrigin]]
    var m_free: Optional[OpaquePointer[MutUntrackedOrigin]]

    def __init__(out self, name: StaticString):
        comptime assert size_of[_PyObjectFT]() == 32
        self.object_base = _PyObjectFT()
        self.m_init = None
        self.m_index = 0
        self.m_copy = PyObjectPtr()
        self.m_name = name.as_c_string_span()
        self.m_doc = None
        self.m_size = -1
        self.m_methods = None
        self.m_slots = None
        self.m_traverse = None
        self.m_clear = None
        self.m_free = None


# ===----------------------------------------------------------------------=== #
# Dual-ABI PyMojoObject Storage Wrappers
# ===----------------------------------------------------------------------=== #


struct _PyMojoObjectGIL[T: Deinitable](Movable where conforms_to(T, Movable)):
    """Standard GIL CPython object wrapper (16-byte `PyObject` header)."""

    var ob_base: PyObject
    var mojo_value: Self.T
    var is_initialized: Bool


struct _PyMojoObjectFT[T: Deinitable](Movable where conforms_to(T, Movable)):
    """Free-threaded CPython object wrapper (32-byte `_PyObjectFT` header)."""

    var ob_base: _PyObjectFT
    var mojo_value: Self.T
    var is_initialized: Bool


@always_inline
def _mojo_slot_ptrs[
    T: Deinitable
](py_self: PyObjectPtr) -> Tuple[
    Pointer[T, MutAnyOrigin], Pointer[Bool, MutAnyOrigin]
]:
    """Return `(value_ptr, is_initialized_ptr)` for a dual-ABI Mojo Python object."""
    if _is_free_threaded_abi():
        ref obj = py_self.bitcast[_PyMojoObjectFT[T]]().value()[]
        return (
            Pointer(to=obj.mojo_value).unsafe_origin_cast[MutAnyOrigin](),
            Pointer(to=obj.is_initialized).unsafe_origin_cast[MutAnyOrigin](),
        )
    ref obj = py_self.bitcast[_PyMojoObjectGIL[T]]().value()[]
    return (
        Pointer(to=obj.mojo_value).unsafe_origin_cast[MutAnyOrigin](),
        Pointer(to=obj.is_initialized).unsafe_origin_cast[MutAnyOrigin](),
    )


def _dual_init_mojo_obj[
    T: Movable & Deinitable
](py_self: PyObjectPtr, var value: T):
    """Placement-initialize a Mojo value inside an allocated dual-ABI Python object."""
    var slots = _mojo_slot_ptrs[T](py_self)
    var val_ptr = slots[0]
    var init_ptr = slots[1]
    if init_ptr[]:
        val_ptr.unsafe_deinit_pointee()
    val_ptr.unsafe_write(value^)
    init_ptr[] = True


def _dual_alloc_mojo_obj[
    T: Movable & Deinitable, type_id: Int
](var value: T) raises -> PythonObject:
    """Allocate and initialize a dual-ABI Python object wrapping `value`."""
    var cache = _CAPI_CACHE.get_or_create_ptr()
    var type_ptr = cache[].registered_types[type_id]
    if not type_ptr:
        raise Error("Dual-ABI Mojo Python type not registered")
    ref cpython = Python().cpython()
    var obj_ptr = cpython.PyType_GenericAlloc(type_ptr, 0)
    if not Bool(obj_ptr):
        raise cpython.get_error()
    _dual_init_mojo_obj(obj_ptr, value^)
    return PythonObject(from_owned=obj_ptr)


@always_inline
def _dual_try_downcast[
    T: Deinitable, type_id: Int
](obj: PythonObject) -> Optional[Pointer[T, MutAnyOrigin]]:
    """Fast O(1) dual-ABI downcast returning `None` if `obj` is not of `type_id`."""
    if not Bool(obj._obj_ptr):
        return None
    try:
        var cache = _CAPI_CACHE.get_or_create_ptr()
        var expected = cache[].registered_types[type_id]
        if not expected or _py_type(obj._obj_ptr) != expected:
            return None
        var slots = _mojo_slot_ptrs[T](obj._obj_ptr)
        if not slots[1][]:
            return None
        return slots[0]
    except:
        return None


def _dual_downcast_ptr[
    T: Deinitable, type_id: Int
](obj: PythonObject) raises -> Pointer[T, MutAnyOrigin]:
    """Downcast `obj` to a mutable pointer to `T`, raising `Error` on mismatch."""
    if case .some(ptr) = _dual_try_downcast[T, type_id](obj):
        return ptr
    raise Error("Object is not an initialized instance of the expected Mojo type")


# ===----------------------------------------------------------------------=== #
# Dual-ABI Type Slots (`tp_new`, `tp_dealloc`, `tp_repr`, `tp_init`)
# ===----------------------------------------------------------------------=== #


def _tp_new_dual(
    subtype: PyTypeObjectPtr, args: PyObjectPtr, kwargs: PyObjectPtr
) abi("C") -> PyObjectPtr:
    return Python().cpython().PyType_GenericAlloc(subtype, 0)


def _tp_dealloc_dual[T: Deinitable](py_self: PyObjectPtr) abi("C"):
    ref cpython = Python().cpython()
    var slots = _mojo_slot_ptrs[T](py_self)
    if slots[1][]:
        slots[0].unsafe_deinit_pointee()
        slots[1][] = False
    cpython.PyObject_Free(py_self.bitcast[NoneType]())


def _tp_repr_dual[T: Deinitable & Writable](py_self: PyObjectPtr) abi("C") -> PyObjectPtr:
    ref cpython = Python().cpython()
    var slots = _mojo_slot_ptrs[T](py_self)
    var repr_str = String()
    if slots[1][]:
        slots[0][].write_repr_to(repr_str)
    else:
        repr_str = String("<uninitialized Mojo object>")
    return cpython.PyUnicode_DecodeUTF8(repr_str)


def _tp_init_disallow[
    msg: StaticString
](py_self: PyObjectPtr, args: PyObjectPtr, kwargs: PyObjectPtr) abi("C") -> c_int:
    ref cpython = Python().cpython()
    var err_type = cpython.get_error_global("PyExc_Exception")
    var err_msg = String(msg)
    cpython.PyErr_SetString(err_type, err_msg.as_c_string_span().ptr())
    return c_int(-1)


# ===----------------------------------------------------------------------=== #
# Method & Module Function Trampolines
# ===----------------------------------------------------------------------=== #


def _set_mojo_err(e: Error):
    ref cpython = Python().cpython()
    if cpython.PyErr_Occurred():
        return
    var err_type = cpython.get_error_global("PyExc_Exception")
    var err_msg = String(e)
    cpython.PyErr_SetString(err_type, err_msg.as_c_string_span().ptr())


def _set_type_err(var msg: String):
    ref cpython = Python().cpython()
    var err_type = cpython.get_error_global("PyExc_TypeError")
    cpython.PyErr_SetString(err_type, msg.as_c_string_span().ptr())


def _leak_method_defs(
    methods: List[PyMethodDef],
) -> Optional[Pointer[PyMethodDef, MutUntrackedOrigin]]:
    var count = len(methods) + 1
    var ptr = alloc(Layout[PyMethodDef](length=count)).unsafe_leak()
    for i in range(len(methods)):
        ptr.unsafe_offset(i).unsafe_write(methods[i])
    ptr.unsafe_offset(len(methods)).unsafe_write(PyMethodDef())
    return ptr.unsafe_origin_cast[MutUntrackedOrigin]()


def _make_cfunc_def(
    func: PyCFunction,
    name: StaticString,
    flags: c_int,
    doc: StaticString,
) -> PyMethodDef:
    var f = func
    var raw = Pointer(to=f).unsafe_bitcast[
        OpaquePointer[MutUntrackedOrigin]
    ]()[]
    var m = PyMethodDef()
    m.method_name = name.as_c_string_span()
    m.method_impl = raw
    m.method_flags = flags
    m.method_docstring = doc.as_c_string_span()
    return m


def _make_kw_cfunc_def(
    func: PyCFunctionWithKeywords,
    name: StaticString,
    flags: c_int,
    doc: StaticString,
) -> PyMethodDef:
    var f = func
    var raw = Pointer(to=f).unsafe_bitcast[
        OpaquePointer[MutUntrackedOrigin]
    ]()[]
    var m = PyMethodDef()
    m.method_name = name.as_c_string_span()
    m.method_impl = raw
    m.method_flags = flags
    m.method_docstring = doc.as_c_string_span()
    return m


def _wrap_noargs_method[
    T: Deinitable,
    type_id: Int,
    func: def(Pointer[T, MutAnyOrigin]) thin raises -> PythonObject,
](py_self: PyObjectPtr, _ignored: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var self_ptr = _dual_downcast_ptr[T, type_id](
            PythonObject(from_borrowed=py_self)
        )
        var res = func(self_ptr)
        return res^.steal_data()
    except e:
        _set_mojo_err(e)
        return PyObjectPtr()


def _wrap_noargs_pyobj_method[
    func: def(PythonObject) thin raises -> PythonObject,
](py_self: PyObjectPtr, _ignored: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var res = func(PythonObject(from_borrowed=py_self))
        return res^.steal_data()
    except e:
        _set_mojo_err(e)
        return PyObjectPtr()


def _wrap_o_method[
    T: Deinitable,
    type_id: Int,
    func: def(Pointer[T, MutAnyOrigin], PythonObject) thin raises -> PythonObject,
](py_self: PyObjectPtr, arg: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var self_ptr = _dual_downcast_ptr[T, type_id](
            PythonObject(from_borrowed=py_self)
        )
        var res = func(self_ptr, PythonObject(from_borrowed=arg))
        return res^.steal_data()
    except e:
        _set_mojo_err(e)
        return PyObjectPtr()


def _wrap_method_2[
    T: Deinitable,
    type_id: Int,
    func: def(
        Pointer[T, MutAnyOrigin], PythonObject, PythonObject
    ) thin raises -> PythonObject,
](py_self: PyObjectPtr, args: PyObjectPtr) abi("C") -> PyObjectPtr:
    ref cpython = Python().cpython()
    var n = Int(cpython.PyObject_Length(args))
    if n != 2:
        _set_type_err(String("expected 2 arguments, got ", n))
        return PyObjectPtr()
    try:
        var self_ptr = _dual_downcast_ptr[T, type_id](
            PythonObject(from_borrowed=py_self)
        )
        var a0 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 0))
        var a1 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 1))
        var res = func(self_ptr, a0, a1)
        return res^.steal_data()
    except e:
        _set_mojo_err(e)
        return PyObjectPtr()


def _wrap_method_3[
    T: Deinitable,
    type_id: Int,
    func: def(
        Pointer[T, MutAnyOrigin], PythonObject, PythonObject, PythonObject
    ) thin raises -> PythonObject,
](py_self: PyObjectPtr, args: PyObjectPtr) abi("C") -> PyObjectPtr:
    ref cpython = Python().cpython()
    var n = Int(cpython.PyObject_Length(args))
    if n != 3:
        _set_type_err(String("expected 3 arguments, got ", n))
        return PyObjectPtr()
    try:
        var self_ptr = _dual_downcast_ptr[T, type_id](
            PythonObject(from_borrowed=py_self)
        )
        var a0 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 0))
        var a1 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 1))
        var a2 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 2))
        var res = func(self_ptr, a0, a1, a2)
        return res^.steal_data()
    except e:
        _set_mojo_err(e)
        return PyObjectPtr()


def _wrap_kw_method[
    func: def(
        mut PythonObject, mut PythonObject, mut PythonObject
    ) thin raises -> PythonObject,
](
    py_self: PyObjectPtr, args: PyObjectPtr, kwargs: PyObjectPtr
) abi("C") -> PyObjectPtr:
    ref cpython = Python().cpython()
    try:
        var self_obj = (
            PythonObject(from_borrowed=py_self)
            if Bool(py_self)
            else PythonObject(None)
        )
        var args_obj = PythonObject(from_borrowed=args)
        var kwargs_obj: PythonObject
        if Bool(kwargs):
            kwargs_obj = PythonObject(from_borrowed=kwargs)
        else:
            kwargs_obj = PythonObject(from_owned=cpython.PyDict_New())
        var res = func(self_obj, args_obj, kwargs_obj)
        return res^.steal_data()
    except e:
        _set_mojo_err(e)
        return PyObjectPtr()


def _wrap_fn_0[
    func: def() thin raises -> PythonObject,
](_py_self: PyObjectPtr, _ignored: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var res = func()
        return res^.steal_data()
    except e:
        _set_mojo_err(e)
        return PyObjectPtr()


def _wrap_fn_1[
    func: def(PythonObject) thin raises -> PythonObject,
](_py_self: PyObjectPtr, arg: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var res = func(PythonObject(from_borrowed=arg))
        return res^.steal_data()
    except e:
        _set_mojo_err(e)
        return PyObjectPtr()


def _wrap_fn_2[
    func: def(PythonObject, PythonObject) thin raises -> PythonObject,
](_py_self: PyObjectPtr, args: PyObjectPtr) abi("C") -> PyObjectPtr:
    ref cpython = Python().cpython()
    var n = Int(cpython.PyObject_Length(args))
    if n != 2:
        _set_type_err(String("expected 2 arguments, got ", n))
        return PyObjectPtr()
    try:
        var a0 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 0))
        var a1 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 1))
        var res = func(a0, a1)
        return res^.steal_data()
    except e:
        _set_mojo_err(e)
        return PyObjectPtr()


def _wrap_fn_3[
    func: def(
        PythonObject, PythonObject, PythonObject
    ) thin raises -> PythonObject,
](_py_self: PyObjectPtr, args: PyObjectPtr) abi("C") -> PyObjectPtr:
    ref cpython = Python().cpython()
    var n = Int(cpython.PyObject_Length(args))
    if n != 3:
        _set_type_err(String("expected 3 arguments, got ", n))
        return PyObjectPtr()
    try:
        var a0 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 0))
        var a1 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 1))
        var a2 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 2))
        var res = func(a0, a1, a2)
        return res^.steal_data()
    except e:
        _set_mojo_err(e)
        return PyObjectPtr()


def _wrap_fn_4[
    func: def(
        PythonObject, PythonObject, PythonObject, PythonObject
    ) thin raises -> PythonObject,
](_py_self: PyObjectPtr, args: PyObjectPtr) abi("C") -> PyObjectPtr:
    ref cpython = Python().cpython()
    var n = Int(cpython.PyObject_Length(args))
    if n != 4:
        _set_type_err(String("expected 4 arguments, got ", n))
        return PyObjectPtr()
    try:
        var a0 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 0))
        var a1 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 1))
        var a2 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 2))
        var a3 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 3))
        var res = func(a0, a1, a2, a3)
        return res^.steal_data()
    except e:
        _set_mojo_err(e)
        return PyObjectPtr()


def _wrap_fn_5[
    func: def(
        PythonObject, PythonObject, PythonObject, PythonObject, PythonObject
    ) thin raises -> PythonObject,
](_py_self: PyObjectPtr, args: PyObjectPtr) abi("C") -> PyObjectPtr:
    ref cpython = Python().cpython()
    var n = Int(cpython.PyObject_Length(args))
    if n != 5:
        _set_type_err(String("expected 5 arguments, got ", n))
        return PyObjectPtr()
    try:
        var a0 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 0))
        var a1 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 1))
        var a2 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 2))
        var a3 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 3))
        var a4 = PythonObject(from_borrowed=cpython.PyTuple_GetItem(args, 4))
        var res = func(a0, a1, a2, a3, a4)
        return res^.steal_data()
    except e:
        _set_mojo_err(e)
        return PyObjectPtr()


# ===----------------------------------------------------------------------=== #
# Dual-ABI Module & Heap-Type Creation
# ===----------------------------------------------------------------------=== #


def _create_dual_abi_module(
    name: StaticString, methods: List[PyMethodDef]
) raises -> PythonObject:
    """Create a CPython extension module compatible with both GIL and free-threaded ABIs.

    Args:
        name: Module name string.
        methods: Module-level `PyMethodDef` descriptors.

    Returns:
        Finalized `PythonObject` module with `Py_MOD_GIL_NOT_USED` applied.

    Raises:
        Error if module creation or function registration fails.
    """
    ref cpython = Python().cpython()
    var cache = _CAPI_CACHE.get_or_create_ptr()
    var mod_ptr: PyObjectPtr
    if cache[].free_threaded_abi:
        var def_ptr = alloc(Layout[_PyModuleDefFT].single()).unsafe_leak()
        def_ptr.unsafe_write(_PyModuleDefFT(name))
        var raw_def = def_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        mod_ptr = cache[].module_create2(raw_def, c_int(1013))
    else:
        mod_ptr = cpython.PyModule_Create(name)
    if not Bool(mod_ptr):
        raise cpython.get_error()

    var mod = PythonObject(from_owned=mod_ptr)
    if len(methods) > 0:
        var m_ptr = _leak_method_defs(methods)
        var rc = cpython.PyModule_AddFunctions(mod._obj_ptr, m_ptr)
        if rc != 0:
            raise cpython.get_error()
    mark_module_gil_not_used(mod)
    return mod^


def _register_dual_abi_type[
    T: Deinitable & Writable, type_id: Int
](
    mod: PythonObject,
    qual_name: StaticString,
    attr_name: StaticString,
    methods: List[PyMethodDef],
    extra_slots: List[PyType_Slot],
) raises:
    """Create a dual-ABI CPython heap type, cache it in `type_id`, and attach it to `mod`.

    Parameters:
        T: Wrapped Mojo struct type.
        type_id: Static registry slot (`_TYPE_ID_*`).

    Args:
        mod: Owning Python module object.
        qual_name: Dotted CPython type spec name (e.g. `"mojo_mostra.TaskGroup"`).
        attr_name: Attribute name on `mod` (e.g. `"TaskGroup"`).
        methods: Method definitions for `tp_methods`.
        extra_slots: Additional `PyType_Slot` entries (`tp_init`, `tp_call`, buffer slots).

    Raises:
        Error if `PyType_FromSpec` or `PyModule_AddObjectRef` fails.
    """
    ref cpython = Python().cpython()
    var cache = _CAPI_CACHE.get_or_create_ptr()
    var basicsize = c_int(
        size_of[_PyMojoObjectFT[T]]()
    ) if cache[].free_threaded_abi else c_int(size_of[_PyMojoObjectGIL[T]]())

    var slots = List[PyType_Slot]()
    slots.append(PyType_Slot.tp_new(_tp_new_dual))
    slots.append(PyType_Slot.tp_dealloc(_tp_dealloc_dual[T]))
    slots.append(PyType_Slot.tp_repr(_tp_repr_dual[T]))
    if len(methods) > 0:
        slots.append(PyType_Slot.tp_methods(_leak_method_defs(methods)))
    for i in range(len(extra_slots)):
        slots.append(extra_slots[i])
    slots.append(PyType_Slot.null())

    var type_spec = PyType_Spec(
        qual_name.as_c_string_span(),
        basicsize,
        0,
        c_uint(Py_TPFLAGS_DEFAULT),
        slots.unsafe_ptr(),
    )
    var type_obj_ptr = cpython.PyType_FromSpec(Pointer(to=type_spec))
    keep(slots)
    if not Bool(type_obj_ptr):
        raise cpython.get_error()

    var type_obj = PythonObject(from_owned=type_obj_ptr)
    cache[].registered_types[type_id] = type_obj_ptr.bitcast[PyTypeObject]()
    var rc = cpython.PyModule_AddObjectRef(
        mod._obj_ptr,
        attr_name.as_c_string_span().ptr(),
        type_obj._obj_ptr,
    )
    if rc != 0:
        raise cpython.get_error()
