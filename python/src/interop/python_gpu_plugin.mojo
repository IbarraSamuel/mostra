"""Standalone MAX GPU backend plugin exporting a `mostra.gpu_backend.v1` PyCapsule.

Compiled on demand and cached locally when `mostra[max]` / MAX Mojo libraries are
installed alongside a prebuilt CPU wheel. Portions of Modular's optional MAX SDK
are governed by the MAX License (https://www.modular.com/legal/max-license) and
the Apache License 2.0 with LLVM Exceptions; see `NOTICE` for details.
"""

from std.memory import Layout, ThinAllocation, alloc, dealloc
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import PyMethodDef, PyObjectPtr
from std.sys import has_accelerator
from python_gpu_backend import (
    _gpu_dev_copy_to_host,
    _run_gpu_arrow_float_chain,
    _run_gpu_arrow_float_linear_buf,
    _run_gpu_arrow_int_linear,
    _run_gpu_dlpack_chain,
)
from mostra.interop._py_abi import (
    _METH_NOARGS,
    _create_dual_abi_module,
    _make_cfunc_def,
    _wrap_fn_0,
)
from mostra.interop._py_capi import (
    _CAPI_CACHE,
    _GPU_BACKEND_CAPSULE_NAME,
    _DevCopyToHostFn,
    _GpuBackendDescriptor,
    _GpuDlpackChainFn,
)


def _destroy_gpu_backend_capsule(capsule: PyObjectPtr) abi("C"):
    ref cpython = Python().cpython()
    var saved_exc = cpython.PyErr_GetRaisedException()
    try:
        var raw_ptr = cpython.PyCapsule_GetPointer(
            capsule, String(_GPU_BACKEND_CAPSULE_NAME)
        )
        var desc_ptr = raw_ptr.unsafe_bitcast[_GpuBackendDescriptor]()
        dealloc(
            ThinAllocation(unsafe_owned_ptr=desc_ptr).unsafe_with_layout(
                Layout[_GpuBackendDescriptor].single()
            )
        )
    except:
        pass
    if Bool(saved_exc):
        try:
            var cache = _CAPI_CACHE.get_or_create_ptr()
            if cache[].has_set_raised_exc:
                cache[].set_raised_exc(saved_exc)
            else:
                cpython.PyErr_Clear()
        except:
            cpython.PyErr_Clear()


def get_gpu_backend_capsule() raises -> PythonObject:
    """Return a `mostra.gpu_backend.v1` PyCapsule describing this MAX GPU backend.

    Returns:
        PyCapsule wrapping a `_GpuBackendDescriptor` for `mojo_mostra`.

    Raises:
        Error if PyCapsule allocation fails.
    """
    var desc_alloc = alloc(Layout[_GpuBackendDescriptor].single())
    var desc_ptr = desc_alloc^.unsafe_leak()
    desc_ptr.write(
        _GpuBackendDescriptor(
            has_accelerator(),
            _run_gpu_arrow_float_chain,
            _run_gpu_arrow_int_linear,
            _run_gpu_arrow_float_linear_buf,
            Optional[_GpuDlpackChainFn](_run_gpu_dlpack_chain),
            Optional[_DevCopyToHostFn](_gpu_dev_copy_to_host),
        )
    )
    ref cpython = Python().cpython()
    var cap_ptr = cpython.PyCapsule_New(
        desc_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
            MutUntrackedOrigin
        ](),
        _GPU_BACKEND_CAPSULE_NAME,
        _destroy_gpu_backend_capsule,
    )
    if not cap_ptr:
        dealloc(
            ThinAllocation(unsafe_owned_ptr=desc_ptr).unsafe_with_layout(
                Layout[_GpuBackendDescriptor].single()
            )
        )
        raise Error("Failed to allocate mostra.gpu_backend.v1 PyCapsule")
    return PythonObject(from_owned=cap_ptr)


@export
def PyInit__mostra_gpu_plugin() abi("C") -> PythonObject:
    """Initialize the dual-ABI `_mostra_gpu_plugin` CPython extension module.

    Returns:
        The initialized Python module object.
    """
    try:
        _ = _CAPI_CACHE.get_or_create_ptr()
        var mod_methods = List[PyMethodDef]()
        mod_methods.append(
            _make_cfunc_def(
                _wrap_fn_0[get_gpu_backend_capsule],
                "get_gpu_backend_capsule",
                _METH_NOARGS,
                "Return a mostra.gpu_backend.v1 PyCapsule.",
            )
        )
        return _create_dual_abi_module("_mostra_gpu_plugin", mod_methods)
    except e:
        abort(String("failed to initialize _mostra_gpu_plugin: ", e))
