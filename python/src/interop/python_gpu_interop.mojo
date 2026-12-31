"""MAX GPU-accelerated Python interoperability extension entrypoint for `mojo_mostra`.

Uses Modular's optional MAX SDK (`max.gpu`, `max.gpu.host`). Portions of MAX are
governed by the MAX License (https://www.modular.com/legal/max-license) and the
Apache License 2.0 with LLVM Exceptions; see `NOTICE` for details.
"""

from std.python import PythonObject
from std.sys import has_accelerator
from python_gpu_backend import (
    _gpu_dev_copy_to_host,
    _run_gpu_arrow_float_chain,
    _run_gpu_arrow_float_linear_buf,
    _run_gpu_arrow_int_linear,
    _run_gpu_dlpack_chain,
)
from mostra.interop.python_interop import (
    _DevCopyToHostFn,
    _GpuDlpackChainFn,
    _init_mojo_mostra_module,
    _register_gpu_backend,
)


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
