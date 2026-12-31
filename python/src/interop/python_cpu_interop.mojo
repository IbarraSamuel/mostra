"""CPU-only Python interoperability extension entrypoint for `mojo_mostra`."""

from std.python import PythonObject
from mostra.interop.python_interop import _init_mojo_mostra_module


@export
def PyInit_mojo_mostra() abi("C") -> PythonObject:
    """Initialize the CPython extension module for `mojo_mostra`.

    Returns:
        The initialized Python module object.
    """
    return _init_mojo_mostra_module()
