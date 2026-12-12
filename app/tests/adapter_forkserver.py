"""Keep the Linux adapter preload separate from the default forkserver."""
from multiprocessing import forkserver, popen_forkserver
from multiprocessing.context import ForkServerContext, ForkServerProcess
from types import FunctionType, SimpleNamespace


_server = forkserver.ForkServer()
_server.set_forkserver_preload(['peft', 'safetensors'])


class _AdapterPopen(popen_forkserver.Popen):
    # CPython's launcher calls the module singleton even for a new context.
    # Bind just this launcher's server calls locally. Keep the interpreter's
    # own fd passing, authentication and child cleanup without patching globals.
    _launch = FunctionType(
        popen_forkserver.Popen._launch.__code__,
        dict(vars(popen_forkserver), forkserver=SimpleNamespace(
            connect_to_new_process=_server.connect_to_new_process,
            read_signed=forkserver.read_signed)))


class _AdapterProcess(ForkServerProcess):
    _Popen = _AdapterPopen


class AdapterForkServerContext(ForkServerContext):
    Process = _AdapterProcess
