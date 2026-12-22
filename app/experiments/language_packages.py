"""Packages that only app/experiments uses: how to install one, and which one answered.

install.js does not install these. An experiment that needs one stops with
get_install_hint(), so nobody has to guess the package name or its version.
"""
import importlib.metadata
import sys
from pathlib import Path

# A URI, because older uv splits a `-c` path at each space, even in quotes.
PINS = (Path(__file__).resolve().parent.parent / "requirements-experiments.txt").as_uri()
# Both distributions install a module named `pyopenjtalk`.
OPENJTALK = ("pyopenjtalk", "pyopenjtalk-plus")


def get_install_hint(package):
    """-> what is missing, and the command that adds it at the pinned version."""
    return (f"Not installed: {package}. Only the experiments need this, so the app's installer leaves it out. "
            "Install it with:\n"
            f'    uv pip install --python "{sys.executable}" -c "{PINS}" {package}')


def get_openjtalk_versions():
    """-> {distribution: version} behind `import pyopenjtalk`, for the artifact.

    The two packages give different accents for most Japanese lines, so a result
    that does not name its package cannot be compared with another one. With both
    installed, one has overwritten files of the other and neither name is true.
    """
    found = {}
    for name in OPENJTALK + ("sudachipy", "sudachidict_core", "onnxruntime"):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    if all(name in found for name in OPENJTALK):
        raise SystemExit(
            "pyopenjtalk and pyopenjtalk-plus are both installed, in one folder. "
            "Remove both, then install one again:\n"
            f'    uv pip uninstall --python "{sys.executable}" {" ".join(OPENJTALK)}\n'
            f'    uv pip install --python "{sys.executable}" -c "{PINS}" pyopenjtalk-plus')
    return found
