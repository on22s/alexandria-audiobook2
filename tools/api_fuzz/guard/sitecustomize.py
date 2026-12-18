"""Load the api_fuzz runtime guard into the scratch server only.

tools/api_fuzz/run.sh puts this directory on PYTHONPATH for the server it
starts and sets AA2_APIFUZZ_GUARD_LOG. Any other Python process ignores it.
AA2_APIFUZZ_CHAIN_SITE names another sitecustomize.py (a scorer's audit hook)
to run first, so its audit hook sees events before the guard refuses them.
"""
import os

if os.environ.get("AA2_APIFUZZ_GUARD_LOG"):
    _chain = os.environ.get("AA2_APIFUZZ_CHAIN_SITE")
    if _chain:
        with open(_chain, encoding="utf-8") as _fh:
            exec(compile(_fh.read(), _chain, "exec"), {"__name__": "aa2_apifuzz_chained_site"})  # nosec B102 - a local file the operator names
    import apifuzz_guard

    apifuzz_guard.install()
