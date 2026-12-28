"""Short-lived cache of runtime observations, and its invalidation.

The two epoch counters are rebound here. Read them in this module only: a name
imported elsewhere would keep the old number.

Part of the lmstudio_settings split (#4403).
"""

import threading
import time
from weakref import WeakValueDictionary
from copy import deepcopy

_remote_status_cache = {}  # native/runtime identity tuples -> (timestamp, status_dict)
_local_status_cache_epoch = 0
_remote_status_cache_epoch = 0
_remote_status_alias_epochs = WeakValueDictionary()
_REMOTE_STATUS_CACHE_TTL = 10  # seconds - shorter than the UI's 30s poll interval
_remote_status_cache_lock = threading.Lock()  # protects _remote_status_cache itself (fast dict ops only)
_remote_status_key_locks = WeakValueDictionary()  # waiting/fetching callers own strong references

def ensure_remote_status_key_lock(key):
    """Retain one lock while callers are waiting for or fetching this key."""
    with _remote_status_cache_lock:
        lock = _remote_status_key_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _remote_status_key_locks[key] = lock
        return lock


def is_local_status_cache_key(key):
    return len(key) == 5 and key[-1] == "local-ui"


class _RemoteStatusAliasEpoch:
    pass


def _status_cache_epoch_locked(key):
    """Capture an alias token retained only while its probes are in flight."""
    if is_local_status_cache_key(key):
        return _local_status_cache_epoch
    alias = key[0]
    token = _remote_status_alias_epochs.get(alias)
    if token is None:
        token = _RemoteStatusAliasEpoch()
        _remote_status_alias_epochs[alias] = token
    return _remote_status_cache_epoch, token


def _prune_expired_remote_status_cache_locked(now):
    """Remove expired observations; callers hold the cache mutex."""
    local_now = time.monotonic()
    expired = [key for key, (timestamp, _) in _remote_status_cache.items()
               if (local_now if is_local_status_cache_key(key) else now) - timestamp >= _REMOTE_STATUS_CACHE_TTL]
    for key in expired:
        del _remote_status_cache[key]


def ensure_remote_status_cache_entry(key):
    """Prune expired observations and return an independent live entry."""
    with _remote_status_cache_lock:
        _prune_expired_remote_status_cache_locked(time.time())
        return deepcopy(_remote_status_cache.get(key))


def save_remote_status_cache(key, status, cache_epoch=None):
    """Store a copied observation without retaining expired other keys."""
    save_runtime_status_cache(key, status, cache_epoch)


def save_runtime_status_cache(key, status, local_epoch):
    """Reject an observation that overlapped a settings invalidation."""
    snapshot = deepcopy(status)
    with _remote_status_cache_lock:
        epoch = _status_cache_epoch_locked(key)
        if local_epoch is not None and local_epoch != epoch:
            return
        now = time.time()
        _prune_expired_remote_status_cache_locked(now)
        timestamp = time.monotonic() if is_local_status_cache_key(key) else now
        _remote_status_cache[key] = (timestamp, snapshot)


def invalidate_local_status_cache():
    """Retire local UI observations, including in-flight results."""
    global _local_status_cache_epoch
    with _remote_status_cache_lock:
        _local_status_cache_epoch += 1
        for key in list(_remote_status_cache):
            if is_local_status_cache_key(key):
                del _remote_status_cache[key]


def invalidate_remote_status_cache(ssh_alias=None):
    """Drop cached remote status so the next poll makes a fresh SSH call.

    Call this after any action that changes what 'lms ps' would report
    (e.g. apply_remote_lmstudio_settings) - otherwise a poll within the TTL
    window can show pre-change status right after a successful change.
    ssh_alias=None clears every cached entry; pass a specific alias to
    clear just that one.
    """
    global _local_status_cache_epoch, _remote_status_cache_epoch
    with _remote_status_cache_lock:
        if ssh_alias is None:
            _remote_status_cache_epoch += 1
            _remote_status_alias_epochs.clear()
            _local_status_cache_epoch += 1
            _remote_status_cache.clear()
        else:
            _remote_status_alias_epochs.pop(ssh_alias, None)
            for key in [k for k in _remote_status_cache if k[0] == ssh_alias]:
                del _remote_status_cache[key]
