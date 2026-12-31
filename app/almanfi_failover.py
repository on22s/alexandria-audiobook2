"""Switch a run to its second LLM profile, once, and record which model served it.

Part of the llm_provider split (#4403).
"""

from copy import deepcopy
import threading

from almanfi_credentials import get_effective_authorization, resolve_client_api_key


class RunProfileChanged(RuntimeError):
    """A request must be replanned against the now-serving runtime."""


class RunRequestAdmissionError(RuntimeError):
    """The serving runtime failed the caller's admission safety check."""


class FailoverClient:
    """Two configured clients, one active. `failover()` switches to the second
    for the rest of the process and every later request goes there, with the
    second profile's model substituted for the one the caller named - the
    caller only knows the primary's model name.

    Sticky on purpose: a provider that is rate-limiting or refusing will keep
    doing so for the next chunk, and flapping between profiles would send the
    same book to both. One switch, logged, for the run."""

    def __init__(self, primary, primary_model, secondary, secondary_model,
                 primary_label="primary", secondary_label="secondary",
                 secondary_config=None, ssh_alias=None):
        self._pair = [(primary, primary_model, primary_label),
                      (secondary, secondary_model, secondary_label)]
        self._dispatch_state = {"active": 0}
        self._dispatch_lock = threading.Lock()
        self._secondary_config = deepcopy(secondary_config)
        self._ssh_alias = ssh_alias
        self._runtime_state = {"profile": None, "semaphore": None}
        self._runtime_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed_clients = set()
        self.chat = _FailoverChat(self)

    def get_active_profile_index(self):
        return self._dispatch_state["active"]

    def get_profile_clients(self):
        """Return the primary and secondary clients without switching profiles."""
        return tuple(client for client, _model, _label in self._pair)

    def get_profile_base_url(self, index):
        return str(getattr(self._pair[index][0], "base_url", ""))

    @property
    def switched(self):
        return self.get_active_profile_index() == 1

    @property
    def secondary_model(self):
        return self._pair[1][1]

    @property
    def active_model(self):
        return self._pair[self.get_active_profile_index()][1]

    def failover(self, error_details):
        """Switch to the secondary. Returns True when a switch happened, False
        when this client is already on the secondary (nothing left to try)."""
        with self._dispatch_lock:
            if self.switched:
                return False
            self._dispatch_state["active"] = 1
            _, model, label = self._pair[1]
            print(f"[FAILOVER] switched to the {label} profile ({model}) after "
                  f"{error_details.get('category')} (HTTP {error_details.get('status_code')}); "
                  "it serves the rest of this run.", flush=True)
            return True

    def ensure_active_runtime_profile(self):
        """Read the secondary runtime once when it starts serving this run."""
        if not self.switched or self._secondary_config is None:
            return None
        with self._runtime_lock:
            if self._runtime_state["profile"] is None:
                config = self._secondary_config
                if config.get("transport") == "manual":
                    # A manual secondary has no HTTP runtime to interrogate.
                    # Never probe a saved endpoint on its behalf: use declared
                    # limits and one slot so human answers stay serial.
                    from llm_request_budget import get_request_limits
                    context = get_request_limits(config, None)["context_length"]
                    if not isinstance(context, int) or isinstance(context, bool) or context < 1:
                        context = 4096
                    self._runtime_state["semaphore"] = threading.BoundedSemaphore(1)
                    # #2215's declared-limit Manual status supplies the serial
                    # slot and runtime metadata; keep #2214's explicit flag.
                    from lmstudio_settings import get_manual_runtime_status
                    status = {**get_manual_runtime_status(config), "manual": True}
                    self._runtime_state["profile"] = {
                        "config": config,
                        "status": status,
                        "context_length": context, "is_remote": False,
                    }
                    return deepcopy(self._runtime_state["profile"])
                from lmstudio_settings import get_current_status, is_remote_llm
                try:
                    status = get_current_status(
                        self._pair[1][2], config.get("base_url", ""), self.secondary_model,
                        ssh_alias=self._ssh_alias,
                        api_key=resolve_client_api_key(config),
                        authorization=get_effective_authorization(config),
                        llm_config=config)
                except Exception as error:
                    status = {"available": False, "loaded": False,
                              "runtime_error": f"{type(error).__name__}: {error}"}
                context = (status.get("context_length") if status.get("available")
                           and status.get("loaded") else None)
                from llm_request_budget import get_request_limits
                context = get_request_limits(config, context)["context_length"]
                if not isinstance(context, int) or isinstance(context, bool) or context < 1:
                    context = 4096
                    print("[FAILOVER] secondary context could not be verified; "
                          "using a conservative 4096-token budget, not the primary context.",
                          flush=True)
                parallel = status.get("parallel")
                if not isinstance(parallel, int) or isinstance(parallel, bool) or parallel < 1:
                    parallel = 1
                self._runtime_state["semaphore"] = threading.BoundedSemaphore(parallel)
                self._runtime_state["profile"] = {"config": config, "status": status,
                                                   "context_length": context,
                                                   "is_remote": is_remote_llm(self._pair[1][2], config.get("base_url", ""))}
            return deepcopy(self._runtime_state["profile"])

    def close(self):
        """Close both owned clients, retaining failed closes for another attempt."""
        errors = []
        with self._close_lock:
            for client, _, _ in self._pair:
                identity = id(client)
                if identity in self._closed_clients:
                    continue
                try:
                    client.close()
                except Exception as error:
                    errors.append(error)
                else:
                    self._closed_clients.add(identity)
        if errors:
            raise errors[0]

    def _client(self):
        return self._pair[self.get_active_profile_index()][0]

    def with_options(self, **kwargs):
        p, pm, pl = self._pair[0]
        s, sm, sl = self._pair[1]
        clone = FailoverClient(p.with_options(**kwargs), pm, s.with_options(**kwargs), sm, pl, sl,
                               self._secondary_config, self._ssh_alias)
        clone._runtime_state = self._runtime_state
        clone._runtime_lock = self._runtime_lock
        clone._dispatch_state = self._dispatch_state
        clone._dispatch_lock = self._dispatch_lock
        return clone

    def __getattr__(self, name):
        return getattr(self._client(), name)


class _FailoverChat:
    def __init__(self, owner):
        self._owner = owner
        self.completions = _FailoverCompletions(owner)

    def __getattr__(self, name):
        return getattr(self._owner._client().chat, name)


class _FailoverCompletions:
    def __init__(self, owner):
        self._owner = owner

    def create(self, *args, **kwargs):
        planned_index = kwargs.pop("_run_profile_index", None)
        admission = kwargs.pop("_request_admission", None)
        with self._owner._dispatch_lock:
            index = self._owner.get_active_profile_index()
            if planned_index is not None and planned_index != index:
                raise RunProfileChanged("Serving profile changed after request planning")
            target, model, _ = self._owner._pair[index]
        # Capture the dispatch target under the switch lock. A request already
        # admitted to the primary may finish there; it cannot migrate unnoticed.
        if index == 1 and "model" in kwargs:
            kwargs["model"] = model
        profile = self._owner.ensure_active_runtime_profile() if index == 1 else None
        if profile is None:
            return target.chat.completions.create(*args, **kwargs)
        with self._owner._runtime_state["semaphore"]:
            if admission is not None and not admission(profile):
                raise RunRequestAdmissionError("Secondary runtime failed request admission")
            return target.chat.completions.create(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._owner._client().chat.completions, name)


def get_run_fingerprint_identity(fingerprint):
    """Compare configured model identity independently of execution history."""
    identity = deepcopy(fingerprint)
    if isinstance(identity, dict) and isinstance(identity.get("model_binding"), dict):
        binding = identity["model_binding"]
        if isinstance(binding.get("failover_used"), bool):
            binding.pop("failover_used")
    return identity


def get_run_model_binding(client, primary_model, previous=None):
    """Read model identity and sticky failover, including validated resumed work."""
    is_failover = isinstance(client, FailoverClient)
    return {
        "primary_model": primary_model,
        "failover_model": client.secondary_model if is_failover else None,
        "failover_used": (bool(is_failover and client.switched)
                          or bool(previous and previous.get("failover_used") is True)),
    }
