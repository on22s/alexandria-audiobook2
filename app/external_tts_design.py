"""External-mode Voice Designer preview through the generic design operation."""
import errno
import os
import threading
import uuid

from external_tts_client import ExternalTTSClient
from external_tts_capabilities import is_design_report_size_limited
from external_tts_capabilities import DesignLanguageError, DesignLanguageSizeError
from audio_validation import validate_generated_audio

DESIGN_PREVIEW_RATE = 24000
AUDIO_ERROR = "External TTS server returned unusable design audio."


class ExternalDesignAudioError(RuntimeError):
    """The server answered the design call but its audio was not usable."""


class ExternalDesignEncodeError(RuntimeError):
    """The server returned usable audio, but encoding or storing the local preview WAV failed."""


class ExternalDesignCapabilityError(RuntimeError):
    """The server schema could not be inspected or identified."""


class ExternalDesignConflictError(RuntimeError):
    """The server declares design aliases but none can be selected."""


class ExternalDesignReportSizeError(RuntimeError):
    """The server declares a design alias whose details exceed the report size limit."""


def _require_finite_samples(samples):
    import numpy as np
    if getattr(samples, "size", 0) == 0 or not np.all(np.isfinite(samples)):
        raise ExternalDesignAudioError(AUDIO_ERROR)


def _read_design_audio(source_path, target_rate=DESIGN_PREVIEW_RATE):
    import soundfile as sf
    try:
        audio, rate = sf.read(source_path, dtype="float32", always_2d=True)
    except Exception as error:
        raise ExternalDesignAudioError(AUDIO_ERROR) from error
    if not rate or audio.ndim != 2 or audio.shape[0] == 0:
        raise ExternalDesignAudioError(AUDIO_ERROR)
    _require_finite_samples(audio)
    mono = audio.mean(axis=1)
    _require_finite_samples(mono)
    if rate != target_rate:
        try:
            import librosa
            mono = librosa.resample(mono, orig_sr=rate, target_sr=target_rate)
        except Exception as error:
            raise ExternalDesignAudioError(AUDIO_ERROR) from error
    _require_finite_samples(mono)
    return mono


def _write_design_preview(audio, previews_dir, target_rate=DESIGN_PREVIEW_RATE):
    import soundfile as sf
    _require_finite_samples(audio)
    filename = f"preview_{uuid.uuid4().hex}.wav"
    target_path = os.path.join(previews_dir, filename)
    staging_path = os.path.join(previews_dir, f".{filename}.{uuid.uuid4().hex}.tmp.wav")
    try:
        os.makedirs(previews_dir, exist_ok=True)
        try:
            sf.write(staging_path, audio, target_rate, format="WAV", subtype="PCM_16")
        except OSError:
            raise
        except Exception as error:
            raise ExternalDesignEncodeError("Local design preview audio encoding failed.") from error
        validate_generated_audio(staging_path, "external TTS design preview")
        os.replace(staging_path, target_path)
    except (ExternalDesignAudioError, ExternalDesignEncodeError):
        raise
    except OSError as error:
        # Disk-full must reach the route's 507 translator; other local storage
        # failures must return a local 500 rather than 502 provider guidance.
        if error.errno == errno.ENOSPC:
            raise
        raise ExternalDesignEncodeError("Local design preview storage failed.") from error
    except Exception as error:
        raise ExternalDesignAudioError(AUDIO_ERROR) from error
    finally:
        try:
            os.remove(staging_path)
        except FileNotFoundError:
            pass
        except OSError:
            pass
    return target_path


def _open_design_client(engine):
    endpoint = getattr(engine, "_external_endpoint", None)
    if callable(endpoint):
        client, lock = endpoint()
        return client, lock, None
    urls = engine.external_endpoints() if callable(getattr(engine, "external_endpoints", None)) else []
    if not urls:
        raise ExternalDesignAudioError("External TTS server configuration is unavailable.")
    client = ExternalTTSClient(urls[0], getattr(engine, "_external_timeout", 300))
    return client, threading.Lock(), client


def is_external_design_engine(engine) -> bool:
    """Return True when voice-design previews should dispatch through the external TTS server."""
    return getattr(engine, "mode", None) == "external"


def generate_external_design(engine, *, description, sample_text, language=None, language_hint=None,
                             seed=-1, instruct=None, previews_dir):
    """Return (saved preview WAV path, effective language), or None without design preview.

    `language` is the request's explicit choice; `language_hint` is the saved
    engine language, sent only when the server accepts it. The prediction
    worker resolves both against the schema it dispatches with and returns
    the language it submitted, which is the one recorded. A language that
    schema cannot take raises DesignLanguageError before any prediction.
    """
    client, lock, owned = _open_design_client(engine)
    try:
        with lock:
            try:
                # The design schema alone gates the preview; the Setup display
                # report can drop design detail to keep custom and clone.
                design_report = client.get_design_capability()
            except Exception as error:
                raise ExternalDesignCapabilityError("External TTS server schema could not be inspected.") from error
            if not isinstance(design_report, dict):
                raise ExternalDesignCapabilityError("External TTS server schema could not be identified.")
            if design_report.get("alias_conflict") is True:
                raise ExternalDesignConflictError(
                    design_report.get("error") or "External TTS server exposes ambiguous known endpoint aliases.")
            if is_design_report_size_limited(design_report):
                raise ExternalDesignReportSizeError(design_report.get("error"))
            status = design_report.get("status")
            if status == "unsupported":
                return None
            if status != "supported":
                raise ExternalDesignCapabilityError("External TTS server schema could not be inspected.")
            features = design_report.get("features")
            if not isinstance(features, dict) or features.get("design_preview") is not True:
                return None
            try:
                prediction, effective_language = client.predict_design(
                    description=description,
                    sample_text=sample_text,
                    language=language,
                    language_hint=language_hint,
                    seed=seed,
                    instruct=instruct or None,
                )
            except (DesignLanguageError, DesignLanguageSizeError):
                raise
            except Exception as error:
                raise ExternalDesignAudioError(AUDIO_ERROR) from error
            try:
                source_path = prediction[0] if prediction else None
                if not isinstance(source_path, str) or not source_path or not os.path.isfile(source_path):
                    raise ExternalDesignAudioError(AUDIO_ERROR)
                audio = _read_design_audio(source_path)
            finally:
                close = getattr(prediction, "close", None)
                if callable(close):
                    close()
            return _write_design_preview(audio, previews_dir), effective_language
    finally:
        if owned is not None:
            owned.close()
