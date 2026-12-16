"""External-mode Voice Designer preview through the generic design operation."""
import os
import threading
import uuid

from external_tts_client import ExternalTTSClient
from audio_validation import validate_generated_audio

DESIGN_PREVIEW_RATE = 24000
AUDIO_ERROR = "External TTS server returned unusable design audio."


class ExternalDesignAudioError(RuntimeError):
    """The server answered the design call but its audio was not usable."""


def _read_design_audio(source_path, target_rate=DESIGN_PREVIEW_RATE):
    import soundfile as sf
    try:
        audio, rate = sf.read(source_path, dtype="float32", always_2d=True)
    except Exception as error:
        raise ExternalDesignAudioError(AUDIO_ERROR) from error
    if not rate or audio.shape[0] == 0:
        raise ExternalDesignAudioError(AUDIO_ERROR)
    mono = audio.mean(axis=1)
    if rate != target_rate:
        try:
            import librosa
            mono = librosa.resample(mono, orig_sr=rate, target_sr=target_rate)
        except Exception as error:
            raise ExternalDesignAudioError(AUDIO_ERROR) from error
    return mono


def _write_design_preview(audio, previews_dir, target_rate=DESIGN_PREVIEW_RATE):
    import soundfile as sf
    os.makedirs(previews_dir, exist_ok=True)
    filename = f"preview_{uuid.uuid4().hex}.wav"
    target_path = os.path.join(previews_dir, filename)
    staging_path = os.path.join(previews_dir, f".{filename}.{uuid.uuid4().hex}.tmp.wav")
    try:
        sf.write(staging_path, audio, target_rate, format="WAV", subtype="PCM_16")
        validate_generated_audio(staging_path, "external TTS design preview")
        os.replace(staging_path, target_path)
    except Exception as error:
        if isinstance(error, ExternalDesignAudioError):
            raise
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


def generate_external_design(engine, *, description, sample_text, language="", seed=-1,
                             instruct="", previews_dir):
    """Return the saved preview WAV path, or None when the server lacks design preview."""
    client, lock, owned = _open_design_client(engine)
    try:
        with lock:
            report = client.get_capabilities()
            design_report = (report.get("operations") or {}).get("design") if isinstance(report, dict) else None
            if not isinstance(design_report, dict) or design_report.get("status") != "supported":
                return None
            features = design_report.get("features")
            if not isinstance(features, dict) or features.get("design_preview") is not True:
                return None
            prediction = client.predict_design(
                description=description,
                sample_text=sample_text,
                language=language or "",
                seed=seed,
                instruct=instruct or "",
            )
            try:
                source_path = prediction[0] if prediction else None
                if not isinstance(source_path, str) or not source_path or not os.path.isfile(source_path):
                    raise ExternalDesignAudioError(AUDIO_ERROR)
                audio = _read_design_audio(source_path)
            finally:
                close = getattr(prediction, "close", None)
                if callable(close):
                    close()
            return _write_design_preview(audio, previews_dir)
    finally:
        if owned is not None:
            owned.close()
