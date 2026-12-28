"""Deferred real-import probe for Transformers in alexandria_preparer_rocm_compatible.

Imported on first availability check so preparer startup avoids loading torch,
transformers, scikit-learn, and librosa when Wav2Vec2 is not queried.
"""

import logging

logger = logging.getLogger("alexandria")

TRANSFORMERS_WHISPER_AVAILABLE = False
HAS_PIPELINE = False
PIPELINE_IMPORT_ERROR: str | None = None

try:
    from transformers import pipeline as _pipeline
    pipeline = _pipeline
    TRANSFORMERS_WHISPER_AVAILABLE = True
    HAS_PIPELINE = True
    logger.info("✓ Transformers available")
except ImportError as e:
    PIPELINE_IMPORT_ERROR = f"{type(e).__name__}: {e}"
    logger.debug(f"Transformers not available: {e}")
