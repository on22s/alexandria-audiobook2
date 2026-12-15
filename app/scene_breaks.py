"""Scene breaks in source lines and extracted paragraphs."""
from speech_policy import SCENE_BREAK_MARKER, get_scene_break_text
from utils import is_nonverbal_text


def is_scene_break_ornament(text):
    """A printed ornament can include punctuation but no words or numbers."""
    folded = get_scene_break_text(text or '')
    return SCENE_BREAK_MARKER in folded and is_nonverbal_text(folded)
