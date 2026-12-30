"""The persona texts that failed voice previews left on the voice cards of one book (#3751).

If the voice engine fails, the run still saves the description, so that the work of the LLM is not lost. With a
description the character counts as one that has a voice (`tts.voice_is_set`), but no voice was made. Nothing on the
card tells this text from one that the user wrote or chose, so the failure is recorded beside the persona files.

A card counts as failed only while it still has the recorded text. An edit, an approval, another kind of voice, a
link or a new voice ends that, whoever saves the card.
"""

import os
from json_metadata import safe_load_json
from review_startup import get_safe_error
from tts import get_voice_alias, voice_category
from utils import atomic_json_write
from elinalise_advanced_personas import get_persona_refs_dir
from elinalise_speaker_aliases import _is_card_voice_set

PERSONA_TEXT_FIELDS = ("description", "ref_text", "persona_status", "persona_ref")


def _get_failed_text(card, *, allow_approved_voice=False):
    """What a failed preview leaves on a card, or None if the card can't come from one."""
    if (not isinstance(card, dict) or card.get("ref_audio") or card.get("persona_status") != "generated"
            or (not allow_approved_voice and card.get("voice_status") == "approved")):
        return None
    texts = {field: card.get(field) for field in ("description", "ref_text")}
    if not all(isinstance(text, str) for text in texts.values()):
        return None
    # The text boxes of the Voices page save a text without its line breaks. A card of an older book can have a link
    # that leads nowhere (`alias`), and still have it after the failure.
    return {"type": voice_category(card), "link": get_voice_alias(card),
            **{field: "".join(text.split()) for field, text in texts.items()}}


def _get_card_without_text(card):
    # The failure put the text on a preset, or made a described voice for a character without a card.
    dropped = {*PERSONA_TEXT_FIELDS, "type"} if voice_category(card) == "design" else PERSONA_TEXT_FIELDS
    return {field: value for field, value in card.items() if field not in dropped}


class FailedPreviews:
    """The characters of one book whose last voice preview failed. The caller holds the book's locks to save."""

    def __init__(self, root, book_id):
        self.path = os.path.join(get_persona_refs_dir(root, book_id), "failed_previews.json")
        failed = safe_load_json(self.path, default={}).get("characters")
        # name -> {"text": what the failure left, "is_new": whether the character had no card before}
        self.failed = {name: entry for name, entry in failed.items() if isinstance(entry, dict)} if isinstance(failed, dict) else {}

    def is_failed(self, name, card):
        entry = self.failed.get(name)
        if not isinstance(entry, dict):
            return False
        text = _get_failed_text(card, allow_approved_voice=entry.get("pre_approved") is True)
        return text is not None and text == entry.get("text")

    def get_voices_without_texts(self, voices):
        """`voices` as they were before the previews failed, so that a run decides as it did then."""
        shown = voices.copy()
        for name, card in voices.items():
            if self.is_failed(name, card):
                shown[name] = _get_card_without_text(card)
                if not shown[name] and self.failed[name].get("is_new"):
                    del shown[name]  # an empty card is not the same: without a card, a name has the voice of another spelling
        return shown

    def get_voices_with_texts(self, saved, voices, replaced):
        """`voices` with each failed text that `saved` still has, except on the cards that the run has `replaced`."""
        kept = {name: card for name, card in saved.items() if name not in replaced and self.is_failed(name, card)}
        return {name: kept[name] if name in kept else voices[name] for name in {**saved, **voices} if name in kept or name in voices}

    def get_marked_rows(self, get_voice_rows, script, voices):
        """The rows of the Voices page. They name the same characters without a voice as a run does."""
        rows, before = get_voice_rows(script, voices), self.get_voices_without_texts(voices)
        if before == voices:
            return rows
        return [{**row, "persona_pending": shown["persona_pending"]}
                for row, shown in zip(rows, get_voice_rows(script, before), strict=True)]

    def save(self, saved, voices, names):
        """After `voices` replaced the cards `saved`, record the texts that the failed `names` have now, and forget
        each card that changed since its failure.

        A bare preset that already carried `voice_status == "approved"` before the run was still pending
        (`tts.voice_is_set` is False) and selected by `--new-only`, so it stays retryable via `pre_approved`
        while post-failure approval of an ordinary failed card still keeps that voice (#4499, #4513).
        A second voice approval after the failure does not end `pre_approved`: it gives the card that the failure left,
        so nothing shows that the user approved again. The run log names what does keep such a card (#4596)."""
        before = self.get_voices_without_texts(saved)
        failed = {name: entry for name, entry in self.failed.items() if self.is_failed(name, voices.get(name))}
        for name in names:
            prior = before.get(name)
            pre_approved = (isinstance(prior, dict) and prior.get("voice_status") == "approved"
                            and not _is_card_voice_set(prior))
            text = _get_failed_text(voices.get(name), allow_approved_voice=pre_approved)
            if text is not None:
                entry = {"text": text, "is_new": name not in before}
                if pre_approved:
                    entry["pre_approved"] = True
                failed[name] = entry
        if failed != self.failed:
            try:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                atomic_json_write({"version": 1, "characters": failed}, self.path, allow_nonatomic_fallback=False)
            except OSError as error:
                print("Warning: the failed voice previews could not be recorded, so a run for only the characters without "
                      f"a voice yet will skip them: {get_safe_error(error)}")
                return
        retried = [name for name in names if failed.get(name, {}).get("pre_approved") is True]
        if retried:
            print(f"The voice was approved before its preview failed: {', '.join(retried)}. A run for only the characters "
                  "without a voice yet makes it again, even if you approve the voice now. To keep the card as it is, "
                  'select "Approve persona".')


def is_failed_text_hidden(options):
    """Whether a run with these options takes a character whose preview failed as one without a voice. A run that
    makes a voice from the saved text needs it: one that resumes from a saved persona or that has a chosen line."""
    return not (getattr(options, "recovered_speaker", "") or getattr(options, "ref_text", ""))


def get_run_voices(voices, root, book_id, options):
    """The saved voices as a run with these options sees them."""
    return FailedPreviews(root, book_id).get_voices_without_texts(voices) if is_failed_text_hidden(options) else voices
