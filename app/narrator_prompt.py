"""Prompt and validation helpers for explicit first-person narrator metadata."""
import re

from silent_word_characters import remove_silent_word_characters


def normalize_narrator_name(name):
    # The one canonical spelling (#2316): a soft hyphen or word joiner cannot
    # make the roster hold both SON<SHY>YA and SONYA for the same person.
    return " ".join(
        remove_silent_word_characters((name or "").upper()).split())


def get_valid_narrator_name(name):
    """Return a safe canonical narrator name, or raise for invalid metadata."""
    narrator = normalize_narrator_name(name)
    if not narrator:
        return None
    if len(narrator) > 100:
        raise ValueError("first-person narrator must be 100 characters or fewer")
    if narrator in {"NARRATOR", "UNKNOWN"}:
        raise ValueError("first-person narrator must be an exact character name")
    return narrator


def is_narrator_attested(name, source_text, minimum=3):
    """Require the name to occur enough times before seeding the roster.

    Cased and mixed-script names keep the original rule: the whole name, case-
    insensitive, allowing flexible whitespace, with word boundaries on both
    sides. Uncased scripts (Japanese, Chinese, Korean, Arabic, Hebrew,
    Devanagari) have no uppercase form and, in unspaced scripts, word
    characters on both sides, so that rule can never match (#2392). They use
    the shared occurrence and boundary logic from the roster and Pass 2 gates.
    Narrator matching still allows flexible whitespace between name parts.
    The narrator must reach the attestation threshold before entering the roster.
    """
    narrator = normalize_narrator_name(name)
    if len(narrator) < 2:
        return False
    source = remove_silent_word_characters(source_text or "")
    # Imported inside the call, not at module scope: pass_quality reaches
    # review_script, which imports generate_script, which imports this module.
    # The shared helpers have one owner and this keeps the import graph acyclic.
    from pass_quality import (NAME_ATTESTATION_ATTESTED,
                              get_uncased_name_attestation_verdict)

    uncased_verdict = get_uncased_name_attestation_verdict(
        narrator, source, minimum, flexible_whitespace=True)
    if uncased_verdict is not None:
        return uncased_verdict == NAME_ATTESTATION_ATTESTED
    pattern = r"(?<!\w)" + r"\s+".join(
        re.escape(part) for part in narrator.split()) + r"(?!\w)"
    return len(re.findall(pattern, source.upper())) >= minimum


def get_narrator_prior(narrator, scope="book"):
    """The prompt text for a first-person narrator; empty without one.

    `scope` is "section" for a chapter that another character tells (#4258)."""
    narrator = get_valid_narrator_name(narrator)
    if narrator is None:
        return ""
    return (
        f"\n\nThis {scope} is narrated in the first person by {narrator}. The "
        f"narration is {narrator}'s own voice, so lines of interior thought or "
        f"unmarked commentary are usually {narrator} speaking. Other characters "
        f"are normally introduced by name or by who is being addressed.")


def add_narrator_prior(base_system, narrator):
    """Return the attribution prompt with book-level narrator metadata."""
    prior = get_narrator_prior(narrator)
    return base_system.rstrip() + prior if prior else base_system


def replace_narrator_prior(system, book_narrator, section_narrator):
    """Return the prompt for a section whose narrator is not the book's (#4258)."""
    book_prior = get_narrator_prior(book_narrator)
    section_prior = get_narrator_prior(section_narrator, "section")
    if book_prior and book_prior in system:
        return system.replace(book_prior, section_prior)
    return system.rstrip() + section_prior if section_prior else system


def add_first_person_awareness(base_system):
    """Add a generic rule that requires a roster identity for the narrator."""
    return base_system.rstrip() + (
        "\n\nA first-person narrator may also speak quoted dialogue. When the "
        "passage indicates that the first-person narrator speaks the line, "
        "return that narrator's CHARACTER NAME from the roster. Never answer "
        "THE NARRATOR; infer which roster character narrates from the passage "
        "and the other entries in the batch.")
