"""Shared synthetic name/word pools and independent tables for Hypothesis rules.

This module is test support (not named ``test_*.py``). All names, words, signs,
and sentences are synthetic; no book text or private data is used. Expected
symbol, kana, and speaker-role classifications live here outside the app so the
property tests never read their expected answers from the code under test.
"""
from dataclasses import dataclass
import functools
import unicodedata

from hypothesis import Phase, given, settings as hyp_settings, strategies as st

from tests import hypothesis_profile


def strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


def stateful_settings(ci_examples: int, step_count: int):
    """Keep CI bounded while letting thorough and nightly fresh profiles scale up."""
    active = hyp_settings.default
    if active.derandomize and active.max_examples <= hypothesis_profile.DEFAULT_MAX_EXAMPLES:
        # Shrinking a red walk can take 5 minutes for each machine; the shard has 40 for everything.
        return hyp_settings(active, max_examples=ci_examples, stateful_step_count=step_count,
                            phases=(Phase.explicit, Phase.reuse, Phase.generate))
    return hyp_settings(active, stateful_step_count=step_count)


def known_bug(match: str, error: type[Exception] = AssertionError):
    """Mark the test of an open bug: only ``error`` with a text that has ``match`` is the bug.

    ``unittest.expectedFailure`` accepts every exception, so a broken setup would hide behind the mark.
    When the bug is fixed the test turns red, and the mark can go.
    """
    def mark(test):
        @functools.wraps(test)
        def run(self):
            try:
                test(self)
            except error as exc:
                if match not in str(exc):
                    raise
            else:
                self.fail(f"This open bug is fixed: remove the mark ({match})")
        return run
    return mark


def every_kind(cases, kinds: tuple[str, ...]):
    """Give the test one case of every kind in each input.

    A drawn kind is left to chance, and the 30 inputs of CI are the same each time: a kind that they miss is never tested.
    """
    def mark(test):
        def run(self, drawn):
            for case in drawn:
                test(self, case)

        run.__name__, run.__qualname__, run.__doc__ = test.__name__, test.__qualname__, test.__doc__
        return given(st.tuples(*(cases(kind) for kind in kinds)))(run)
    return mark


@dataclass(frozen=True, slots=True)
class PersonSpec:
    person_id: int
    first: str
    surname: str
    title: str
    nickname: str

    @property
    def full(self) -> str:
        return f"{self.first} {self.surname}"

    @property
    def titled(self) -> str:
        return f"{self.title} {self.surname}"

    @property
    def ascii_full(self) -> str:
        nfd = unicodedata.normalize("NFD", self.full)
        return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


PEOPLE: tuple[PersonSpec, ...] = (
    PersonSpec(0, "Clara", "Vance", "Dr.", "Clarie"),
    PersonSpec(1, "Arthur", "Pendleton", "Mr.", "Artie"),
    PersonSpec(2, "José", "Mendoza", "Prof.", "Pepe"),
    PersonSpec(3, "Hélène", "Beaumont", "Mme.", "Leni"),
    PersonSpec(4, "René", "Lafayette", "Captain", "Ren"),
    PersonSpec(5, "Zoë", "Kowalski", "Ms.", "Zizi"),
    PersonSpec(6, "Søren", "Lindqvist", "Inspector", "Sori"),
    PersonSpec(7, "Łukasz", "Nowak", "Dr.", "Luka"),
    PersonSpec(8, "André", "Moreau", "Monsieur", "Dede"),
    PersonSpec(9, "Inès", "Delgado", "Lady", "Nesi"),
    PersonSpec(10, "François", "Chevalier", "Sir", "Frankie"),
    PersonSpec(11, "Björn", "Halvorsen", "Major", "Bjo"),
    PersonSpec(12, "Noël", "Duval", "Father", "Nolly"),
    PersonSpec(13, "Chloé", "Mercier", "Miss", "Coco"),
    PersonSpec(14, "Márta", "Szabó", "Mrs.", "Marti"),
    PersonSpec(15, "Céline", "Gauthier", "Baroness", "Celi"),
    PersonSpec(16, "Óscar", "Navarro", "Colonel", "Ossi"),
    PersonSpec(17, "Thérèse", "Rousseau", "Sister", "Tessa"),
    PersonSpec(18, "Jürgen", "Bauer", "Herr", "Jurg"),
    PersonSpec(19, "Åsa", "Bergström", "Frau", "Asie"),
    PersonSpec(20, "Jean-Luc", "Fontaine", "Admiral", "Jelu"),
    PersonSpec(21, "Anne-Marie", "Beauchamp", "Duchess", "Annie"),
    PersonSpec(22, "Mary-Kate", "Houghton", "Nurse", "Maka"),
    PersonSpec(23, "Pierre-Yves", "Delacroix", "Judge", "Pivy"),
    PersonSpec(24, "Nadia", "Al-Mansoor", "Dr.", "Nadi"),
    PersonSpec(25, "Liam", "O'Brien", "Sergeant", "Limo"),
    PersonSpec(26, "Siobhán", "O'Connor", "Lady", "Shiva"),
    PersonSpec(27, "Gideon", "Saint-Clair", "Lord", "Giddy"),
    PersonSpec(28, "Eleanor", "De-Vries", "Prof.", "Nora"),
    PersonSpec(29, "Tomasz", "Zieliński", "Mr.", "Tomek"),
    PersonSpec(30, "Klara", "Müller", "Frau", "Klari"),
    PersonSpec(31, "Matteo", "Conti", "Signor", "Teo"),
    PersonSpec(32, "Lucía", "Fernández", "Señora", "Luci"),
    PersonSpec(33, "Íñigo", "Castillo", "Don", "Nigo"),
    PersonSpec(34, "Raúl", "Serrano", "Captain", "Rali"),
    PersonSpec(35, "Sofía", "Romero", "Miss", "Fia"),
    PersonSpec(36, "Mikael", "Sjöberg", "Dr.", "Mika"),
    PersonSpec(37, "Freja", "Nyström", "Ms.", "Frey"),
    PersonSpec(38, "Darius", "Kovacs", "Inspector", "Dari"),
    PersonSpec(39, "Miriam", "Ashford", "Mrs.", "Miri"),
    PersonSpec(40, "Tobias", "Bramwell", "Mr.", "Toby"),
    PersonSpec(41, "Helena", "Whitmore", "Lady", "Lena"),
    PersonSpec(42, "Callum", "MacLeod", "Major", "Cal"),
    PersonSpec(43, "Rowan", "Fairfax", "Captain", "Rory"),
    PersonSpec(44, "Beatrice", "Hawthorne", "Duchess", "Bea"),
    PersonSpec(45, "Corbin", "Aldridge", "Sir", "Corby"),
    PersonSpec(46, "Sylvie", "Marchand", "Mlle.", "Syl"),
    PersonSpec(47, "Gaspard", "Leroy", "Monsieur", "Gasp"),
    PersonSpec(48, "Amélie", "Laurent", "Mme.", "Ami"),
    PersonSpec(49, "Émile", "Perrin", "Prof.", "Milo"),
    PersonSpec(50, "Benoît", "Simon", "Dr.", "Benny"),
    PersonSpec(51, "Gaëlle", "Michel", "Miss", "Gali"),
    PersonSpec(52, "Loïc", "Girard", "Mr.", "Lois"),
    PersonSpec(53, "Maëlle", "Lefèvre", "Lady", "Mae"),
    PersonSpec(54, "Valérie", "Bonnet", "Mrs.", "Val"),
    PersonSpec(55, "Stéphane", "Blanc", "Colonel", "Steph"),
    PersonSpec(56, "Kılıç", "Yılmaz", "Bay", "Kili"),
    PersonSpec(57, "İbrahim", "Demir", "Dr.", "Ibo"),
    PersonSpec(58, "Yuki", "Takahashi", "Sensei", "Yuku"),
    PersonSpec(59, "Kenji", "Watanabe", "Inspector", "Ken"),
    PersonSpec(60, "Haruka", "Sato", "Miss", "Haru"),
    PersonSpec(61, "Min-Jun", "Park", "Mr.", "Mina"),
    PersonSpec(62, "Seo-Yeon", "Kim", "Dr.", "Seoy"),
    PersonSpec(63, "Amina", "Diallo", "Prof.", "Mimi"),
    PersonSpec(64, "Kwame", "Mensah", "Captain", "Kwa"),
    PersonSpec(65, "Tariq", "Haddad", "Judge", "Tari"),
    PersonSpec(66, "Leila", "Khoury", "Lady", "Lei"),
    PersonSpec(67, "Rohan", "Desai", "Dr.", "Roho"),
    PersonSpec(68, "Priya", "Kulkarni", "Ms.", "Pri"),
    PersonSpec(69, "Viktor", "Orlov", "Colonel", "Vik"),
    PersonSpec(70, "Anya", "Morozova", "Miss", "Anyu"),
    PersonSpec(71, "Dante", "Bellini", "Signor", "Dani"),
)

FULL_NAMES: tuple[str, ...] = tuple(p.full for p in PEOPLE)
FIRST_NAMES: tuple[str, ...] = tuple(p.first for p in PEOPLE)
ACCENTED_PEOPLE: tuple[PersonSpec, ...] = tuple(
    p for p in PEOPLE if p.ascii_full != p.full
)

WORDS: tuple[str, ...] = (
    "harbor", "lantern", "bridge", "corridor", "ledger", "compass", "clockwork", "courtyard",
    "staircase", "window", "balcony", "chimney", "cellar", "orchard", "meadow", "ridge",
    "quarry", "lighthouse", "pier", "ferry", "anchor", "rigging", "cabin", "voyage",
    "carriage", "station", "platform", "ticket", "envelope", "parchment", "inkwell", "seal",
    "archive", "library", "gallery", "chapel", "belfry", "foundry", "millstone", "granary",
    "tavern", "market", "square", "fountain", "monument", "rampart", "bastion", "citadel",
    "canyon", "glacier", "estuary", "marsh", "thicket", "hollow", "clearing", "summit",
    "horizon", "twilight", "daybreak", "midnight", "tempest", "drizzle", "squall", "breeze",
    "shadow", "whisper", "echo", "footstep", "silence", "promise",
    "walked", "paused", "listened", "waited", "climbed", "crossed", "turned", "knocked",
    "opened", "closed", "folded", "carried", "lifted", "dropped", "traced", "counted",
    "checked", "marked", "copied", "signed", "stared", "glanced", "nodded", "shrugged",
    "smiled", "frowned", "hesitated", "hurried", "lingered", "returned", "departed", "arrived",
    "gathered", "scattered", "followed", "guided", "guarded", "watched", "remembered", "forgot",
    "studied", "measured", "repaired", "polished", "locked", "unlocked", "kindled", "extinguished",
    "settled", "vanished",
    "quiet", "steady", "narrow", "steep", "shallow", "distant", "hollow", "weathered",
    "tarnished", "polished", "wooden", "iron", "copper", "silver", "golden", "crimson",
    "slate", "amber", "pale", "dim", "bright", "crisp", "damp", "cold",
    "warm", "heavy", "light", "swift", "slow", "careful", "sudden", "gentle",
    "firm", "stern", "calm", "eager", "weary", "restless", "silent", "patient",
    "quietly", "slowly", "quickly", "softly", "clearly",
    "hello", "wait", "stop", "come", "stay", "look", "listen", "here",
    "there", "now", "soon", "later", "never", "always", "maybe", "perhaps",
    "tonight", "morning", "yesterday", "tomorrow", "inside", "outside", "upstairs", "downstairs",
    "enough",
    "café", "naïve", "résumé", "façade", "fiancé", "cliché", "éclair", "garçon",
    "protégé", "rôle", "château", "piñata", "über", "soirée", "détente", "matinée",
    "attaché", "passé", "risqué", "soufflé", "touché", "vis-à-vis", "coöperate", "zoölogy",
    "jalapeño",
    "well-known", "half-open", "long-forgotten", "red-brick", "wind-swept",
    "silver-rimmed", "rain-soaked", "hand-carved", "stone-walled", "oak-panelled",
    "low-voiced", "far-off", "snow-covered", "dim-lit", "sea-worn",
    "brass-bound", "moss-grown", "sun-bleached", "frost-bitten", "mist-shrouded",
    "high-ceilinged", "wide-eyed", "sharp-edged", "time-worn", "salt-stained",
)

REPORTING_VERBS: tuple[str, ...] = (
    "said", "asked", "replied", "whispered", "muttered", "answered",
    "added", "called", "murmured", "warned", "insisted", "explained",
)

DIALECT_APOSTROPHES: tuple[str, ...] = (
    "'em", "'tis", "'twas", "'90s", "'80s", "dogs'", "boys'", "girls'",
    "sailors'", "captains'", "goin'", "runnin'", "talkin'", "an'", "o'",
    "don't", "won't", "can't", "couldn't", "she'd", "he'll",
    "’em", "’tis", "’twas", "’90s", "dogs’", "boys’", "goin’", "an’", "don’t", "won’t",
)

SIGNS_AND_TITLES: tuple[str, ...] = (
    "Harbor Ferry", "Night Watch", "Closed for Winter", "East Gate",
    "Old Mill Road", "Keep Clear", "No Entry", "North Pier",
    "The Brass Compass", "Winter Ledger", "Iron Foundry", "West Tower",
)

TEST_MUSIC_CHARS: tuple[str, ...] = ("♪", "♫")
TEST_ELONGATION_CHARS: tuple[str, ...] = ("~", "～")
TEST_DASH_SIGNS: tuple[str, ...] = ("─", "━", "―")
TEST_SCENE_BREAK_ORNAMENTS: tuple[str, ...] = (
    "•", "·", "▪", "◦", "‣", "∙", "■", "□", "◆", "●", "▲", "─", "━", "―", "◇", "○", "█", "△", "▫", "✧", "❄",
)
TEST_PRESERVED_SIGNS: tuple[str, ...] = ("?", "!", ",", ";", ":", "(", ")", "$", "%")

TEST_CHAR_CLASS_TABLE: tuple[tuple[str, str, str | None], ...] = (
    ("©", "verbalize", "copyright"),
    ("®", "verbalize", "registered trademark"),
    ("™", "verbalize", "trademark"),
    ("&", "verbalize", "and"),
    ("@", "verbalize", "at"),
    ("%", "verbalize", "percent"),
    ("°", "verbalize", "degrees"),
    ("№", "verbalize", "number"),
    ("§", "verbalize", "section"),
    ("±", "verbalize", "plus or minus"),
    ("×", "verbalize", "times"),
    ("÷", "verbalize", "divided by"),
    ("≠", "verbalize", "not equal to"),
    ("≤", "verbalize", "at most"),
    ("≥", "verbalize", "at least"),
    ("∞", "verbalize", "infinity"),
    ("→", "verbalize", "right arrow"),
    ("←", "verbalize", "left arrow"),
    ("★", "verbalize", "star"),
    ("☆", "verbalize", "star"),
    ("♥", "verbalize", "heart"),
    ("†", "verbalize", ""),
    ("‡", "verbalize", ""),
    ("◆", "scene_break", None),
    ("◇", "scene_break", None),
    ("■", "scene_break", None),
    ("□", "scene_break", None),
    ("●", "scene_break", None),
    ("○", "scene_break", None),
    ("•", "scene_break", None),
    ("·", "scene_break", None),
    ("─", "scene_break", None),
    ("━", "scene_break", None),
    ("✧", "scene_break", None),
    ("❄", "scene_break", None),
    ("♪", "music", None),
    ("♫", "music", None),
    ("~", "elongation", None),
    ("～", "elongation", None),
    ("a", "speakable", None),
    ("Z", "speakable", None),
    ("é", "speakable", None),
    ("0", "speakable", None),
    (" ", "speakable", None),
    ("\t", "speakable", None),
    ("\n", "speakable", None),
    (".", "speakable", None),
    (",", "speakable", None),
    ("—", "speakable", None),
    ("$", "speakable", None),
    ("£", "speakable", None),
    ("€", "speakable", None),
    ("¥", "speakable", None),
    ("₹", "speakable", None),
    ("₩", "speakable", None),
    ("漢", "speakable", None),
    ("あ", "speakable", None),
    ("😀", "review", None),
    ("🚀", "review", None),
    ("☠", "review", None),
    ("\ufffd", "review", None),
    ("\x00", "review", None),
    ("\x07", "review", None),
)

TEST_KANA_CHARS: tuple[str, ...] = (
    "あ", "い", "う", "え", "お", "か", "の", "へ", "ん",
    "ア", "イ", "ウ", "カ", "ソ", "ツ", "ン", "ヲ", "ー",
)
TEST_NON_KANA_CHARS: tuple[str, ...] = (
    "a", "Z", "0", " ", ".", "—", "漢", "é", "!", "?", "ß", "Я", "Ω",
)

PROTECTED_LABELS: tuple[str, ...] = (
    "NARRATOR", "narrator", "Narrator", "  NARRATOR  ", "NARRATION", "NARRATIVE",
    "UNKNOWN", "unknown", "UN-KNOWN", "un known", "UN.KNOWN", "ÚNKNOWN",
)
GROUP_LABELS: tuple[str, ...] = (
    "CROWD", "TWINS", "CLARA AND ARTHUR", "JOSÉ/HÉLÈNE (DUAL)", "GROUP",
    "CHORUS", "BOTH GIRLS", "RENÉ & ZOË", "EVERYONE", "VOICES", "UNISON",
    "THE CROWD", "ALL PASSENGERS + CREW",
)
# Excludes ONE OF THE TWINS per app/tests/test_speaker_identity.py.
SINGLE_PERSON_GROUP_MENTIONS: tuple[str, ...] = (
    "A MAN IN THE CROWD",
    "THE MOTHER OF THE TWINS",
    "ONE MAN IN THE CROWD",
    "A WOMAN IN THE CROWD",
    "A SOLDIER IN THE GROUP",
    "THE CHILD IN THE CROWD",
)
