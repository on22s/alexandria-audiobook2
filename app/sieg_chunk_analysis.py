"""Immutable Step 1 quote readings shared by planning, validation and recovery."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeAlias

if TYPE_CHECKING:
    from lara_single_quote_marks import DashSpeech, OpenSpeech, ReplyRange
    from quotation_style import BookMarks


Range = tuple[int, int]
Single = tuple[int, int, int, int]
Pair = tuple[int, int, tuple[int, ...]]
Span: TypeAlias = tuple[int, int, "str | OpenSpeech | DashSpeech | ReplyRange | None"]
Regions = tuple[Mapping[str, str], ...]


_REQUIRED = frozenset({
    "regions", "repairs", "chunk_quote_context", "initial_depth", "final_depth",
    "nested_single_quoted_speech", "uncertain_single_quoted_speech",
    "adopted_single_quote_spans", "unadopted_single_quote_spans", "outer_quote_pairs",
})
_NESTED_ANALYSES = (
    "unmasked_analysis", "older_quote_analysis", "unsettled_quote_analysis", "last_quote_analysis",
)
_EMPTY_CONTEXT = MappingProxyType({})


class ListSnapshot(tuple):
    """Remember which sequences were lists for callers of the old mapping API."""

    __slots__ = ()

    def __new__(cls, values):
        return super().__new__(cls, map(_freeze, values))


def _freeze(value):
    if isinstance(value, ChunkAnalysis):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(part) for key, part in value.items()})
    if isinstance(value, list):
        return ListSnapshot(value)
    if type(value) is tuple:
        return () if not value else tuple(map(_freeze, value))
    if isinstance(value, set):
        return frozenset(value)
    return value


def _copy(value):
    if isinstance(value, ChunkAnalysis):
        return dict(value)
    if isinstance(value, MappingProxyType):
        return {key: _copy(part) for key, part in value.items()}
    if isinstance(value, ListSnapshot):
        return list(map(_copy, value))
    if type(value) is tuple:
        return tuple(map(_copy, value))
    return value


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ChunkAnalysis(Mapping[str, Any]):
    """One reading. Use attributes internally and replace it to derive another.

    Legacy facade callers index, unpack and compare sparse dictionaries of
    lists. Mapping reads give them detached containers. The attributes keep
    immutable rows and offsets, including the readings of earlier versions.
    """

    regions: Regions = ()
    repairs: tuple[Mapping[str, str | int], ...] = ()
    chunk_quote_context: Mapping[str, object] = field(default_factory=lambda: _EMPTY_CONTEXT)
    initial_depth: int = 0
    final_depth: int = 0
    initial_outer_opener: str | None = None
    final_outer_opener: str | None = None
    previous_quote_tail: str = ""
    unmarked_start: bool | None = None
    nested_single_quoted_speech: bool = False
    uncertain_single_quoted_speech: bool = False
    adopted_single_quote_spans: tuple[Single, ...] = ()
    unadopted_single_quote_spans: tuple[Single, ...] = ()
    outer_quote_pairs: tuple[Pair, ...] = ()
    outer_quote_closers: tuple[int, ...] = ()
    doubled_quote_closers: tuple[int, ...] = ()
    inner_quote_terms: tuple[Range, ...] = ()
    quoted_term_ranges: tuple[Range, ...] = ()
    single_speeches: tuple[Pair, ...] = ()
    open_single_ranges: tuple[tuple[int, int, tuple[int, ...], bool, int], ...] = ()
    single_quote_roles: tuple[Span, ...] = ()
    source_label_hints: tuple[int, ...] = ()
    unresolved_single_boundary: bool = False
    joined_single_quote_paragraphs: bool = False
    tagged_single_speech: bool = False
    tagged_single_regions: Regions = ()
    exact_sibling_regions: bool = False
    exact_displayed_object: bool = False
    nested_straight: bool = False

    carried_speech_restart: Range | None = None
    carried_german_inches: tuple[int, ...] = ()
    unverified_carried_ranges: tuple[Range, ...] = ()
    unverified_quote_ranges: tuple[Range, ...] = ()
    unverified_quote_split: bool = False
    unverified_open_end: bool = False
    carry_cut_word_roles: bool = False
    check_cut_word_roles: bool = False
    unsettled_regions: tuple[int, ...] = ()
    closes_carried_speech: bool = False
    reads_post_carry: bool = False
    reads_damaged_marks: bool = False
    reads_later_marks: bool = False
    reads_settled_marks: bool = False
    later_quote_reading: bool = False
    post_carry_start: int | None = None
    runs_on: bool = False
    reserve_auto_note: bool = False

    dialogue_dashes: tuple[int, ...] = ()
    dash_credit_ranges: tuple[Range, ...] = ()
    dash_quote_marks: tuple[int, ...] = ()
    dash_speeches: tuple[Span, ...] = ()
    dash_title_hint: bool = False
    released_dash_turns: bool = False
    unverified_dash: bool = False
    unverified_dash_prefixes: tuple[str, ...] = ()
    reply_ranges: tuple[tuple[int, int, bool], ...] = ()
    lexical_dash_singles: Mapping[int, Single | None] | None = None
    lexical_earlier_reading: bool = False
    lexical_title_context: bool | None = None
    is_lexical_question: bool = False
    paired_text: str | None = None

    auto_quote_spans: tuple[Span, ...] = ()
    auto_quote_defaults: tuple[Span, ...] = ()
    auto_quote_straight_defaults: tuple[Span, ...] = ()
    auto_quote_continuations: tuple[int, ...] = ()
    auto_quote_abstentions: tuple[Mapping[str, int | str], ...] = ()
    auto_quote_unpaired_ranges: tuple[Range, ...] = ()
    auto_quote_unverified: bool = False
    auto_quote_marks_agree: bool = False
    auto_quote_strict_unbalanced: bool = False
    auto_quote_pause_unverified: bool = False
    auto_quote_literal_cut: bool = False
    auto_quote_pauses: tuple[Span, ...] | None = None
    auto_quote_original: Mapping[str, object] | None = None
    open_turn_after_pause: bool = False

    marks: BookMarks | None = None
    html_lines: Mapping[int, str | None] | None = None
    html_roles: Mapping[str, str] | None = None
    html_hints: tuple[int, ...] = ()
    html_attributes: bool = False
    system_masked_source: str | None = None
    system_unverified_rows: tuple[int, ...] = ()
    system_mask_alternatives: tuple[ChunkAnalysis, ...] = ()
    unmasked_analysis: ChunkAnalysis | None = None
    wrong_speech_end: int | None = None

    checkpoint_regions: tuple[Mapping[str, str | bool | tuple[str, ...] | None], ...] = ()
    unclosed_quote_regions: Regions | None = None
    older_nested_regions: Regions = ()
    older_tagged_single_regions: Regions = ()
    older_quote_first_dash_regions: Regions = ()
    older_quote_first_dash_speeches: tuple[Span, ...] = ()
    settled_single_roles: tuple[Span, ...] = ()
    older_quote_analysis: ChunkAnalysis | None = None
    unsettled_quote_analysis: ChunkAnalysis | None = None
    last_quote_analysis: ChunkAnalysis | None = None

    # A reading can explicitly set a default, e.g. an unclosed split of None
    # means that the reader checked for lost closers and found none.
    _explicit: frozenset[str] = field(default=_REQUIRED, repr=False)

    def __post_init__(self):
        for name in _NESTED_ANALYSES:
            value = getattr(self, name)
            if value is not None and not isinstance(value, ChunkAnalysis):
                object.__setattr__(self, name, as_chunk_analysis(value))
        alternatives = self.system_mask_alternatives
        if alternatives and any(not isinstance(item, ChunkAnalysis) for item in alternatives):
            object.__setattr__(self, "system_mask_alternatives", tuple(map(as_chunk_analysis, alternatives)))
        for name, default in _DEFAULTS.items():
            value = getattr(self, name)
            if value is not default and (
                    isinstance(value, (list, tuple, set))
                    or (isinstance(value, Mapping) and not isinstance(value, ChunkAnalysis))):
                object.__setattr__(self, name, _freeze(value))

    def __bool__(self) -> bool:
        return bool(self._explicit) or any(self)  # A legacy callback may supply an empty dict.

    def __deepcopy__(self, memo):
        return self  # Every reachable value is immutable.

    def region_rows(self) -> list[dict]:
        """Make editable, JSON-ready rows at a segmentation boundary."""
        return [dict(row) for row in self.regions]

    def with_unclosed(self, regions) -> ChunkAnalysis:
        return replace(self, unclosed_quote_regions=regions, _explicit=self._explicit | {"unclosed_quote_regions"})

    def with_pause(self, changes: dict) -> ChunkAnalysis:
        """Remember just the overrides so later markup belongs to both readings."""
        original = {key: self.get(key) for key in changes}
        if original == changes:
            return self
        return replace(self, **changes, auto_quote_original=original,
                       _explicit=self._explicit | frozenset(changes))

    def before_pause(self) -> ChunkAnalysis:
        original = self.auto_quote_original
        if not original:
            return self
        values = {k: v if v is not None else _DEFAULTS[k] for k, v in original.items()}
        restored_explicit = {
            k for k, v in original.items()
            if v is not None and (k in _REQUIRED or _is_default_value(k, v))
        }
        dropped = (frozenset(original) - restored_explicit) | {"auto_quote_original"}
        return replace(self, **values, auto_quote_original=None,
                       _explicit=(self._explicit - dropped) | restored_explicit)

    def __getitem__(self, key: str) -> Any:
        if key not in self:
            raise KeyError(key)
        return _copy(getattr(self, key))

    def __contains__(self, key: object) -> bool:
        return (isinstance(key, str) and key in _DEFAULTS
                and (key in self._explicit or getattr(self, key) is not _DEFAULTS[key]))

    def __iter__(self) -> Iterator[str]:
        return (name for name, default in _DEFAULTS.items()
                if getattr(self, name) is not default or name in self._explicit)

    def __len__(self) -> int:
        return sum(1 for _ in self)


_DEFAULTS = {f.name: f.default for f in fields(ChunkAnalysis) if not f.name.startswith("_")}
_DEFAULTS["chunk_quote_context"] = _EMPTY_CONTEXT


def _is_default_value(key: str, value: object) -> bool:
    default = _DEFAULTS.get(key)
    return value is default or (type(value) is tuple and default == () and not value)


def as_chunk_analysis(value) -> ChunkAnalysis:
    """Accept legacy partial analyses at the facade and callback boundaries."""
    if isinstance(value, ChunkAnalysis):
        return value
    data = dict(value)
    for key in _NESTED_ANALYSES:
        if data.get(key) is not None:
            data[key] = as_chunk_analysis(data[key])
    if "system_mask_alternatives" in data:
        data["system_mask_alternatives"] = tuple(map(as_chunk_analysis, data["system_mask_alternatives"]))
    explicit = frozenset(k for k, v in data.items() if k in _REQUIRED or _is_default_value(k, v))
    return ChunkAnalysis(**data, _explicit=explicit)
