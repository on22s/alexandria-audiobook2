"""Check DOCX and OPDS names before ElementTree expands namespaces."""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
from xml.parsers import expat


MAX_NAMESPACE_CHARS = 1_000
MAX_DECLARATIONS = 200_000
# ElementTree caches distinct names. Count repeated uses separately so a
# large Word document can reuse its ordinary tags up to the DOCX node limit.
# Budgets count PEP 393 string storage bytes (1, 2, or 4 bytes per char) so a
# non-BMP code point in a URI cannot quadruple memory via Py_UCS4 widening.
MAX_DISTINCT_EXPANDED_CHARS = 4 * 1024**2
MAX_NAME_CHARS = 64 * 1024**2


class XmlAttributeLimitError(ValueError):
    """The retained attributes exceed the caller's remaining budget."""


@dataclass(frozen=True, slots=True)
class XmlNameUsage:
    declarations: int
    distinct_chars: int
    total_chars: int


def _str_width(text: str) -> int:
    if text.isascii():
        return 1
    peak = max(text)
    if peak <= '\xff':
        return 1
    return 2 if peak <= '\uffff' else 4


def _make_parse_error(exc: expat.ExpatError) -> ET.ParseError:
    error = ET.ParseError(str(exc))
    error.code = exc.code
    error.position = (exc.lineno, exc.offset)
    return error


def check_xml_names(
    data: str | bytes,
    *,
    max_depth: int | None = None,
    max_nodes: int | None = None,
    max_attributes: int | None = None,
    max_declarations: int | None = None,
    max_distinct_expanded_chars: int | None = None,
    max_name_chars: int | None = None,
) -> XmlNameUsage:
    """Run Expat without namespaces. Even a single start tag can exceed
    the budget before a namespace-aware parser delivers its attributes.
    """
    decl_limit = MAX_DECLARATIONS if max_declarations is None else max_declarations
    distinct_limit = (
        MAX_DISTINCT_EXPANDED_CHARS
        if max_distinct_expanded_chars is None
        else max_distinct_expanded_chars
    )
    name_limit = MAX_NAME_CHARS if max_name_chars is None else max_name_chars

    bindings: dict[str, tuple[str, int]] = {
        'xml': ('http://www.w3.org/XML/1998/namespace', 1),
    }
    undo: list[tuple[int, str, tuple[str, int] | None]] = []
    depth = nodes = attributes = declarations = 0
    distinct: set[tuple[str, str]] = set()
    distinct_chars = total = 0

    def count_name(name: str, *, attribute: bool = False) -> None:
        nonlocal distinct_chars, total
        prefix, colon, local = name.rpartition(':')
        if len(prefix) > MAX_NAMESPACE_CHARS:
            raise ValueError('XML namespace prefix is too long')
        # The default namespace never applies to an unprefixed attribute.
        binding = bindings.get(prefix) if colon or not attribute else None
        local_width = _str_width(local)
        if binding is not None and binding[0]:
            uri, uri_width = binding
            width = uri_width if uri_width >= local_width else local_width
            size = (len(uri) + len(local) + 2) * width  # {uri}local
            if (uri, local) not in distinct:
                distinct_chars += size
                if distinct_chars > distinct_limit:
                    raise ValueError('XML namespace names exceed the distinct name limit')
                distinct.add((uri, local))
        else:
            size = len(local) * local_width
        total += size
        if total > name_limit:
            raise ValueError('XML namespace names exceed the document limit')

    def is_declaration(key: str) -> bool:
        return key == 'xmlns' or key.startswith('xmlns:')

    def start(name: str, attrs: dict[str, str]) -> None:
        nonlocal depth, nodes, attributes, declarations
        depth += 1
        nodes += 1
        if ((max_depth is not None and depth > max_depth)
                or (max_nodes is not None and nodes > max_nodes)):
            raise ValueError('XML exceeds depth or node limit')
        # Declarations apply to the whole tag, even attributes to their left.
        for key, uri in attrs.items():
            if is_declaration(key):
                declarations += 1
                if declarations > decl_limit:
                    raise ValueError('Too many XML namespace declarations')
                prefix = key[6:]
                if len(prefix) > MAX_NAMESPACE_CHARS or len(uri) > MAX_NAMESPACE_CHARS:
                    raise ValueError('XML namespace prefix or URI is too long')
                undo.append((depth, prefix, bindings.get(prefix)))
                bindings[prefix] = (uri, _str_width(uri))
        count_name(name)
        for key in attrs:
            if not is_declaration(key):
                attributes += 1
                if max_attributes is not None and attributes > max_attributes:
                    raise XmlAttributeLimitError('XML exceeds attribute limit')
                count_name(key, attribute=True)

    def end(_name: str) -> None:
        nonlocal depth
        while undo and undo[-1][0] == depth:
            _, prefix, previous = undo.pop()
            if previous is None:
                del bindings[prefix]
            else:
                bindings[prefix] = previous
        depth -= 1

    def refuse_doctype(*_args) -> None:
        raise ValueError('XML DOCTYPE and DTD entities are unsupported')

    parser = expat.ParserCreate(intern=None)
    parser.StartDoctypeDeclHandler = refuse_doctype
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    try:
        parser.Parse(data, True)
    except expat.ExpatError as exc:
        raise _make_parse_error(exc) from exc
    except LookupError as exc:
        raise ValueError('Unsupported XML encoding') from exc
    finally:
        parser.StartDoctypeDeclHandler = None
        parser.StartElementHandler = None
        parser.EndElementHandler = None
    return XmlNameUsage(
        declarations=declarations,
        distinct_chars=distinct_chars,
        total_chars=total,
    )
