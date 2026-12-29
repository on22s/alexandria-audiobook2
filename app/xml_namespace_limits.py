"""Check DOCX and OPDS names before ElementTree expands namespaces."""
import xml.etree.ElementTree as ET
from xml.parsers import expat


MAX_NAMESPACE_CHARS = 1_000
MAX_DECLARATIONS = 200_000
# ElementTree caches distinct names. Count repeated uses separately so a
# large Word document can reuse its ordinary tags up to the DOCX node limit.
MAX_DISTINCT_EXPANDED_CHARS = 4 * 1024**2
MAX_NAME_CHARS = 64 * 1024**2


def check_xml_names(data: str | bytes, *, max_depth: int | None = None,
                    max_nodes: int | None = None) -> None:
    """Run Expat without namespaces. Even a single start tag can exceed
    the budget before a namespace-aware parser delivers its attributes.
    """
    bindings = {'xml': 'http://www.w3.org/XML/1998/namespace'}
    undo: list[tuple[int, str, str | None]] = []
    depth = nodes = declarations = 0
    distinct: set[tuple[str, str]] = set()
    distinct_chars = total = 0

    def count_name(name: str, *, attribute: bool = False) -> None:
        nonlocal distinct_chars, total
        prefix, colon, local = name.rpartition(':')
        if len(prefix) > MAX_NAMESPACE_CHARS:
            raise ValueError('XML namespace prefix is too long')
        # The default namespace never applies to an unprefixed attribute.
        uri = bindings.get(prefix) if colon or not attribute else None
        size = len(local)
        if uri:
            size += len(uri) + 2  # {uri}local
            if (uri, local) not in distinct:
                distinct_chars += size
                if distinct_chars > MAX_DISTINCT_EXPANDED_CHARS:
                    raise ValueError('XML namespace names exceed the distinct name limit')
                distinct.add((uri, local))
        total += size
        if total > MAX_NAME_CHARS:
            raise ValueError('XML namespace names exceed the document limit')

    def is_declaration(key: str) -> bool:
        return key == 'xmlns' or key.startswith('xmlns:')

    def start(name: str, attrs: dict[str, str]) -> None:
        nonlocal depth, nodes, declarations
        depth += 1
        nodes += 1
        if ((max_depth is not None and depth > max_depth)
                or (max_nodes is not None and nodes > max_nodes)):
            raise ValueError('XML exceeds depth or node limit')
        # Declarations apply to the whole tag, even attributes to their left.
        for key, uri in attrs.items():
            if is_declaration(key):
                declarations += 1
                if declarations > MAX_DECLARATIONS:
                    raise ValueError('Too many XML namespace declarations')
                prefix = key[6:]
                if len(prefix) > MAX_NAMESPACE_CHARS or len(uri) > MAX_NAMESPACE_CHARS:
                    raise ValueError('XML namespace prefix or URI is too long')
                undo.append((depth, prefix, bindings.get(prefix)))
                bindings[prefix] = uri
        count_name(name)
        for key in attrs:
            if not is_declaration(key):
                count_name(key, attribute=True)

    def end(_name: str) -> None:
        nonlocal depth
        while undo and undo[-1][0] == depth:
            _, prefix, uri = undo.pop()
            if uri is None:
                del bindings[prefix]
            else:
                bindings[prefix] = uri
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
        raise ET.ParseError(str(exc)) from exc
    except LookupError as exc:
        raise ValueError('Unsupported XML encoding') from exc
