"""Regenerate the checked-in OpenAPI and ordered route contract snapshots."""

import argparse
import json
import os
from pathlib import Path

from utils import atomic_json_write, file_lock
from book_state_transaction import JOURNAL, ensure_book_state, apply_book_state_locked


# Opt out of ONNX Runtime default telemetry before importing app modules (#4573).
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

CONTRACT_DIR = Path(__file__).with_name("api_contract")
OPENAPI_SNAPSHOT = CONTRACT_DIR / "openapi.json"
ROUTES_SNAPSHOT = CONTRACT_DIR / "routes.json"


def get_route_manifest(application):
    """Return the ordered public routing contract for a FastAPI application."""
    from api_routes import get_app_routes
    return [
        {
            "index": index,
            "methods": route["methods"],
            "name": route["name"],
            "path": route["path"],
            "type": route["type"],
        }
        for index, route in enumerate(get_app_routes(application))
    ]


def write_json_snapshot(path, data):
    """Write deterministic, reviewable JSON to a contract snapshot."""
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(data, path, sort_keys=True, trailing_newline=True, newline="\n", allow_nonatomic_fallback=False)


def write_snapshots(application, contract_dir=CONTRACT_DIR):
    """Write OpenAPI and ordered route snapshots for application."""
    contract_dir = Path(contract_dir)
    openapi_path = contract_dir / OPENAPI_SNAPSHOT.name
    routes_path = contract_dir / ROUTES_SNAPSHOT.name
    replacements = {
        openapi_path.name: (json.dumps(application.openapi(), indent=2, sort_keys=True,
                                       ensure_ascii=False) + "\n").encode("utf-8"),
        routes_path.name: (json.dumps(get_route_manifest(application), indent=2, sort_keys=True,
                                      ensure_ascii=False) + "\n").encode("utf-8"),
    }
    contract_dir.mkdir(parents=True, exist_ok=True)
    # The existing flat-artifact transaction also covers this two-file contract.
    with ensure_book_state(contract_dir):
        apply_book_state_locked(contract_dir, replacements, [])
    return openapi_path, routes_path


def _route_key(route):
    return (route["path"], tuple(route["methods"]), route["name"], route["type"])


def _operations(openapi):
    methods = {"delete", "get", "head", "options", "patch", "post", "put", "trace"}
    return {
        (method.upper(), path): operation
        for path, path_item in openapi.get("paths", {}).items()
        for method, operation in path_item.items()
        if method in methods
    }


def compare_contracts(expected_openapi, expected_routes, actual_openapi, actual_routes):
    """Return deterministic, human-readable differences between two contracts."""
    differences = []
    expected_route_keys = [_route_key(route) for route in expected_routes]
    actual_route_keys = [_route_key(route) for route in actual_routes]
    expected_route_set = set(expected_route_keys)
    actual_route_set = set(actual_route_keys)
    differences.extend(f"Route removed: {'/'.join(key[1])} {key[0]} ({key[2]})"
                       for key in sorted(expected_route_set - actual_route_set))
    differences.extend(f"Route added: {'/'.join(key[1])} {key[0]} ({key[2]})"
                       for key in sorted(actual_route_set - expected_route_set))
    shared_route_keys = expected_route_set & actual_route_set
    expected_shared_routes = [key for key in expected_route_keys if key in shared_route_keys]
    actual_shared_routes = [key for key in actual_route_keys if key in shared_route_keys]
    if expected_shared_routes != actual_shared_routes:
        actual_indexes = {key: index for index, key in enumerate(actual_shared_routes)}
        for old_index, key in enumerate(expected_shared_routes):
            new_index = actual_indexes[key]
            if old_index != new_index:
                differences.append(
                    f"Route reordered: {'/'.join(key[1])} {key[0]} {old_index} -> {new_index}"
                )

    expected_operations = _operations(expected_openapi)
    actual_operations = _operations(actual_openapi)
    differences.extend(f"Operation removed: {method} {path}"
                       for method, path in sorted(expected_operations.keys() - actual_operations.keys()))
    differences.extend(f"Operation added: {method} {path}"
                       for method, path in sorted(actual_operations.keys() - expected_operations.keys()))
    for method, path in sorted(expected_operations.keys() & actual_operations.keys()):
        if expected_operations[(method, path)] != actual_operations[(method, path)]:
            differences.append(f"Operation changed: {method} {path}")

    expected_schemas = expected_openapi.get("components", {}).get("schemas", {})
    actual_schemas = actual_openapi.get("components", {}).get("schemas", {})
    differences.extend(f"Schema removed: {name}" for name in sorted(expected_schemas.keys() - actual_schemas.keys()))
    differences.extend(f"Schema added: {name}" for name in sorted(actual_schemas.keys() - expected_schemas.keys()))
    constraint_keys = (
        "default", "enum", "exclusiveMaximum", "exclusiveMinimum", "maximum",
        "maxItems", "maxLength", "minimum", "minItems", "minLength", "pattern", "type",
    )
    for name in sorted(expected_schemas.keys() & actual_schemas.keys()):
        expected_schema = expected_schemas[name]
        actual_schema = actual_schemas[name]
        expected_required = set(expected_schema.get("required", []))
        actual_required = set(actual_schema.get("required", []))
        differences.extend(f"Required field removed: {name}.{field}"
                           for field in sorted(expected_required - actual_required))
        differences.extend(f"Required field added: {name}.{field}"
                           for field in sorted(actual_required - expected_required))
        expected_properties = expected_schema.get("properties", {})
        actual_properties = actual_schema.get("properties", {})
        differences.extend(f"Schema property removed: {name}.{field}"
                           for field in sorted(expected_properties.keys() - actual_properties.keys()))
        differences.extend(f"Schema property added: {name}.{field}"
                           for field in sorted(actual_properties.keys() - expected_properties.keys()))
        for field in sorted(expected_properties.keys() & actual_properties.keys()):
            before = expected_properties[field]
            after = actual_properties[field]
            for key in constraint_keys:
                if before.get(key) != after.get(key):
                    differences.append(
                        f"Schema constraint changed: {name}.{field}.{key}: "
                        f"{before.get(key)!r} -> {after.get(key)!r}"
                    )
        if expected_schema != actual_schema and not any(
            line.startswith((f"Required field added: {name}.",
                             f"Required field removed: {name}.",
                             f"Schema property added: {name}.",
                             f"Schema property removed: {name}.",
                             f"Schema constraint changed: {name}."))
            for line in differences
        ):
            differences.append(f"Schema changed: {name}")
    return differences


def check_snapshots(application, contract_dir=CONTRACT_DIR):
    """Compare current contracts to disk without writing either snapshot."""
    contract_dir = Path(contract_dir)
    try:
        with file_lock(str(contract_dir / JOURNAL)):
            if (contract_dir / JOURNAL).exists():
                raise ValueError("API contract publication was interrupted; regenerate snapshots to recover.")
            expected_openapi = json.loads(
                (contract_dir / OPENAPI_SNAPSHOT.name).read_text(encoding="utf-8"))
            expected_routes = json.loads(
                (contract_dir / ROUTES_SNAPSHOT.name).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"API contract snapshots are missing or invalid: {contract_dir}") from exc
    return compare_contracts(
        expected_openapi, expected_routes, application.openapi(), get_route_manifest(application)
    )


def main():
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report drift without writing snapshots")
    args = parser.parse_args()
    import app as app_module

    if args.check:
        differences = check_snapshots(app_module.app)
        if differences:
            print("API contract drift detected:")
            for difference in differences:
                print(f"- {difference}")
            raise SystemExit(1)
        print("API contract snapshots match.")
        return
    openapi_path, routes_path = write_snapshots(app_module.app)
    print(f"Updated {openapi_path}")
    print(f"Updated {routes_path}")


if __name__ == "__main__":
    main()
