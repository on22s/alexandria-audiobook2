"""Compare unfiltered pip-audit JSON with the exact findings reviewed for AA2."""
from datetime import date
import json
from pathlib import Path
import re
import sys


# Canonical public PEP 440 versions (no leading zeros, no 0! epoch, no +local).
_PIN_PATTERN = re.compile(
    r"[a-z0-9]+(?:-[a-z0-9]+)*=="
    r"(?:[1-9][0-9]*!)?"
    r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))*"
    r"(?:(?:a|b|rc)(?:0|[1-9][0-9]*))?"
    r"(?:\.post(?:0|[1-9][0-9]*))?"
    r"(?:\.dev(?:0|[1-9][0-9]*))?"
)


def get_reviews(text):
    reviews = set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 4:
            raise ValueError(f"Expected four tab-separated fields on line {number}")
        pin, advisory, reviewed, reason = fields
        when = date.fromisoformat(reviewed)
        if (not _PIN_PATTERN.fullmatch(pin)
                or not re.fullmatch(r"GHSA(?:-[23456789cfghjmpqrvwx]{4}){3}|(?:PYSEC|CVE)-[0-9]{4}-[0-9]+", advisory)
                or when.isoformat() != reviewed
                or when > date.today()
                or not reason.strip()):
            raise ValueError(f"Invalid audit review on line {number}")
        if (pin, advisory) in reviews:
            raise ValueError(f"Duplicate review for {pin} {advisory}")
        reviews.add((pin, advisory))
    return reviews


def check_audit(report, status, reviews):
    # pip-audit exits 1 for both findings and errors. Require a complete report
    # and matching status before accepting any exclusions.
    dependencies = report["dependencies"]
    if not isinstance(dependencies, list) or not dependencies:
        raise ValueError("Empty or invalid audit report")
    findings = set()
    for package in dependencies:
        if "skip_reason" in package or not isinstance(package["vulns"], list):
            raise ValueError(f"Incomplete audit for {package['name']}")
        pin = f"{package['name']}=={package['version']}"
        for vuln in package["vulns"]:
            findings.add((pin, vuln["id"]))
    if status != int(bool(findings)):
        raise ValueError(f"Unexpected pip-audit exit {status} for {len(findings)} findings")
    for item in sorted(findings - reviews):
        print("Unreviewed:", *item)
    for item in sorted(reviews - findings):
        print("Stale review:", *item)
    if findings != reviews:
        raise ValueError("Review the changes in .github/pip-audit-exclusions.txt")
    print(f"Matched {len(findings)} reviewed advisories across {len(dependencies)} audited packages")


if __name__ == "__main__":
    exclusions, audit, status = sys.argv[1:]
    check_audit(json.loads(Path(audit).read_text(encoding="utf-8")), int(status),
                get_reviews(Path(exclusions).read_text(encoding="utf-8")))
