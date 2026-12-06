"""Regenerate the synthetic multi-script name fixture used by property tests.

The fixture (``app/tests/fixtures/faker_names.json``) holds person names per
Unicode script and company base names, drawn once from Faker with a fixed seed.
Tests read the committed file and never import Faker. A seeded Faker run is
reproducible only for one Faker version: locales such as ``si_LK`` and
``mk_MK`` do not exist in 40.20.0, and Faker does not promise that seeded output
stays the same across releases. So the generator refuses any Faker version
except the pin in ``app/requirements-fixtures.txt``. A version bump therefore
shows up as a reviewable fixture diff, not as tests that quietly change their
inputs. CI does not install that file and does not run this script: the
committed fixture is the reviewed artifact.

Regenerate or check, from the root of the checkout or worktree to update, with
any Python 3.10+ interpreter that has the pin installed::

    python -m pip install -r app/requirements-fixtures.txt
    python tools/generate_faker_names.py          # rewrite the fixture
    python tools/generate_faker_names.py --check  # compare only

The script writes beside itself, so in a worktree with no ``app/env`` run the
worktree's copy with the main checkout's interpreter:
``<main checkout>/app/env/bin/python tools/generate_faker_names.py``.

Exit codes: 0 the fixture matches (or was written), 1 the fixture is stale,
2 bad arguments, 3 the pin or Faker is missing, or Faker is not the pinned version.

Faker has no locale for Telugu, Kannada, Malayalam or Gurmukhi names, so those
scripts are not in the fixture, and the other suites cover them only thinly:
``app/tests/test_property_speaker_identity.py`` has one Telugu word in
``_NAME_WORDS`` and two Telugu and two Kannada letter+mark pairs in its mark
table, and no Malayalam or Gurmukhi at all. Malayalam and Gurmukhi appear only
in a few example tests in ``app/tests/test_speaker_identity.py``.
"""
import argparse
import json
import re
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIXTURE = REPO / "app" / "tests" / "fixtures" / "faker_names.json"
REQUIREMENTS = REPO / "app" / "requirements-fixtures.txt"
SEED = 2026
PER_KIND = 3  # first names, last names and full names per locale
EXIT_STALE = 1
EXIT_WRONG_FAKER = 3  # 2 is argparse's usage error

# Script -> locales whose names are written in that script. Checked by the
# fixture test against the Unicode name of every letter, not the locale code.
SCRIPT_LOCALES = {
    "latin_diacritic": ["cs_CZ", "de_DE", "es_ES", "fr_FR", "hu_HU", "is_IS", "pl_PL",
                        "pt_BR", "ro_RO", "sk_SK", "tr_TR", "vi_VN", "lv_LV", "hr_HR",
                        "ga_IE", "az_AZ"],
    "latin_plain": ["en_US", "en_GB"],
    "cyrillic": ["ru_RU", "uk_UA", "bg_BG", "mk_MK"],
    "greek": ["el_GR"],
    "devanagari": ["hi_IN", "mr_IN", "ne_NP"],
    "bengali": ["bn_BD"],
    "gujarati": ["gu_IN"],
    "oriya": ["or_IN"],
    "tamil": ["ta_IN"],
    "sinhala": ["si_LK"],
    "thai": ["th_TH"],
    "hebrew": ["he_IL"],
    "arabic": ["ar_SA", "fa_IR"],
    "georgian": ["ka_GE"],
    "armenian": ["hy_AM"],
    "cjk": ["zh_CN", "zh_TW", "ja_JP"],
    "hangul": ["ko_KR"],
}


class FakerPinError(Exception):
    """The installed Faker cannot reproduce the pinned draw."""


def get_pinned_version():
    """The Faker version pinned in app/requirements-fixtures.txt."""
    text = REQUIREMENTS.read_text(encoding="utf-8")
    match = re.search(r"^Faker==(\S+)\s*$", text, re.M)
    if not match:
        raise FakerPinError(f"no Faker==<version> pin in {REQUIREMENTS}")
    return match.group(1)


def get_display_path(path):
    try:
        return path.relative_to(REPO)
    except ValueError:
        return path


def build_fixture():
    """Return the fixture dict, drawn from the pinned Faker with a fixed seed."""
    pinned = get_pinned_version()
    try:
        import faker
        from faker import Faker
    except ImportError as exc:
        raise FakerPinError(f"Faker is not installed ({exc}); "
                            "install the pin from app/requirements-fixtures.txt") from exc
    if faker.VERSION != pinned:
        raise FakerPinError(f"Faker {faker.VERSION} is installed but {pinned} is pinned; "
                            "install the pin from app/requirements-fixtures.txt")
    warnings.simplefilter("ignore")
    names = {}
    company_bases = []
    for script, locales in SCRIPT_LOCALES.items():
        drawn = []
        for locale in locales:
            generator = Faker(locale)
            generator.seed_instance(SEED)
            for kind in ("first_name", "last_name", "name"):
                drawn.extend(getattr(generator, kind)() for _ in range(PER_KIND))
            company_bases.extend(generator.last_name() for _ in range(2))
        names[script] = sorted(set(drawn))
    kana = Faker("ja_JP")
    kana.seed_instance(SEED)
    names["kana"] = sorted({kana.kana_name() for _ in range(3 * PER_KIND)}
                           | {kana.first_kana_name() for _ in range(PER_KIND)})
    return {
        "generator": "tools/generate_faker_names.py",
        "faker": pinned,
        "seed": SEED,
        "names": names,
        "company_bases": sorted(set(company_bases)),
    }


def render(fixture):
    return json.dumps(fixture, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help=f"exit {EXIT_STALE} if the committed fixture differs from a fresh draw")
    args = parser.parse_args(argv)
    try:
        text = render(build_fixture())
    except FakerPinError as exc:
        print(exc, file=sys.stderr)
        return EXIT_WRONG_FAKER
    if args.check:
        current = FIXTURE.read_text(encoding="utf-8") if FIXTURE.exists() else ""
        if current != text:
            print(f"{get_display_path(FIXTURE)} is stale; run tools/generate_faker_names.py")
            return EXIT_STALE
        print(f"{get_display_path(FIXTURE)} matches the pinned Faker draw")
        return 0
    # LF on every platform, so a Windows regeneration is byte-identical.
    FIXTURE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {get_display_path(FIXTURE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
