"""The Docker image is built from a few COPY lines, so a file that they leave out is missing in the image."""
import ast
import functools
from pathlib import Path, PurePosixPath
import re
import shlex
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
REQUIREMENT_FLAG = r"(?:-r|-c|--requirement|--constraint)[ =]\s*(\S+)"
IGNORE_TOKENS = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}


def get_ignore_rules(text):
    """Return [(regex, excluded)] for the lines of a .dockerignore file."""
    rules = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            tokens = re.split(r"(\*\*/|\*\*|\*|\?)", line.lstrip("!").strip("/"))
            regex = "".join(IGNORE_TOKENS.get(token, re.escape(token)) for token in tokens)
            rules.append((re.compile(regex), not line.startswith("!")))
    return rules


def is_ignored(path, rules):
    """Docker's rule: the last line that matches the path or one of its folders decides."""
    names = [str(name) for name in (path, *path.parents)]
    return next((excluded for regex, excluded in reversed(rules) if any(map(regex.fullmatch, names))), False)


def get_context_files(source, root, rules):
    """Yield the files that COPY takes from one source path."""
    if is_ignored(PurePosixPath(source.relative_to(root).as_posix()), rules):
        return
    if source.is_file():
        yield source
    elif source.is_dir():
        for child in sorted(source.iterdir()):
            yield from get_context_files(child, root, rules)


def get_dockerfile_steps(dockerfile, root, ignore_text):
    """Yield (instruction, text, workdir, {image path: source file}) after each line of the Dockerfile."""
    workdir, copied, rules = PurePosixPath("/"), {}, get_ignore_rules(ignore_text)
    for line in dockerfile.replace("\\\n", " ").splitlines():
        instruction, _, rest = line.strip().partition(" ")
        if instruction == "WORKDIR":
            workdir /= rest.strip()
        elif instruction == "COPY":
            *sources, target = shlex.split(rest)
            for source in (path for name in sources
                           for path in (sorted(root.glob(name)) if "*" in name else [root / name])):
                for path in get_context_files(source, root, rules):
                    inside = path.relative_to(source) if source.is_dir() else path.name
                    copied[workdir / target / inside if target.endswith("/") else workdir / target] = path
        yield instruction, rest, workdir, copied


def get_missing_requirement_files(dockerfile, root, ignore_text=""):
    """Return the files a `pip install -r` reads that no earlier COPY put in the image."""
    missing = []

    def visit(path, copied):
        source = copied.get(path)
        if source is None:
            missing.append(str(path))
            return
        for line in source.read_text(encoding="utf-8").splitlines():
            nested = re.match(REQUIREMENT_FLAG, line.strip())
            if nested:
                visit(path.parent / nested[1], copied)

    for instruction, rest, workdir, copied in get_dockerfile_steps(dockerfile, root, ignore_text):
        if instruction == "RUN" and "pip install" in rest:
            for name in re.findall(REQUIREMENT_FLAG, rest):
                visit(workdir / name, copied)
    return missing


@functools.lru_cache(maxsize=None)
def get_used_modules(path):
    """Return the modules a file imports anywhere, and the scripts it names, such as "llm_enricher.py"."""
    used = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            used.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            used.add(node.module.partition(".")[0])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".py"):
            used.add(node.value[:-3])
    return used


def get_missing_root_modules(dockerfile, root, ignore_text=""):
    """Return {root module: a file that uses it} for each root module the image needs and lacks."""
    *_, (_, _, workdir, copied) = get_dockerfile_steps(dockerfile, root, ignore_text)
    # The app puts its own folder and the one above it on sys.path. The unit tests never run in the image.
    present = {path.stem for path in copied if path.suffix == ".py" and path.parent in (workdir, workdir / "app")}
    absent = {path.stem for path in root.glob("*.py")} - present
    missing = {}
    todo = [source for path, source in copied.items() if path.suffix == ".py" and "tests" not in path.parts]
    while todo:
        source = todo.pop()
        for name in (get_used_modules(source) & absent) - missing.keys():
            missing[name] = source.relative_to(root).as_posix()
            todo.append(root / f"{name}.py")
    return missing


def get_missing_app_files(dockerfile, root, ignore_text=""):
    """Return the app's modules, pages and prompt files that the image lacks."""
    *_, (_, _, workdir, copied) = get_dockerfile_steps(dockerfile, root, ignore_text)
    needed = (path.relative_to(root).as_posix() for pattern in (
        "app/*.py", "app/routers/*.py", "app/*.txt", "app/static/**/*.*", "*_prompts.txt") for path in root.glob(pattern) if path.is_file())
    return sorted(path for path in needed if workdir / path not in copied)


class DockerfileRequirementTests(unittest.TestCase):
    def setUp(self):
        self.dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")

    def test_every_requirement_file_is_copied_before_the_install(self):
        self.assertIn("-r app/requirements.txt", self.dockerfile)
        self.assertEqual([], get_missing_requirement_files(self.dockerfile, ROOT, self.ignore))

    def test_pip_may_change_the_python_of_the_image(self):
        """This image has the Python 3.12 of Ubuntu, and pip installs nothing into it without the setting."""
        before = self.dockerfile.partition("RUN pip install")[0]
        self.assertIn("\nFROM pytorch/pytorch:${ALEXANDRIA_PYTORCH}-cudnn9-runtime\n", before)
        self.assertIn("\nENV PIP_BREAK_SYSTEM_PACKAGES=1\n", before)

    def test_the_image_runs_todays_cards_and_a_setting_chooses_the_one_for_older_cards(self):
        """No image of PyTorch 2.14.1 runs both an RTX 50 and the cards and drivers of CUDA 12.8."""
        before = self.dockerfile.partition("\nFROM ")[0]
        self.assertEqual(["ARG ALEXANDRIA_PYTORCH=2.10.0-cuda12.8"], [line for line in before.splitlines() if line.startswith("ARG ")])
        build = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["alexandria"]["build"]
        self.assertEqual({"context": ".", "args": {"ALEXANDRIA_PYTORCH": "${ALEXANDRIA_PYTORCH:-2.10.0-cuda12.8}"}}, build)
        for name in ("README.md", "README_CN.md", "README_ES.md", "README_JA.md"):
            with self.subTest(name=name):
                self.assertIn("`ALEXANDRIA_PYTORCH=2.14.1-cuda12.6`", (ROOT / name).read_text(encoding="utf-8"))

    def test_apt_installs_only_ffmpeg_without_redundant_compiler_or_libsndfile(self):
        apt_runs = [text for inst, text, _, _ in get_dockerfile_steps(self.dockerfile, ROOT, self.ignore)
                    if inst == "RUN" and "apt-get install" in text]
        self.assertEqual(1, len(apt_runs))
        tokens = apt_runs[0].split()
        self.assertIn("ffmpeg", tokens)
        for redundant in ("libsndfile1", "g++", "make"):
            self.assertNotIn(redundant, tokens)

    def test_a_late_or_missing_copy_is_reported(self):
        install = "RUN pip install -r app/requirements.txt\n"
        requirements = "WORKDIR /alexandria\nCOPY app/requirements.txt /alexandria/app/requirements.txt\n"
        constraints = "COPY app/constraints-fastapi.txt /alexandria/app/constraints-fastapi.txt\n"
        both = requirements + constraints + install
        lost = ["/alexandria/app/constraints-fastapi.txt"]
        for text, ignore, expected in (
            (requirements + install, "", lost),
            (requirements + "RUN python -m pip install -r app/requirements.txt\n", "", lost),
            (requirements + install + constraints, "", lost),
            ("WORKDIR /alexandria\n" + install, "", ["/alexandria/app/requirements.txt"]),
            (both, "", []),
            (both, "app/", ["/alexandria/app/requirements.txt"]),
            (both, "app/constraints-*.txt", lost),
            (both, "**/constraints-fastapi.txt", lost),
            (both, "constraints-fastapi.txt", []),
            (both, "app/*.txt\n!app/requirements.txt", lost),
            ("WORKDIR /alexandria\nCOPY app/ /alexandria/app/\n" + install, "app/tests/", []),
        ):
            with self.subTest(text=text, ignore=ignore):
                self.assertEqual(expected, get_missing_requirement_files(text, ROOT, ignore))

    def test_the_image_holds_every_root_module_that_its_code_uses(self):
        self.assertEqual({}, get_missing_root_modules(self.dockerfile, ROOT, self.ignore))

    def test_the_image_holds_the_app_and_its_prompts(self):
        self.assertEqual([], get_missing_app_files(self.dockerfile, ROOT, self.ignore))
        for ignored in ("app/routers/system.py", "app/utils.py", "app/static/index.html", "persona_prompts.txt"):
            with self.subTest(ignored=ignored):
                self.assertEqual([ignored], get_missing_app_files(self.dockerfile, ROOT, f"{self.ignore}\n{ignored}"))

    def test_a_wildcard_copy_is_understood(self):
        text = self.dockerfile.replace("COPY alexandria_alignment.py", "COPY *.py")
        self.assertNotEqual(text, self.dockerfile)
        self.assertEqual({}, get_missing_root_modules(text, ROOT, self.ignore))

    def test_a_root_module_without_a_copy_is_reported(self):
        # Each name is left out of the COPY lines in turn. gpu_stats is used by the app itself,
        # alexandria_run_manifest only by other root modules, llm_enricher only as a script path.
        for name in ("alexandria_file_lock", "alexandria_run_manifest", "alexandria_zip_publication", "app_venv",
                     "gpu_stats", "llm_enricher"):
            with self.subTest(name=name):
                self.assertIn(f"{name}.py", self.dockerfile)
                self.assertEqual([name], list(get_missing_root_modules(
                    self.dockerfile.replace(f" {name}.py", ""), ROOT, self.ignore)))
                self.assertEqual([name], list(get_missing_root_modules(
                    self.dockerfile, ROOT, f"{self.ignore}\n{name}.py")))
        # Only the preparer uses llm_enricher, so its absence has to show while the preparer is absent too.
        both = self.dockerfile.replace(" alexandria_preparer_rocm_compatible.py", "").replace(" llm_enricher.py", "")
        self.assertEqual({"alexandria_preparer_rocm_compatible": "app/core.py",
                          "llm_enricher": "alexandria_preparer_rocm_compatible.py"},
                         get_missing_root_modules(both, ROOT, self.ignore))


if __name__ == "__main__":
    unittest.main()
