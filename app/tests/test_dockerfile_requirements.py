"""The Docker image installs its requirements before it copies app/, so every file they name must be copied first."""
from pathlib import Path, PurePosixPath
import re
import shlex
import unittest

ROOT = Path(__file__).resolve().parents[2]


def get_missing_requirement_files(dockerfile, root):
    """Return the files a `pip install -r` reads that no earlier COPY put in the image."""
    workdir, copied, missing = PurePosixPath("/"), {}, []

    def visit(path):
        source = copied.get(path)
        if source is None:
            missing.append(str(path))
            return
        for line in source.read_text(encoding="utf-8").splitlines():
            nested = re.match(r"(?:-r|-c|--requirement|--constraint)[ =]\s*(\S+)", line.strip())
            if nested:
                visit(path.parent / nested[1])

    for line in dockerfile.replace("\\\n", " ").splitlines():
        instruction, _, rest = line.strip().partition(" ")
        if instruction == "WORKDIR":
            workdir /= rest.strip()
        elif instruction == "COPY":
            *sources, target = shlex.split(rest)
            for source in sources:
                for path in ([root / source] if (root / source).is_file() else (root / source).rglob("*")):
                    if path.is_file():
                        inside = path.relative_to(root / source) if (root / source).is_dir() else path.name
                        copied[workdir / target / inside if target.endswith("/") else workdir / target] = path
        elif instruction == "RUN" and "pip install" in rest:
            for name in re.findall(r"(?:-r|-c|--requirement|--constraint)[ =]\s*(\S+)", rest):
                visit(workdir / name)
    return missing


class DockerfileRequirementTests(unittest.TestCase):
    def test_every_requirement_file_is_copied_before_the_install(self):
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("-r app/requirements.txt", dockerfile)
        self.assertEqual([], get_missing_requirement_files(dockerfile, ROOT))

    def test_a_late_or_missing_copy_is_reported(self):
        install = "RUN pip install -r app/requirements.txt\n"
        requirements = "WORKDIR /alexandria\nCOPY app/requirements.txt /alexandria/app/requirements.txt\n"
        constraints = "COPY app/constraints-fastapi.txt /alexandria/app/constraints-fastapi.txt\n"
        for text, expected in (
            (requirements + install, ["/alexandria/app/constraints-fastapi.txt"]),
            (requirements + install + constraints, ["/alexandria/app/constraints-fastapi.txt"]),
            ("WORKDIR /alexandria\n" + install, ["/alexandria/app/requirements.txt"]),
            (requirements + constraints + install, []),
            ("WORKDIR /alexandria\nCOPY app/ /alexandria/app/\n" + install, []),
        ):
            with self.subTest(text=text):
                self.assertEqual(expected, get_missing_requirement_files(text, ROOT))


if __name__ == "__main__":
    unittest.main()
