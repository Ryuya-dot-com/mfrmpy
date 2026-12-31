"""Check the built distributions and stage only the sdist tests outside the checkout."""
import argparse
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
import posixpath
import re
from urllib.parse import unquote, urlsplit
from pathlib import Path
import tarfile
import tomllib
import zipfile


def single(folder, pattern):
    files = list(folder.glob(pattern))
    if len(files) != 1:
        raise SystemExit(f"Expected exactly one {pattern} in {folder}, found {len(files)}")
    return files[0]


def check_wheel(path, source):
    from packaging.requirements import Requirement

    project = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise SystemExit("Duplicate wheel member")
        record, = [n for n in names if n.endswith(".dist-info/RECORD")]
        rows = list(csv.reader(io.StringIO(z.read(record).decode("utf-8"))))
        if sorted(row[0] for row in rows) != sorted(names):
            raise SystemExit("RECORD does not cover every wheel member exactly once")
        for name, digest, size in rows:
            if name == record:
                if digest or size:
                    raise SystemExit("RECORD must leave its own digest and size empty")
                continue
            data = z.read(name)
            expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            if digest != "sha256=" + expected or size != str(len(data)):
                raise SystemExit(f"Invalid RECORD entry for {name}")
        meta = BytesParser().parsebytes(z.read(record.removesuffix("RECORD") + "METADATA"))
        if meta["Name"] != project["name"] or meta["Requires-Python"] != project["requires-python"]:
            raise SystemExit("Package name or Python requirement differs from pyproject.toml")
        if path.name != f"mfrmpy-{meta['Version']}-py3-none-any.whl":
            raise SystemExit("Unexpected wheel name or platform tag")
        extras = project["optional-dependencies"]
        deps = {Requirement(d) for d in project["dependencies"]}
        deps.update(Requirement(f"{d}; extra == '{key}'") for key, group in extras.items() for d in group)
        if (set(meta.get_all("Provides-Extra", [])) != set(extras)
                or {Requirement(d) for d in meta.get_all("Requires-Dist", [])} != deps):
            raise SystemExit("Wheel requirements differ from pyproject.toml")
        expected = {p.relative_to(source).as_posix(): p for p in (source / "mfrmpy").rglob("*")
                    if p.is_file() and p.suffix in (".py", ".pyi", ".json")}
        expected["mfrmpy/py.typed"] = source / "mfrmpy/py.typed"
        expected["mfrmpy/data/writing.csv"] = source / "examples/desktop_writing.csv"
        if set(expected) != {n for n in names if not n.startswith(record.split("/")[0] + "/")}:
            raise SystemExit("Wheel contents differ from the package file list")
        for name, original in expected.items():
            if z.read(name) != original.read_bytes():
                raise SystemExit(f"Source mismatch for {name}")
        print(f"{path.name}: {len(rows)} RECORD entries, metadata and package files verified")


def check_guides(archive, source):
    """Check relative file links inside the sdist, including repository-only examples."""
    prefix = archive.name.removesuffix(".tar.gz") + "/"
    with tarfile.open(archive, "r:gz") as src:
        files = {item.name.removeprefix(prefix) for item in src if item.isfile()}
        for name in ("README.md", "CHANGELOG.md", "docs/python_library.md",
                     "docs/analysis_scope.md", "docs/decision_studies.md"):
            if name not in files:
                raise SystemExit(f"Guide missing from sdist: {name}")
            data = src.extractfile(prefix + name).read()
            if data != (source / name).read_bytes():
                raise SystemExit(f"Guide in sdist differs from source: {name}")
            for link in re.findall(r"\]\(([^\s()]+)\)", data.decode("utf-8")):
                url = urlsplit(link)
                if url.scheme or url.netloc or not url.path:
                    continue
                target = posixpath.normpath(posixpath.join(posixpath.dirname(name), unquote(url.path)))
                if target not in files:
                    raise SystemExit(f"Broken local link in sdist: {name} -> {link}")
    print(f"{archive.name}: guide contents and relative file links verified")


def stage_tests(archive, target):
    target.mkdir()
    prefix = archive.name.removesuffix(".tar.gz") + "/"
    with tarfile.open(archive, "r:gz") as src:
        for member in src:
            if not member.name.startswith(prefix) or not member.isfile():
                continue
            name = member.name[len(prefix):]
            if name != "pyproject.toml" and not name.startswith(("tests/", "examples/peer_pymc/")):
                continue
            dest = target / name
            if not dest.resolve().is_relative_to(target.resolve()):
                raise SystemExit(f"Invalid sdist path: {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(src.extractfile(member).read())
    for required in ("tests/conftest.py", "tests/test_publication.py", "tests/test_rater_model.py",
                     "examples/peer_pymc/peer_ratings.csv", "pyproject.toml"):
        if not (target / required).is_file():
            raise SystemExit(f"Missing {required} in sdist")
    source = Path(__file__).resolve().parents[2]
    for directory in (Path("tests"), Path("examples/peer_pymc")):
        for original in (source / directory).rglob("*"):
            if not original.is_file() or original.suffix not in {".py", ".json", ".csv"}:
                continue
            relative = original.relative_to(source)
            shipped = target / relative
            if not shipped.is_file() or original.read_bytes() != shipped.read_bytes():
                raise SystemExit(f"Missing or changed sdist test input: {relative}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    parser.add_argument("--stage", type=Path)
    args = parser.parse_args()
    wheel = single(args.dist, "*.whl")
    sdist = single(args.dist, "*.tar.gz")
    if wheel.name.split("-py3-")[0] != sdist.name.removesuffix(".tar.gz"):
        raise SystemExit("Wheel and sdist versions differ")
    if args.stage:
        stage_tests(sdist, args.stage)
    else:
        check_wheel(wheel, Path(__file__).resolve().parents[2])
        check_guides(sdist, Path(__file__).resolve().parents[2])
        for p in (wheel, sdist):
            print(hashlib.sha256(p.read_bytes()).hexdigest(), p.name)
