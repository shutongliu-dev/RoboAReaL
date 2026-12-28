"""Validate the Alpha wheel and source package without importing or extracting either."""

import argparse
from email.parser import BytesParser
import hashlib
from pathlib import Path, PurePosixPath
import tarfile
import tomllib
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def check_meta(raw, version):
    meta = BytesParser().parsebytes(raw)
    require(meta["Name"] == "roboareal" and meta["Version"] == version, "Unexpected package version")
    require(meta["License-Expression"] == "Apache-2.0", "Missing license expression")
    require(set(meta.get_all("License-File", [])) == {"LICENSE", "NOTICE"}, "Missing license documents")
    require(all("extra ==" in dep for dep in meta.get_all("Requires-Dist", [])), "Unexpected core dependency")


def check_dist(directory):
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = config["project"]["version"]
    base = "roboareal-" + version
    wheel = directory / (base + "-py3-none-any.whl")
    source = directory / (base + ".tar.gz")
    require(
        set(directory.glob("*.whl")) == {wheel} and set(directory.glob("*.tar.gz")) == {source},
        "Expected one matching wheel and sdist in a clean output directory",
    )
    core = {f.relative_to(ROOT).as_posix() for f in (ROOT / "roboareal").rglob("*.py")}
    core.add("roboareal/viewer.html")
    info = base + ".dist-info/"
    with ZipFile(wheel) as z:
        names = z.namelist()
        require(len(set(names)) == len(names), "Duplicate wheel entries")
        expected = core | {
            info + f
            for f in (
                "METADATA",
                "WHEEL",
                "entry_points.txt",
                "RECORD",
                "licenses/LICENSE",
                "licenses/NOTICE",
            )
        }
        require(set(names) == expected, f"Unexpected wheel contents {set(names) ^ expected}")
        check_meta(z.read(info + "METADATA"), version)
        require(b"roboareal = roboareal.cli:main" in z.read(info + "entry_points.txt"), "Missing CLI")
        for name in ("LICENSE", "NOTICE"):
            require(z.read(info + "licenses/" + name) == (ROOT / name).read_bytes(), name)
        for name in core:
            require(z.read(name) == (ROOT / name).read_bytes(), f"Stale module {name}")
    with tarfile.open(source, "r:gz") as tar:
        files = set()
        for member in tar:
            path = PurePosixPath(member.name)
            require(
                path.parts[0] == base and ".." not in path.parts and "\\" not in member.name,
                "Invalid sdist path",
            )
            if member.isdir():
                continue
            require(member.isfile(), "Unexpected sdist link or special file")
            name = path.relative_to(base).as_posix()
            require(name not in files, "Duplicate sdist entry")
            files.add(name)
        required = core | {
            "LICENSE",
            "NOTICE",
            "README.md",
            "requirements/alpha.txt",
            "PKG-INFO",
            "pyproject.toml",
        }
        require(files == required, f"Unexpected sdist contents {files ^ required}")
        check_meta(tar.extractfile(base + "/PKG-INFO").read(), version)
        # The backend reformats TOML arrays when building the source archive.
        require(
            tomllib.load(tar.extractfile(base + "/pyproject.toml")) == config, "Stale project configuration"
        )
        for name in required - {"PKG-INFO", "pyproject.toml"}:
            require(
                tar.extractfile(base + "/" + name).read() == (ROOT / name).read_bytes(),
                f"Stale source {name}",
            )
    for artifact in (wheel, source):
        print(hashlib.sha256(artifact.read_bytes()).hexdigest(), artifact.name, sep="  ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check_dist(parser.parse_args().directory)
