"""Verify that the DEQ source notice survives source and wheel distribution."""

from email.parser import BytesParser
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from zipfile import ZipFile

import pytest


def _can_build_wheels() -> bool:
    """Whether setuptools here builds wheels without an isolated build environment."""
    return (
        importlib.util.find_spec("setuptools.command.bdist_wheel") is not None
        or importlib.util.find_spec("wheel") is not None
    )


def test_source_notice_is_discoverable_in_sdist_and_wheel(tmp_path):
    source = Path(__file__).parents[1]
    staging = tmp_path / "source"
    staging.mkdir()
    for name in (
        "pyproject.toml",
        "setup.py",
        "MANIFEST.in",
        "README.md",
        "ThirdPartyNotices.txt",
    ):
        shutil.copy2(source / name, staging / name)
    shutil.copytree(
        source / "deq",
        staging / "deq",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(source / "proto", staging / "proto")
    distribution = tmp_path / "dist"
    distribution.mkdir()
    built = subprocess.run(
        [
            sys.executable,
            "-c",
            "from setuptools.build_meta import build_sdist; "
            f"build_sdist({str(distribution)!r})",
        ],
        cwd=staging,
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stdout + built.stderr

    expected = (source / "ThirdPartyNotices.txt").read_bytes()
    (sdist,) = distribution.glob("*.tar.gz")
    extracted = tmp_path / "extracted"
    with tarfile.open(sdist) as archive:
        root = archive.getnames()[0].split("/")[0]
        notice = archive.extractfile(f"{root}/ThirdPartyNotices.txt")
        assert notice is not None
        assert notice.read() == expected
        for member in archive.getmembers():
            path = extracted / member.name
            assert path.resolve().is_relative_to(extracted.resolve())
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                assert member.isfile(), f"unexpected archive entry: {member.name}"
                content = archive.extractfile(member)
                assert content is not None
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content.read())

    if not _can_build_wheels():
        pytest.skip("setuptools without bdist_wheel needs the wheel package, which build isolation supplies")
    built = subprocess.run(
        [
            sys.executable,
            "-c",
            "from setuptools.build_meta import build_wheel; "
            f"build_wheel({str(distribution)!r})",
        ],
        cwd=extracted / root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    (wheel,) = distribution.glob("*.whl")
    with ZipFile(wheel) as archive:
        metadata_path = next(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = BytesParser().parsebytes(archive.read(metadata_path))
        assert "ThirdPartyNotices.txt" in metadata.get_all("License-File", [])
        license_paths = [
            name
            for name in archive.namelist()
            if name.startswith(metadata_path.rsplit("/", 1)[0] + "/")
            and name.endswith("/ThirdPartyNotices.txt")
        ]
        assert len(license_paths) == 1
        assert archive.read(license_paths[0]) == expected
