"""Guards for version limits in requirements.txt that keep the GPU and Whisper working."""

from pathlib import Path

import pytest
from packaging.requirements import Requirement

REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"


def _limits(package):
    """The version limits requirements.txt puts on ``package``."""
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("-") and Requirement(line).name == package:
            return Requirement(line).specifier
    pytest.fail(f"{package} is not in requirements.txt")


def test_torch_stays_on_versions_with_cuda_12_builds():
    # 2.11 is the last torch on the cu128 index. Anything newer comes from PyPI:
    # CPU-only on Windows, CUDA 13 on Linux (faster-whisper needs CUDA 12).
    assert "whl/cu128" in REQUIREMENTS.read_text(encoding="utf-8")
    assert _limits("torch").contains("2.11.0+cu128")
    assert not _limits("torch").contains("2.12.0")


def test_av_stays_below_the_version_that_breaks_faster_whisper():
    assert _limits("av").contains("18.1.1")
    assert not _limits("av").contains("19.0.0")
