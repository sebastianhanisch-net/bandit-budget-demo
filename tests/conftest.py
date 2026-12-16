"""Gemeinsame Fixtures und Pfad."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bbu_tables as T  # noqa: E402


@pytest.fixture(scope="session")
def table():
    return T.load()
