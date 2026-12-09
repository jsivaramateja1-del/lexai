"""Static check: an undefined name must fail the build, not surface as a red box on camera.

A NameError inside a Streamlit `try/except Exception` block renders as an st.error, so it never
raises, never fails a test, and only shows up in front of an examiner. pyflakes catches it in a
second, which is why it is a test rather than a habit.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_pyflakes_reports_nothing():
    try:
        import pyflakes  # noqa: F401
    except ImportError:
        pytest.skip("pyflakes is not installed (pip install pyflakes)")

    result = subprocess.run(
        [sys.executable, "-m", "pyflakes", "app.py", "src", "scripts"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, f"pyflakes found problems:\n{result.stdout}{result.stderr}"
    assert result.stdout.strip() == "", f"pyflakes reported:\n{result.stdout}"
