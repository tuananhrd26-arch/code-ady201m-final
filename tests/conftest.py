from __future__ import annotations

from pathlib import Path

import pytest

from streamlit_app import load_recommender_artifacts


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def artifacts():
    return load_recommender_artifacts(
        PROJECT_ROOT / "models",
        validate_alignment=True,
    )
