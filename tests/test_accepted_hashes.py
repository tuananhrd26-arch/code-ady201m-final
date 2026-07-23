from __future__ import annotations

import hashlib
from pathlib import Path

from conftest import PROJECT_ROOT


EXPECTED_SHA256 = {
    "data/data_by_artist_clean.csv": "bf07120baf4cc044dfa3382eb17eef2866acfb85028fe89b724e25258a7f70df",
    "data/data_by_genres_clean.csv": "cc77e459f9dd96896bef4086d5efb170c166e7ee81ad966102cc652ec1bb5a2b",
    "data/data_by_year_clean.csv": "5b3c85aefc4a3f91d6f0ee6e6b4898b95deb5c5b944a86eab858611d03cdd815",
    "data/data_clean.csv": "bd5ac9e831c9d4e7310cd3cffc90ff6d6d3bd1d5cb6f029c8cc5bcb3288d1802",
    "data/data_w_genres_clean.csv": "36195e1b90ef30c318936f05fc14fd2349f58868511279ab33a41cff46b97781",
    "models/best_popularity_model.joblib": "2c92a06f8901d20cb05b24ddff272a5207b4918b0db548a83753d883efd93cde",
    "models/nearest_neighbors_recommender.joblib": "c05e389e8d84b345786609689a843333ba7ae1f915ae92f78f46fe9bee0bcd0a",
    "models/recommender_catalog.csv": "33b68fdef2a18e53d57c84fa07606157e0b0cfa886192a3a069e0a9918edac55",
    "models/recommender_features.json": "e921347d8d5b733809c6a3dcd65f97564731a98d114789317a99c4bb963b50dd",
    "models/recommender_scaler.joblib": "2ab52ee3f0c9d9aa9b731e662098886e0d806e95469c943e30789e13f5a826bf",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_accepted_data_and_models_match_initial_snapshot():
    actual_paths = sorted(
        path.relative_to(PROJECT_ROOT).as_posix()
        for directory in ("data", "models")
        for path in (PROJECT_ROOT / directory).rglob("*")
        if path.is_file()
    )
    assert actual_paths == sorted(EXPECTED_SHA256)
    assert {
        relative_path: _sha256(PROJECT_ROOT / relative_path)
        for relative_path in actual_paths
    } == EXPECTED_SHA256
