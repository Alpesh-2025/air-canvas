import pytest

import config


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    """Never read or write the real recordings/model during tests."""
    monkeypatch.setattr(config, "SAMPLES_PATH", tmp_path / "signs" / "samples.csv")
    monkeypatch.setattr(config, "SIGN_MODEL_PATH", tmp_path / "models" / "sign_model.joblib")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DRAWINGS_DIR", tmp_path / "drawings")
