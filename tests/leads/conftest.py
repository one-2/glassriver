import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "leads"))


@pytest.fixture(autouse=True)
def no_price_list(monkeypatch):
    """openrouter.post prices each call from the public model list. Tests read no network."""
    import openrouter

    monkeypatch.setattr(openrouter, "rates_of", lambda model: (0.0, 0.0))
