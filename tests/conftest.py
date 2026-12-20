from pathlib import Path

import pytest
from sqlalchemy import create_engine

from parcel_agent import db
from parcel_agent.models import Settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def engine(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'shop.db'}", future=True)
    db.reset(eng)
    return eng


@pytest.fixture
def settings():
    return Settings.load(ROOT / "config" / "settings.yaml")


@pytest.fixture
def scenario_dir():
    return ROOT / "scenarios" / "shop"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Fail loudly if any test would reach a real model API or OpenRouter's lookup."""
    import urllib.request

    import anthropic.resources.messages
    import openai.resources.responses

    def boom(*a, **k):
        raise AssertionError("test tried to call a real API")

    monkeypatch.setattr(openai.resources.responses.Responses, "create", boom)
    monkeypatch.setattr(anthropic.resources.messages.Messages, "create", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)
