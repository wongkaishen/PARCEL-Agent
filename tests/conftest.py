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
