from sqlalchemy import func, select

from parcel_agent import db
from parcel_agent.domains.shop.schema import inventory, ledger, orders
from parcel_agent.domains.shop.tools import TOOLS, openai_tool_schemas


def test_seed_data_loaded(engine):
    with engine.connect() as c:
        assert c.execute(select(func.count()).select_from(inventory)).scalar() == 6
        assert c.execute(select(func.count()).select_from(orders)).scalar() == 2


def test_reset_restores_starting_data(engine):
    with engine.begin() as c:
        c.execute(orders.delete())
    db.reset(engine)
    with engine.connect() as c:
        assert c.execute(select(func.count()).select_from(orders)).scalar() == 2
        assert c.execute(select(func.count()).select_from(ledger)).scalar() == 0


def test_seven_tools_with_schemas():
    assert len(TOOLS) == 7
    schemas = openai_tool_schemas()
    assert {s["name"] for s in schemas} == set(TOOLS)
    assert all(s["parameters"]["type"] == "object" for s in schemas)
