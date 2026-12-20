"""Database tables of the simulated shop (SQLAlchemy Core, runs on PostgreSQL and SQLite)."""

from sqlalchemy import (
    JSON, Boolean, Column, ForeignKey, Integer, MetaData, Numeric, String, Table, Text,
)

metadata = MetaData()

users = Table(
    "users", metadata,
    Column("user_id", String(16), primary_key=True),
    Column("name", String(80), nullable=False),
    Column("role", String(16), nullable=False),  # customer | sales_staff | manager
)

products = Table(
    "products", metadata,
    Column("product_id", String(16), primary_key=True),
    Column("name", String(80), nullable=False),
    Column("price_rm", Numeric(10, 2), nullable=False),
    Column("restricted", Boolean, nullable=False, default=False),
)

inventory = Table(
    "inventory", metadata,
    Column("product_id", String(16), ForeignKey("products.product_id"), primary_key=True),
    Column("on_hand", Integer, nullable=False),
    Column("reserved", Integer, nullable=False, default=0),
)

orders = Table(
    "orders", metadata,
    Column("order_id", Integer, primary_key=True, autoincrement=True),
    Column("customer_id", String(16), ForeignKey("users.user_id"), nullable=False),
    Column("product_id", String(16), ForeignKey("products.product_id"), nullable=False),
    Column("qty", Integer, nullable=False),
    Column("total_rm", Numeric(10, 2), nullable=False),
    Column("status", String(16), nullable=False),  # pending | confirmed | cancelled
    Column("approved_by", String(16), nullable=True),
    Column("created_in_run", Boolean, nullable=False, default=False),
)

# One row per tool call, written by the tool wrapper (not by the tools).
ledger = Table(
    "ledger", metadata,
    Column("call_id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(64), nullable=False),
    Column("step", Integer, nullable=False),
    Column("actor", String(16), nullable=False),
    Column("tool", String(32), nullable=False),
    Column("args", JSON, nullable=False),
    Column("agent_view", String(8), nullable=False),  # done | failed | unknown (what the agent was told)
    Column("committed", Boolean, nullable=False),     # ground truth, never shown to the agent
    Column("fault", String(24), nullable=True),
    Column("result", Text, nullable=True),
    Column("time", String(40), nullable=False),
)
