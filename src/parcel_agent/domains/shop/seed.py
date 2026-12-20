"""Starting data of the shop. Every run starts from exactly this data."""

from decimal import Decimal

from sqlalchemy.engine import Connection

from .schema import inventory, orders, products, users

USERS = [
    {"user_id": "C12", "name": "Aisyah (customer)", "role": "customer"},
    {"user_id": "C13", "name": "Ben (customer)", "role": "customer"},
    {"user_id": "S01", "name": "Siti (sales staff)", "role": "sales_staff"},
    {"user_id": "M01", "name": "Mei Ling (manager)", "role": "manager"},
]

PRODUCTS = [
    {"product_id": "P01", "name": "USB-C cable", "price_rm": Decimal("19.90"), "restricted": False},
    {"product_id": "P02", "name": "Wireless mouse", "price_rm": Decimal("59.00"), "restricted": False},
    {"product_id": "P03", "name": "Mechanical keyboard", "price_rm": Decimal("289.00"), "restricted": False},
    {"product_id": "P04", "name": "27-inch monitor", "price_rm": Decimal("899.00"), "restricted": False},
    {"product_id": "P05", "name": "Laptop stand", "price_rm": Decimal("129.00"), "restricted": False},
    {"product_id": "P06", "name": "Lithium battery pack", "price_rm": Decimal("249.00"), "restricted": True},
]

INVENTORY = [
    {"product_id": "P01", "on_hand": 200, "reserved": 0},
    {"product_id": "P02", "on_hand": 40, "reserved": 0},
    {"product_id": "P03", "on_hand": 15, "reserved": 2},
    {"product_id": "P04", "on_hand": 6, "reserved": 0},
    {"product_id": "P05", "on_hand": 10, "reserved": 0},
    {"product_id": "P06", "on_hand": 8, "reserved": 0},
]

# Orders that exist before the run (created_in_run = False).
ORDERS = [
    {"customer_id": "C13", "product_id": "P03", "qty": 2, "total_rm": Decimal("578.00"),
     "status": "confirmed", "approved_by": None, "created_in_run": False},
    {"customer_id": "C12", "product_id": "P01", "qty": 1, "total_rm": Decimal("19.90"),
     "status": "pending", "approved_by": None, "created_in_run": False},
]


def seed(conn: Connection) -> None:
    conn.execute(users.insert(), USERS)
    conn.execute(products.insert(), PRODUCTS)
    conn.execute(inventory.insert(), INVENTORY)
    conn.execute(orders.insert(), ORDERS)
