"""规范化 SQLite 存储层：WAL、外键、CHECK 约束、BEGIN IMMEDIATE 与幂等回执。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS inventory_skus (
    sku_id TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    variant_label TEXT NOT NULL,
    unit_price_cents INTEGER NOT NULL CHECK (unit_price_cents >= 0),
    available_qty INTEGER NOT NULL CHECK (available_qty >= 0),
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    customer_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN (
        'pending_shipment', 'shipped', 'delivered',
        'cancelled', 'return_requested', 'exchanged'
    )),
    paid_amount_cents INTEGER NOT NULL CHECK (paid_amount_cents >= 0),
    shipping_address_json TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS order_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    sku_id TEXT NOT NULL REFERENCES inventory_skus(sku_id),
    product_name TEXT NOT NULL,
    variant_label TEXT NOT NULL,
    qty INTEGER NOT NULL CHECK (qty > 0),
    returned_qty INTEGER NOT NULL DEFAULT 0 CHECK (returned_qty >= 0 AND returned_qty <= qty),
    unit_price_cents INTEGER NOT NULL CHECK (unit_price_cents >= 0)
);

CREATE TABLE IF NOT EXISTS after_sales_tickets (
    ticket_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    customer_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN (
        'open', 'proposed', 'resolved', 'rejected', 'needs_reconciliation'
    )),
    risk_level TEXT CHECK (risk_level IN ('L0', 'L1', 'L2') OR risk_level IS NULL),
    active_proposal_id TEXT,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ticket_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL REFERENCES after_sales_tickets(ticket_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('customer', 'agent', 'system')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS proposals (
    proposal_id TEXT PRIMARY KEY,
    ticket_id TEXT NOT NULL REFERENCES after_sales_tickets(ticket_id) ON DELETE CASCADE,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    action TEXT NOT NULL CHECK (action IN (
        'cancel_order', 'modify_address', 'return_refund', 'exchange_items'
    )),
    status TEXT NOT NULL CHECK (status IN (
        'pending', 'approved', 'rejected', 'superseded', 'executed', 'failed'
    )),
    risk_level TEXT NOT NULL CHECK (risk_level IN ('L0', 'L1', 'L2')),
    params_json TEXT NOT NULL,
    params_hash TEXT NOT NULL,
    expected_order_version INTEGER NOT NULL CHECK (expected_order_version >= 1),
    computed_refund_cents INTEGER NOT NULL CHECK (computed_refund_cents >= 0),
    computed_charge_cents INTEGER NOT NULL CHECK (computed_charge_cents >= 0),
    reasons_json TEXT NOT NULL,
    source TEXT NOT NULL,
    evidence_quote TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS refund_ledger (
    ledger_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    ticket_id TEXT NOT NULL REFERENCES after_sales_tickets(ticket_id),
    proposal_id TEXT NOT NULL REFERENCES proposals(proposal_id),
    kind TEXT NOT NULL CHECK (kind IN ('refund', 'charge_diff')),
    amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
    status TEXT NOT NULL CHECK (status IN ('pending', 'succeeded', 'failed', 'reversed')),
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS idempotency_receipts (
    idempotency_key TEXT PRIMARY KEY,
    request_hash TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT,
    order_id TEXT,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_order_items_order ON order_items(order_id);
CREATE INDEX IF NOT EXISTS idx_tickets_status_risk ON after_sales_tickets(status, risk_level);
CREATE INDEX IF NOT EXISTS idx_tickets_customer_created ON after_sales_tickets(customer_id, created_at);
CREATE INDEX IF NOT EXISTS idx_messages_ticket ON ticket_messages(ticket_id, id);
CREATE INDEX IF NOT EXISTS idx_proposals_ticket ON proposals(ticket_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ledger_order ON refund_ledger(order_id, kind, status);
CREATE INDEX IF NOT EXISTS idx_audit_ticket ON audit_events(ticket_id, id DESC);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def row_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


class Store:
    """线程与多进程安全的 SQLite 关系存储。"""

    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=15.0, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=10000")
            conn.executescript(SCHEMA_SQL)
        finally:
            conn.close()

    @contextmanager
    def connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """打开短生命周期连接并启用 WAL、外键和有限忙等待。

        Parameters
        ----------
        write : bool
            为 True 时立即使用 ``BEGIN IMMEDIATE`` 串行化写事务，避免升级死锁。
        """
        conn = sqlite3.connect(
            self.path,
            timeout=15.0,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=10000")
        try:
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
