"""规范化 SQLite 存储层：WAL、外键、CHECK 约束、BEGIN IMMEDIATE 与幂等回执。"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS inventory_skus (
    sku_id TEXT PRIMARY KEY,
    product_id TEXT NOT NULL CHECK (length(product_id) > 0),
    product_name TEXT NOT NULL,
    variant_label TEXT NOT NULL,
    unit_price_cents INTEGER NOT NULL CHECK (unit_price_cents >= 0),
    available_qty INTEGER NOT NULL CHECK (available_qty >= 0),
    updated_at TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1 CHECK (version > 0),
    listed INTEGER NOT NULL DEFAULT 1 CHECK (listed IN (0, 1)),
    movement_no INTEGER NOT NULL DEFAULT 0 CHECK (movement_no >= 0)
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
    held_qty INTEGER NOT NULL DEFAULT 0 CHECK (held_qty >= 0 AND held_qty + returned_qty <= qty),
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
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision > 0),
    owner TEXT NOT NULL DEFAULT 'agent' CHECK (owner IN ('agent', 'human')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ticket_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL REFERENCES after_sales_tickets(ticket_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('customer', 'agent', 'system')),
    content TEXT NOT NULL,
    customer_visible INTEGER NOT NULL DEFAULT 0 CHECK (customer_visible IN (0, 1)),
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
    customer_summary TEXT,
    customer_notified INTEGER NOT NULL DEFAULT 0 CHECK (customer_notified IN (0, 1)),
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
    verification_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pending_readbacks (
    idempotency_key TEXT PRIMARY KEY REFERENCES idempotency_receipts(idempotency_key),
    ticket_id TEXT NOT NULL REFERENCES after_sales_tickets(ticket_id),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pending_ticket ON pending_readbacks(ticket_id);
CREATE INDEX IF NOT EXISTS idx_pending_time ON pending_readbacks(created_at);

CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT,
    order_id TEXT,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS inventory_movements (
    sku_id TEXT NOT NULL REFERENCES inventory_skus(sku_id),
    movement_no INTEGER NOT NULL CHECK (movement_no > 0),
    operation_id TEXT NOT NULL,
    delta INTEGER NOT NULL CHECK (delta <> 0),
    balance INTEGER NOT NULL CHECK (balance >= 0),
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (sku_id, movement_no),
    UNIQUE (operation_id, sku_id)
);

CREATE TABLE IF NOT EXISTS order_changes (
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    version INTEGER NOT NULL CHECK (version > 1),
    operation_id TEXT NOT NULL UNIQUE,
    before_hash TEXT NOT NULL,
    after_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (order_id, version)
);

CREATE TABLE IF NOT EXISTS exchange_holds (
    proposal_id TEXT PRIMARY KEY REFERENCES proposals(proposal_id),
    ticket_id TEXT NOT NULL REFERENCES after_sales_tickets(ticket_id),
    state TEXT NOT NULL CHECK (state IN ('reserved', 'paid', 'expired', 'late_payment', 'payment_review')),
    interrupted INTEGER NOT NULL DEFAULT 0 CHECK (interrupted IN (0, 1)),
    expires_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_holds_expiration ON exchange_holds(state, expires_at);

CREATE TABLE IF NOT EXISTS payment_events (
    event_id TEXT PRIMARY KEY,
    proposal_id TEXT NOT NULL REFERENCES exchange_holds(proposal_id),
    kind TEXT NOT NULL CHECK (kind IN ('paid', 'expired')),
    amount_cents INTEGER NOT NULL CHECK (amount_cents >= 0),
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS catalog_events (
    event_id TEXT PRIMARY KEY,
    sku_id TEXT NOT NULL REFERENCES inventory_skus(sku_id),
    request_hash TEXT NOT NULL,
    result_json TEXT NOT NULL,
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


TICKETS_VIEW = """
CREATE VIEW IF NOT EXISTS ticket_state AS
SELECT t.ticket_id, t.order_id, t.customer_id, t.subject, t.risk_level,
       t.active_proposal_id, t.last_error, t.revision, t.owner,
       t.created_at, t.updated_at,
       CASE WHEN t.status = 'resolved' AND EXISTS (
                SELECT 1 FROM pending_readbacks r WHERE r.ticket_id = t.ticket_id
            ) THEN 'verifying'
            WHEN t.status = 'open' AND h.state = 'reserved'
            THEN 'awaiting_payment' ELSE t.status END AS status
FROM after_sales_tickets t
LEFT JOIN exchange_holds h ON h.proposal_id = t.active_proposal_id
"""


def _upgrade_schema(conn: sqlite3.Connection) -> None:
    """为 v2 演示库增量加列，保留原订单和不可变回执。"""
    additions = {
        "ticket_messages": {
            "customer_visible": "INTEGER NOT NULL DEFAULT 0 CHECK (customer_visible IN (0, 1))"
        },
        "proposals": {
            "customer_summary": "TEXT",
            "customer_notified": "INTEGER NOT NULL DEFAULT 0 CHECK (customer_notified IN (0, 1))",
        },
        "inventory_skus": {
            "product_id": "TEXT",
            "version": "INTEGER NOT NULL DEFAULT 1 CHECK (version > 0)",
            "listed": "INTEGER NOT NULL DEFAULT 1 CHECK (listed IN (0, 1))",
            "movement_no": "INTEGER NOT NULL DEFAULT 0 CHECK (movement_no >= 0)",
        },
        "order_items": {
            "held_qty": "INTEGER NOT NULL DEFAULT 0 CHECK "
            "(held_qty >= 0 AND held_qty + returned_qty <= qty)",
        },
        "after_sales_tickets": {
            "revision": "INTEGER NOT NULL DEFAULT 1 CHECK (revision > 0)",
            "owner": "TEXT NOT NULL DEFAULT 'agent' CHECK (owner IN ('agent', 'human'))",
        },
        "idempotency_receipts": {"verification_json": "TEXT"},
    }
    conn.execute("BEGIN IMMEDIATE")
    try:
        for table, columns in additions.items():
            existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            for name, definition in columns.items():
                if name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
        # v2 仅有商品名；旧数据按原同款关系补上稳定标识。新规格须显式归属。
        conn.execute(
            "UPDATE inventory_skus SET product_id = ("
            "SELECT MIN(s.sku_id) FROM inventory_skus s "
            "WHERE s.product_name = inventory_skus.product_name) WHERE product_id IS NULL"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_inventory_product "
            "ON inventory_skus(product_id, listed)"
        )
        view = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'view' AND name = 'ticket_state'"
        ).fetchone()
        if view and "pending_readbacks" not in view[0]:
            conn.execute("DROP VIEW ticket_state")
        conn.execute(TICKETS_VIEW)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def row_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


class Transaction(Protocol):
    """两种实验数据库共用的参数化 SQL 子集。"""

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> Any: ...

    def lock(self, resource: str, key: str) -> None: ...


class Database(Protocol):
    """事务由调用方划定，读取使用一致快照。"""

    def connect(
        self, *, write: bool = False
    ) -> AbstractContextManager[Transaction]: ...


class LocalTransaction(sqlite3.Connection):
    """SQLite 写事务在进入时已通过 BEGIN IMMEDIATE 取得写锁。"""

    def lock(self, resource: str, key: str) -> None:
        return None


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
            _upgrade_schema(conn)
        finally:
            conn.close()

    @contextmanager
    def connect(self, *, write: bool = False) -> Iterator[LocalTransaction]:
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
            factory=LocalTransaction,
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
