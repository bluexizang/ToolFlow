"""模拟商城的订单变更链、库存流水和提交后核对。"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .models import DraftProposal, WorkbenchError
from .policy import canonical_hash
from .store import Transaction, utc_now

Record = dict[str, Any]


def stock_demand(draft: DraftProposal) -> dict[str, int]:
    """汇总重复目标规格，按固定顺序获取库存锁。"""
    demand: Counter[str] = Counter()
    if draft.action == "exchange_items":
        for item in draft.items:
            if item.new_sku_id:
                demand[item.new_sku_id] += item.qty
    return dict(sorted(demand.items()))


def load_targets(
    conn: Transaction, draft: DraftProposal, *, lock: bool = False
) -> dict[str, Record]:
    """仅加载本次换货涉及的 SKU。"""
    targets = stock_demand(draft)
    if not targets:
        return {}
    if lock:
        for sku_id in targets:
            conn.lock("sku", sku_id)
    marks = ",".join("?" for _ in targets)
    rows = conn.execute(
        f"SELECT * FROM inventory_skus WHERE sku_id IN ({marks})", tuple(targets)
    )
    return {row["sku_id"]: dict(row) for row in rows}


def move_stock(
    conn: Transaction, sku_id: str, delta: int, operation: str, reason: str
) -> Record:
    r"""原子修改余额并写入同事务流水。

    Notes
    -----
    库存守恒条件为 $Q_n=Q_{n-1}+\Delta_n\geq0$，序号按规格严格递增。
    """
    if not delta:
        raise ValueError("库存流水必须有实际数量变化")
    now = utc_now()
    row = conn.execute(
        "UPDATE inventory_skus SET available_qty = available_qty + ?, "
        "version = version + 1, movement_no = movement_no + 1, updated_at = ? "
        "WHERE sku_id = ? AND available_qty + ? >= 0 "
        "RETURNING movement_no, available_qty",
        (delta, now, sku_id, delta),
    ).fetchone()
    if row is None:
        raise WorkbenchError("OUT_OF_STOCK", "可用库存不足，未修改库存", 409)
    no, balance = row["movement_no"], row["available_qty"]
    conn.execute(
        "INSERT INTO inventory_movements "
        "(sku_id, movement_no, operation_id, delta, balance, reason, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (sku_id, no, operation, delta, balance, reason, now),
    )
    return {"movement_no": no, "delta": delta, "balance": balance}


def order_digest(conn: Transaction, order_id: str) -> str:
    """只核对订单自有数据，排除其他买家共享的实时商品库存。"""
    order = conn.execute(
        "SELECT * FROM orders WHERE order_id = ?", (order_id,)
    ).fetchone()
    items = conn.execute(
        "SELECT * FROM order_items WHERE order_id = ? ORDER BY id", (order_id,)
    )
    ledger = conn.execute(
        "SELECT * FROM refund_ledger WHERE order_id = ? ORDER BY ledger_id",
        (order_id,),
    )
    holds = conn.execute(
        "SELECT h.proposal_id, h.ticket_id, h.state, h.expires_at "
        "FROM exchange_holds h JOIN proposals p ON p.proposal_id = h.proposal_id "
        "WHERE p.order_id = ? ORDER BY h.proposal_id",
        (order_id,),
    )
    return canonical_hash(
        {
            "holds": [dict(row) for row in holds],
            "order": dict(order) if order else None,
            "items": [dict(row) for row in items],
            "ledger": [dict(row) for row in ledger],
        }
    )


def record_change(
    conn: Transaction,
    order_id: str,
    version: int,
    operation: str,
    before: str,
    movements: dict[str, Record] | None = None,
) -> Record:
    """记录操作前后摘要和本次提交的库存检查点，供进程重启后核对。"""
    after = order_digest(conn, order_id)
    conn.execute(
        "INSERT INTO order_changes "
        "(order_id, version, operation_id, before_hash, after_hash, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (order_id, version, operation, before, after, utc_now()),
    )
    return {
        "order_id": order_id,
        "version": version,
        "operation_id": operation,
        "before_hash": before,
        "after_hash": after,
        "movements": movements or {},
    }


def _stock_consistent(
    conn: Transaction, sku_id: str, operation: str, expected: Record
) -> bool:
    """以本次真实扣减为起点，逐项验证其后的补货、预留或销售。"""
    sku = conn.execute(
        "SELECT movement_no, available_qty FROM inventory_skus WHERE sku_id = ?",
        (sku_id,),
    ).fetchone()
    no = expected["movement_no"]
    balance = expected["balance"] - expected["delta"]
    rows = conn.execute(
        "SELECT * FROM inventory_movements WHERE sku_id = ? AND movement_no >= ? "
        "ORDER BY movement_no",
        (sku_id, no),
    )
    for row in rows:
        if no == expected["movement_no"] and (
            row["operation_id"] != operation or row["delta"] != expected["delta"]
        ):
            return False
        balance += row["delta"]
        if row["movement_no"] != no or row["balance"] != balance:
            return False
        no += 1
    return (
        sku is not None
        and no > expected["movement_no"]
        and no - 1 == sku["movement_no"]
        and balance == sku["available_qty"]
    )


def verify_effect(conn: Transaction, expected: Record) -> list[str]:
    """允许后继合法提交。版本跳跃、流水断裂和无记录的写入均需核对。"""
    order_id = expected["order_id"]
    version = expected["version"]
    operation = expected["operation_id"]
    digest = expected["before_hash"]
    errors: list[str] = []
    rows = conn.execute(
        "SELECT * FROM order_changes WHERE order_id = ? AND version >= ? "
        "ORDER BY version",
        (order_id, version),
    )
    for row in rows:
        if version == expected["version"] and (
            row["operation_id"] != operation
            or row["after_hash"] != expected["after_hash"]
        ):
            errors.append("operation")
        if row["version"] != version or row["before_hash"] != digest:
            errors.append("order_chain")
            break
        digest = row["after_hash"]
        version += 1
    if version == expected["version"] or order_digest(conn, order_id) != digest:
        errors.append("order")
    for sku_id, checkpoint in expected["movements"].items():
        if not _stock_consistent(conn, sku_id, operation, checkpoint):
            errors.append(f"sku:{sku_id}")
    return errors
