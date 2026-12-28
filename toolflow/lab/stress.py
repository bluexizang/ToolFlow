"""真实连接并发争抢同款库存和同一笔可退金额。"""

from __future__ import annotations

import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any

from ..engine import AfterSalesEngine
from ..models import DraftProposal, ProposalItem, WorkbenchError
from ..store import Database, utc_now


def _prepare(store: Database, concurrency: int, stock: int) -> None:
    """批量写入隔离的实验夹具。所有执行请求仍走正式提案路径。"""
    now = utc_now()
    with store.connect(write=True) as conn:
        for sku_id, variant, qty in [("OLD", "黑色", 0), ("HOT", "白色", stock)]:
            conn.execute(
                "INSERT INTO inventory_skus "
                "(sku_id, product_id, product_name, variant_label, unit_price_cents, available_qty, updated_at) "
                "VALUES (?, 'LAMP', '台灯', ?, 10000, ?, ?)",
                (sku_id, variant, qty, now),
            )
        for index in range(concurrency + 1):
            order_id = f"EX-{index}" if index < concurrency else "RF"
            conn.execute(
                "INSERT INTO orders VALUES (?, ?, '买家', 'delivered', 10000, ?, 1, ?, ?)",
                (order_id, f"customer-{index}", json.dumps({}), now, now),
            )
            conn.execute(
                "INSERT INTO order_items "
                "(order_id, sku_id, product_name, variant_label, qty, unit_price_cents) "
                "VALUES (?, 'OLD', '台灯', '黑色', 1, 10000)",
                (order_id,),
            )
        for index in range(concurrency):
            for prefix, oid in [("EX", f"EX-{index}"), ("RF", "RF")]:
                conn.execute(
                    "INSERT INTO after_sales_tickets "
                    "(ticket_id, order_id, customer_id, subject, status, created_at, updated_at) "
                    "SELECT ?, order_id, customer_id, '并发实验', 'open', ?, ? "
                    "FROM orders WHERE order_id = ?",
                    (f"{prefix}-{index}", now, now, oid),
                )


def _compete(
    engine: AfterSalesEngine,
    concurrency: int,
    prefix: str,
) -> Counter[str]:
    """第一批请求由屏障同步释放，后续请求由同一线程池调度。"""
    with engine.store.connect() as conn:
        items = {
            row["order_id"]: row["id"]
            for row in conn.execute("SELECT id, order_id FROM order_items")
        }
    proposals = []
    for index in range(concurrency):
        ticket_id = f"{prefix}-{index}"
        exchange = prefix == "EX"
        draft = DraftProposal(
            action="exchange_items" if exchange else "return_refund",
            items=[
                ProposalItem(
                    order_item_id=items[ticket_id if exchange else "RF"],
                    qty=1,
                    new_sku_id="HOT" if exchange else None,
                )
            ],
        )
        detail = engine.save_proposal(ticket_id, draft)
        proposals.append(detail["active_proposal"])
    workers = min(concurrency, 32)
    start = Barrier(workers, timeout=30)

    def execute(index: int) -> str:
        prop = proposals[index]
        try:
            if index < workers:
                start.wait()
            result = engine.execute_proposal(
                prop["ticket_id"],
                prop["proposal_id"],
                idempotency_key=f"stress:{prop['ticket_id']}",
                expected_params_hash=prop["params_hash"],
                supervisor_approved=True,
            )
        except WorkbenchError as error:
            return error.code
        except Exception as error:
            logging.exception("请求 %s 未能正常完成", prop["ticket_id"])
            return f"ERROR_{type(error).__name__}"
        return "verified" if result["readback_verified"] else "unverified"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return Counter(pool.map(execute, range(concurrency)))


def stress(store: Database, *, concurrency: int, stock: int) -> dict[str, Any]:
    r"""核对提交数、响应数与冲突类型，三者不能相互代替。

    Notes
    -----
    无补货场景的预期成交量为 $E=\min(N,Q_0)$。
    真实超卖量为 $\max(0,Q_{\mathrm{committed}}-Q_0)$。
    """
    if not 1 <= concurrency <= 500 or not 1 <= stock <= 1_000_000:
        raise ValueError("请求数应在 1 到 500 之间，库存应在 1 到 1000000 之间")
    _prepare(store, concurrency, stock)
    engine = AfterSalesEngine(store)
    exchange = _compete(engine, concurrency, "EX")
    refunds = _compete(engine, concurrency, "RF")
    with store.connect() as conn:
        final = conn.execute(
            "SELECT available_qty FROM inventory_skus WHERE sku_id = 'HOT'"
        ).fetchone()["available_qty"]
        committed = conn.execute(
            "SELECT COALESCE(SUM(-delta), 0) AS n FROM inventory_movements "
            "WHERE sku_id = 'HOT' AND reason = 'exchange'"
        ).fetchone()["n"]
        refund = conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(amount_cents), 0) AS total "
            "FROM refund_ledger WHERE order_id = 'RF' AND kind = 'refund' "
            "AND status = 'succeeded'"
        ).fetchone()
        sold = conn.execute(
            "SELECT COALESCE(SUM(returned_qty), 0) AS n FROM order_items WHERE order_id <> 'RF'"
        ).fetchone()["n"]
        returned = conn.execute(
            "SELECT SUM(returned_qty) AS n FROM order_items WHERE order_id = 'RF'"
        ).fetchone()["n"]
        checks = conn.execute(
            "SELECT (SELECT COUNT(*) FROM pending_readbacks) AS pending, "
            "(SELECT COUNT(*) FROM ticket_state WHERE status='needs_reconciliation') AS review, "
            "(SELECT COUNT(*) FROM idempotency_receipts) AS receipts"
        ).fetchone()
    expected = min(concurrency, stock)
    return {
        "concurrency": concurrency,
        "max_workers": min(concurrency, 32),
        "initial_stock": stock,
        "final_stock": final,
        "exchange_succeeded": exchange["verified"],
        "exchange_blocked": exchange["OUT_OF_STOCK"],
        "exchange_committed": committed,
        "exchange_returned_qty": sold,
        "refund_returned_qty": returned,
        "pending_checks": checks["pending"],
        "manual_reviews": checks["review"],
        "receipts": checks["receipts"],
        "exchange_results": dict(exchange),
        "oversell_count": max(0, committed - stock),
        "refund_succeeded": refunds["verified"],
        "refund_blocked": refunds["ORDER_VERSION_CONFLICT"],
        "refund_committed": refund["n"],
        "refund_results": dict(refunds),
        "total_refunded_cents": refund["total"],
        "over_refund": refund["total"] > 10_000,
        "passed": (
            expected == committed == sold == exchange["verified"]
            and final == stock - committed
            and exchange["OUT_OF_STOCK"] == concurrency - expected
            and refunds["verified"] == refund["n"] == 1
            and refunds["ORDER_VERSION_CONFLICT"] == concurrency - 1
            and refund["total"] == 10_000
            and returned == 1
            and checks["pending"] == checks["review"] == 0
            and checks["receipts"] == expected + 1
        ),
    }
