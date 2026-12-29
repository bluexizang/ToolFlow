"""模拟商城操作入口。客服 Agent 无权调用商品管理、发货或支付通知。"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from .conversation import publish
from .effects import move_stock, order_digest, record_change, stock_demand
from .engine import AfterSalesEngine
from .models import (
    CatalogChange,
    DraftProposal,
    NewSku,
    PaymentEvent,
    SampleCase,
    WorkbenchError,
)
from .policy import canonical_hash
from .store import Database, Transaction, utc_now

Record = dict[str, Any]


class Sandbox:
    """对模拟数据库执行独立的商品变更、仓库发货和支付通知。"""

    def __init__(self, store: Database) -> None:
        self.store = store

    def add_sku(self, product: NewSku) -> Record:
        """新增规格，已存在的编号绝不覆盖库存。"""
        product_id = product.product_id or product.sku_id
        with self.store.connect(write=True) as conn:
            conn.lock("product", product_id)
            family = conn.execute(
                "SELECT product_name FROM inventory_skus WHERE product_id = ? LIMIT 1",
                (product_id,),
            ).fetchone()
            if family and family["product_name"] != product.product_name:
                raise WorkbenchError(
                    "PRODUCT_MISMATCH", "该商品编号已对应其他商品名称", 409
                )
            row = conn.execute(
                "INSERT INTO inventory_skus "
                "(sku_id, product_id, product_name, variant_label, unit_price_cents, "
                "available_qty, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (sku_id) DO NOTHING RETURNING *",
                (
                    product.sku_id,
                    product_id,
                    product.product_name,
                    product.variant_label,
                    product.unit_price_cents,
                    product.available_qty,
                    utc_now(),
                ),
            ).fetchone()
            if row is None:
                raise WorkbenchError("SKU_EXISTS", "规格编号已经存在", 409)
            return dict(row)

    @staticmethod
    def _catalog_request(
        conn: Transaction,
        sku_id: str,
        event_id: str,
        request_hash: str,
        expected_version: int,
    ) -> tuple[Record, bool]:
        """按商品事件号获取原结果，首次请求则锁定并校验商品版本。"""
        conn.lock("catalog_event", event_id)
        prior = conn.execute(
            "SELECT * FROM catalog_events WHERE event_id = ?", (event_id,)
        ).fetchone()
        if prior:
            if prior["request_hash"] != request_hash:
                raise WorkbenchError("IDEMPOTENCY_CONFLICT", "商品事件号已被占用", 409)
            return {**json.loads(prior["result_json"]), "replayed": True}, True
        conn.lock("sku", sku_id)
        sku = conn.execute(
            "SELECT * FROM inventory_skus WHERE sku_id = ?", (sku_id,)
        ).fetchone()
        if not sku:
            raise WorkbenchError("SKU_NOT_FOUND", "找不到该商品规格", 404)
        if expected_version != sku["version"]:
            raise WorkbenchError(
                "SKU_VERSION_CONFLICT", "商品状态已变化，请刷新后重新确认", 409
            )
        return dict(sku), False

    def sample_case(self, request: SampleCase) -> Record:
        """生成演练用的历史快照，不改变当前可售库存，也不触发下单或支付。"""
        request_hash = canonical_hash(["sample", request.model_dump()])
        with self.store.connect(write=True) as conn:
            sku, replayed = self._catalog_request(
                conn,
                request.sku_id,
                request.event_id,
                request_hash,
                request.expected_version,
            )
            if replayed:
                return sku
            unit_price = sku["unit_price_cents"]
            paid = unit_price * request.qty
            if not 0 < paid <= 2_000_000_000:
                raise WorkbenchError(
                    "INVALID_SAMPLE_TOTAL", "模拟订单实付须在 1 至 20 亿分之间"
                )
            suffix = uuid.uuid4().hex[:12].upper()
            oid = f"DEMO-{suffix}"
            now = utc_now()
            address = {
                "recipient": "模拟客户",
                "phone": "00000000000",
                "province": "示例省",
                "city": "示例市",
                "detail": "演练路 1 号",
            }
            conn.execute(
                "INSERT INTO orders "
                "(order_id, customer_id, customer_name, status, paid_amount_cents, "
                "shipping_address_json, version, created_at, updated_at) "
                "VALUES (?, ?, '模拟客户', ?, ?, ?, 1, ?, ?)",
                (
                    oid,
                    f"TEST-{suffix}",
                    request.order_status,
                    paid,
                    json.dumps(address),
                    now,
                    now,
                ),
            )
            conn.execute(
                "INSERT INTO order_items "
                "(order_id, sku_id, product_name, variant_label, qty, unit_price_cents) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    oid,
                    request.sku_id,
                    sku["product_name"],
                    sku["variant_label"],
                    request.qty,
                    unit_price,
                ),
            )
            tid = AfterSalesEngine.insert_ticket(
                conn,
                order_id=oid,
                subject=f"模拟售后 · {sku['product_name']}",
                customer_message=request.customer_message,
                actor="sandbox",
            )
            result = {"order_id": oid, "ticket_id": tid, "replayed": False}
            conn.execute(
                "INSERT INTO catalog_events (event_id, sku_id, request_hash, result_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    request.event_id,
                    request.sku_id,
                    request_hash,
                    json.dumps(result),
                    now,
                ),
            )
            return result

    def change_sku(self, sku_id: str, change: CatalogChange) -> Record:
        """按商品版本修改价格、上下架或增减库存。重复事件返回原回执。"""
        request_hash = canonical_hash([sku_id, change.model_dump()])
        with self.store.connect(write=True) as conn:
            sku, replayed = self._catalog_request(
                conn, sku_id, change.event_id, request_hash, change.expected_version
            )
            if replayed:
                return sku
            if change.stock_delta:
                move_stock(
                    conn,
                    sku_id,
                    change.stock_delta,
                    f"catalog:{change.event_id}",
                    "restock" if change.stock_delta > 0 else "sale",
                )
            if change.listed is not None or change.unit_price_cents is not None:
                conn.execute(
                    "UPDATE inventory_skus SET listed = COALESCE(?, listed), "
                    "unit_price_cents = COALESCE(?, unit_price_cents), "
                    "version = version + ?, updated_at = ? WHERE sku_id = ?",
                    (
                        None if change.listed is None else int(change.listed),
                        change.unit_price_cents,
                        int(not change.stock_delta),
                        utc_now(),
                        sku_id,
                    ),
                )
            elif not change.stock_delta:
                raise WorkbenchError("EMPTY_CHANGE", "至少需要一项商品变更")
            result = dict(
                conn.execute(
                    "SELECT * FROM inventory_skus WHERE sku_id = ?", (sku_id,)
                ).fetchone()
            )
            result["replayed"] = False
            conn.execute(
                "INSERT INTO catalog_events VALUES (?, ?, ?, ?, ?)",
                (change.event_id, sku_id, request_hash, json.dumps(result), utc_now()),
            )
            return result

    def ship_order(self, order_id: str, expected_version: int) -> Record:
        """仓库与客服竞争同一个待发货状态。"""
        with self.store.connect(write=True) as conn:
            conn.lock("order", order_id)
            before = order_digest(conn, order_id)
            row = conn.execute(
                "UPDATE orders SET status = 'shipped', version = version + 1, "
                "updated_at = ? WHERE order_id = ? AND version = ? "
                "AND status = 'pending_shipment' RETURNING version",
                (utc_now(), order_id, expected_version),
            ).fetchone()
            if not row:
                raise WorkbenchError("SHIP_CONFLICT", "订单已变化或已不能发货", 409)
            record_change(conn, order_id, row["version"], f"ship:{order_id}", before)
            return {
                "order_id": order_id,
                "status": "shipped",
                "version": row["version"],
            }

    def expire_due(self, *, at: datetime | None = None) -> int:
        """扫描到期预留。事件键按原提案派生，重复扫描不会重复释放。"""
        cutoff = at or datetime.now(timezone.utc)
        if cutoff.tzinfo is None:
            raise ValueError("请传入带时区的时间")
        with self.store.connect() as conn:
            due = [
                row["proposal_id"]
                for row in conn.execute(
                    "SELECT h.proposal_id FROM exchange_holds h JOIN after_sales_tickets t "
                    "ON h.ticket_id = t.ticket_id WHERE h.state = 'reserved' AND h.expires_at <= ? "
                    "AND t.status <> 'needs_reconciliation' ORDER BY h.expires_at LIMIT 100",
                    (
                        cutoff.astimezone(timezone.utc).isoformat(
                            timespec="milliseconds"
                        ),
                    ),
                )
            ]
        released = 0
        for pid in due:
            event = PaymentEvent(
                event_id=f"expiry:{pid}",
                proposal_id=pid,
                kind="expired",
                amount_cents=0,
            )
            try:
                result = self.payment_event(event, at=cutoff)
            except WorkbenchError as error:
                if error.code == "RECONCILIATION_REQUIRED":
                    continue
                logging.getLogger(__name__).exception(
                    "到期预留 %s 释放失败，保留原状态等待核对", pid
                )
                continue
            released += int(result["applied"] and not result["replayed"])
        return released

    def payment_event(
        self,
        event: PaymentEvent,
        *,
        at: datetime | None = None,
    ) -> Record:
        """处理模拟补款。本地注入的时钟仅用于可复现的到期实验。

        Parameters
        ----------
        event : PaymentEvent
            以事件号去重。已付款通知须与原补差金额完全一致。
        at : datetime, optional
            仅供模拟器推进时间，传入带时区时间。

        Returns
        -------
        dict
            本次事件的决定与预留状态。到期后收到实款转人工核对。
        """
        if at is not None and at.tzinfo is None:
            raise ValueError("请传入带时区的时间")
        pid = event.proposal_id
        with self.store.connect(write=True) as conn:
            conn.lock("payment_event", event.event_id)
            prior = conn.execute(
                "SELECT * FROM payment_events WHERE event_id = ?", (event.event_id,)
            ).fetchone()
            if prior:
                if any(prior[key] != val for key, val in event.model_dump().items()):
                    raise WorkbenchError("IDEMPOTENCY_CONFLICT", "支付事件号冲突", 409)
                return {**json.loads(prior["result_json"]), "replayed": True}

            prop = conn.execute(
                "SELECT * FROM proposals WHERE proposal_id = ?", (pid,)
            ).fetchone()
            if not prop:
                raise WorkbenchError("PROPOSAL_NOT_FOUND", "找不到原方案", 404)
            tid, oid = prop["ticket_id"], prop["order_id"]
            conn.lock("ticket", tid)
            conn.lock("order", oid)
            hold = conn.execute(
                "SELECT * FROM exchange_holds WHERE proposal_id = ?", (pid,)
            ).fetchone()
            if not hold:
                raise WorkbenchError("HOLD_NOT_FOUND", "没有对应的待补款预留", 404)
            amount = prop["computed_charge_cents"] if event.kind == "paid" else 0
            if event.amount_cents != amount:
                raise WorkbenchError("PAYMENT_MISMATCH", "到账金额与应补金额不符", 409)
            current = at or datetime.now(timezone.utc)
            now = current.astimezone(timezone.utc).isoformat(timespec="milliseconds")
            old_state = hold["state"]
            state = old_state
            if old_state == "reserved":
                expired = now >= hold["expires_at"]
                if event.kind == "expired" and not expired:
                    raise WorkbenchError("HOLD_ACTIVE", "预留尚未到期", 409)
                if not expired:
                    state = "payment_review" if hold["interrupted"] else "paid"
                elif event.kind == "paid":
                    state = "late_payment"
                else:
                    state = "expired"
            elif old_state == "expired" and event.kind == "paid":
                state = "late_payment"

            if state != old_state:
                self._apply_payment(
                    conn, dict(prop), state, old_state, now, event.event_id
                )

            result = {
                "proposal_id": pid,
                "state": state,
                "applied": state != old_state,
                "replayed": False,
            }
            conn.execute(
                "INSERT INTO payment_events VALUES (?, ?, ?, ?, ?, ?)",
                (event.event_id, pid, event.kind, amount, json.dumps(result), now),
            )
            return result

    @staticmethod
    def _apply_payment(
        conn: Transaction,
        prop: Record,
        state: str,
        old_state: str,
        now: str,
        event_id: str,
    ) -> None:
        """只在第一次离开预留态时消耗或释放实物，不重复入账。"""
        tid, oid, pid = prop["ticket_id"], prop["order_id"], prop["proposal_id"]
        before = order_digest(conn, oid)
        ticket = conn.execute(
            "SELECT * FROM after_sales_tickets WHERE ticket_id = ?", (tid,)
        ).fetchone()
        if ticket["status"] == "needs_reconciliation":
            raise WorkbenchError(
                "RECONCILIATION_REQUIRED", "案件已暂停，需人工核对", 409
            )
        paid = state == "paid"
        review = state in {"late_payment", "payment_review"}
        draft = DraftProposal.model_validate_json(prop["params_json"])
        operation = f"payment:{event_id}"
        movements: dict[str, Record] = {}
        if old_state == "reserved":
            if not paid:
                for sku, qty in stock_demand(draft).items():
                    conn.lock("sku", sku)
                    movements[sku] = move_stock(conn, sku, qty, operation, "release")
            for item in draft.items:
                changed = conn.execute(
                    "UPDATE order_items SET held_qty = held_qty - ?, "
                    "returned_qty = returned_qty + ? WHERE id = ? AND order_id = ? "
                    "AND held_qty >= ?",
                    (
                        item.qty,
                        item.qty if paid else 0,
                        item.order_item_id,
                        oid,
                        item.qty,
                    ),
                )
                if changed.rowcount != 1:
                    raise WorkbenchError("HOLD_CONFLICT", "原商品预留数量不一致", 409)
        changed = conn.execute(
            "UPDATE refund_ledger SET status = ?, note = ? WHERE proposal_id = ? "
            "AND kind = 'charge_diff' AND status = ?",
            (
                "failed" if state == "expired" else "succeeded",
                {
                    "expired": "预留到期未收到补款",
                    "paid": "已补款",
                    "late_payment": "迟到补款待核对",
                    "payment_review": "补款前收到新消息，款项待核对",
                }[state],
                pid,
                "pending" if old_state == "reserved" else "failed",
            ),
        )
        if changed.rowcount != 1:
            raise WorkbenchError("LEDGER_CONFLICT", "补差流水不存在或状态异常", 409)
        conn.execute(
            "UPDATE exchange_holds SET state = ?, updated_at = ? WHERE proposal_id = ?",
            (state, now, pid),
        )
        version = conn.execute(
            "UPDATE orders SET version = version + 1, updated_at = ?, "
            "status = CASE WHEN ? = 1 THEN 'exchanged' ELSE status END "
            "WHERE order_id = ? RETURNING version",
            (now, int(paid), oid),
        ).fetchone()["version"]
        conn.execute(
            "UPDATE proposals SET status = ?, updated_at = ? WHERE proposal_id = ?",
            ("executed" if paid else "failed", now, pid),
        )
        status = "resolved" if paid else ("needs_reconciliation" if review else "open")
        note = {
            "paid": "补款已确认，模拟换货完成",
            "expired": "预留到期，已释放库存，需重新报价",
            "payment_review": "客户补充消息后收到补款，已释放预留，请人工核对款项与意愿",
            "late_payment": "预留失效后收到补款，暂停换货并核对款项",
        }[state]
        if review and ticket["active_proposal_id"] not in (None, pid):
            # 新方案可能也已预留，不能覆盖其活动指针或转移回调。
            tid = f"REVIEW-{pid}"
            conn.execute(
                "INSERT INTO after_sales_tickets "
                "(ticket_id, order_id, customer_id, subject, status, risk_level, "
                "owner, last_error, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'needs_reconciliation', 'L2', 'human', ?, ?, ?)",
                (
                    tid,
                    oid,
                    ticket["customer_id"],
                    f"核对旧方案 {pid} 的补款",
                    note,
                    now,
                    now,
                ),
            )
        else:
            conn.execute(
                "UPDATE after_sales_tickets SET status = ?, revision = revision + 1, "
                "active_proposal_id = ?, last_error = ?, owner = ?, "
                "updated_at = ? WHERE ticket_id = ?",
                (
                    status,
                    pid if paid else None,
                    note if not paid else None,
                    "human" if review else ticket["owner"],
                    now,
                    tid,
                ),
            )
        conn.execute(
            "INSERT INTO ticket_messages (ticket_id, role, content, created_at) "
            "VALUES (?, 'system', ?, ?)",
            (tid, note, now),
        )
        conn.execute(
            "INSERT INTO audit_events (ticket_id, order_id, event_type, actor, "
            "payload_json, created_at) VALUES (?, ?, ?, 'sandbox', ?, ?)",
            (
                tid,
                oid,
                f"payment_{state}",
                json.dumps({"event_id": event_id, "proposal_id": pid}),
                now,
            ),
        )
        publish(
            conn,
            tid,
            {
                "paid": "已确认补款，换货已完成。",
                "expired": "预留已到期，库存已释放。如需换货，请重新申请报价。",
                "payment_review": "已收到补款，换货已暂停，客服将核对款项和您的最新要求。",
                "late_payment": "预留失效后收到补款，款项待人工核对，请勿重复付款。",
            }[state],
        )
        record_change(conn, oid, version, operation, before, movements)
