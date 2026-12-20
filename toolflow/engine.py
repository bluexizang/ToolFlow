"""售后事务引擎：乐观锁、防超退账本、原子库存、幂等回执与写后独立回读。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sqlite3
import uuid
from typing import Any, Callable

from .models import DraftProposal, PolicyConfig, ProposalItem, WorkbenchError
from .policy import canonical_hash, evaluate_proposal
from .store import Store, row_dict, utc_now

# 仅供故障注入测试在事务提交与响应返回之间模拟断电/响应丢失。
FaultHook = Callable[[str], None]


class AfterSalesEngine:
    """高并发安全的售后工单处置引擎。"""

    def __init__(self, store: Store, policy: PolicyConfig | None = None) -> None:
        self.store = store
        self.policy = policy or PolicyConfig()

    # ------------------------------------------------------------------
    # 查询与工作台聚合视图
    # ------------------------------------------------------------------

    def dashboard(self) -> dict[str, Any]:
        with self.store.connect() as conn:
            ticket_counts = {
                row["status"]: row["cnt"]
                for row in conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM after_sales_tickets GROUP BY status"
                )
            }
            l2_pending = conn.execute(
                "SELECT COUNT(*) FROM after_sales_tickets "
                "WHERE status IN ('open', 'proposed') AND risk_level = 'L2'"
            ).fetchone()[0]
            refund_total = conn.execute(
                "SELECT COALESCE(SUM(amount_cents), 0) FROM refund_ledger "
                "WHERE kind = 'refund' AND status IN ('pending', 'succeeded')"
            ).fetchone()[0]
            idempotent_replays = conn.execute(
                "SELECT COUNT(*) FROM audit_events WHERE event_type = 'idempotent_replay'"
            ).fetchone()[0]
            conflicts = conn.execute(
                "SELECT COUNT(*) FROM audit_events WHERE event_type = 'execution_conflict'"
            ).fetchone()[0]
        return {
            "tickets_total": sum(ticket_counts.values()),
            "open": ticket_counts.get("open", 0),
            "proposed": ticket_counts.get("proposed", 0),
            "resolved": ticket_counts.get("resolved", 0),
            "rejected": ticket_counts.get("rejected", 0),
            "needs_reconciliation": ticket_counts.get("needs_reconciliation", 0),
            "l2_pending": l2_pending,
            "total_refund_cents": refund_total,
            "idempotent_replays": idempotent_replays,
            "conflicts_blocked": conflicts,
        }

    def list_skus(self) -> list[dict[str, Any]]:
        with self.store.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM inventory_skus ORDER BY sku_id")]

    def list_tickets(
        self,
        *,
        status: str | None = None,
        risk_level: str | None = None,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT t.*, o.customer_name, o.status AS order_status, "
            "o.paid_amount_cents, o.version AS order_version, "
            "p.action AS proposal_action, p.computed_refund_cents, "
            "p.computed_charge_cents, p.status AS proposal_status "
            "FROM after_sales_tickets t "
            "JOIN orders o ON o.order_id = t.order_id "
            "LEFT JOIN proposals p ON p.proposal_id = t.active_proposal_id "
            "WHERE 1 = 1"
        )
        args: list[Any] = []
        if status and status != "all":
            sql += " AND t.status = ?"
            args.append(status)
        if risk_level and risk_level != "all":
            sql += " AND t.risk_level = ?"
            args.append(risk_level)
        if query and query.strip():
            like = f"%{query.strip()}%"
            sql += " AND (t.ticket_id LIKE ? OR t.order_id LIKE ? OR o.customer_name LIKE ? OR t.subject LIKE ?)"
            args.extend([like, like, like, like])
        sql += (
            " ORDER BY CASE t.status WHEN 'needs_reconciliation' THEN 0 "
            "WHEN 'proposed' THEN 1 WHEN 'open' THEN 2 ELSE 3 END, "
            "CASE t.risk_level WHEN 'L2' THEN 0 WHEN 'L1' THEN 1 ELSE 2 END, "
            "t.updated_at DESC"
        )
        with self.store.connect() as conn:
            return [dict(r) for r in conn.execute(sql, args)]

    def get_ticket_detail(self, ticket_id: str) -> dict[str, Any]:
        with self.store.connect() as conn:
            ticket = row_dict(
                conn.execute(
                    "SELECT * FROM after_sales_tickets WHERE ticket_id = ?", (ticket_id,)
                ).fetchone()
            )
            if ticket is None:
                raise WorkbenchError("TICKET_NOT_FOUND", f"工单 {ticket_id} 不存在", status=404)
            order = self._load_order_snapshot(conn, ticket["order_id"])
            messages = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM ticket_messages WHERE ticket_id = ? ORDER BY id",
                    (ticket_id,),
                )
            ]
            proposals = [
                self._decode_proposal(dict(r))
                for r in conn.execute(
                    "SELECT * FROM proposals WHERE ticket_id = ? ORDER BY created_at DESC",
                    (ticket_id,),
                )
            ]
            active = next(
                (p for p in proposals if p["proposal_id"] == ticket["active_proposal_id"]),
                None,
            )
            ledger = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM refund_ledger WHERE order_id = ? ORDER BY created_at DESC",
                    (ticket["order_id"],),
                )
            ]
            audits = [
                self._decode_audit(dict(r))
                for r in conn.execute(
                    "SELECT * FROM audit_events WHERE ticket_id = ? ORDER BY id DESC LIMIT 40",
                    (ticket_id,),
                )
            ]
        return {
            "ticket": ticket,
            "order": order,
            "messages": messages,
            "active_proposal": active,
            "proposals": proposals,
            "ledger": ledger,
            "audits": audits,
        }

    def list_ledger(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.store.connect() as conn:
            return [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM refund_ledger ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                )
            ]

    # ------------------------------------------------------------------
    # 工单与消息写入
    # ------------------------------------------------------------------

    def create_ticket(
        self,
        *,
        order_id: str,
        subject: str,
        customer_message: str,
        ticket_id: str | None = None,
        actor: str = "system",
    ) -> dict[str, Any]:
        now = utc_now()
        tid = ticket_id or f"TK-{uuid.uuid4().hex[:8].upper()}"
        with self.store.connect(write=True) as conn:
            order = conn.execute(
                "SELECT order_id, customer_id FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if order is None:
                raise WorkbenchError("ORDER_NOT_FOUND", f"订单 {order_id} 不存在", status=404)
            conn.execute(
                "INSERT INTO after_sales_tickets "
                "(ticket_id, order_id, customer_id, subject, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'open', ?, ?)",
                (tid, order["order_id"], order["customer_id"], subject.strip(), now, now),
            )
            conn.execute(
                "INSERT INTO ticket_messages (ticket_id, role, content, created_at) "
                "VALUES (?, 'customer', ?, ?)",
                (tid, customer_message.strip(), now),
            )
            self._audit(conn, tid, order_id, "ticket_created", actor, {"subject": subject})
        return self.get_ticket_detail(tid)

    def add_message(
        self,
        ticket_id: str,
        content: str,
        *,
        role: str = "customer",
        actor: str = "agent",
    ) -> dict[str, Any]:
        text = content.strip()
        if not text:
            raise WorkbenchError("EMPTY_MESSAGE", "消息内容不能为空")
        if role not in {"customer", "agent", "system"}:
            raise WorkbenchError("INVALID_ROLE", "不支持的消息角色")
        now = utc_now()
        with self.store.connect(write=True) as conn:
            ticket = conn.execute(
                "SELECT * FROM after_sales_tickets WHERE ticket_id = ?", (ticket_id,)
            ).fetchone()
            if ticket is None:
                raise WorkbenchError("TICKET_NOT_FOUND", f"工单 {ticket_id} 不存在", status=404)
            conn.execute(
                "INSERT INTO ticket_messages (ticket_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (ticket_id, role, text, now),
            )
            # 客户发来新消息可能意味着改口，自动将尚未执行的旧提案置为过期，防止误批。
            if role == "customer" and ticket["status"] == "proposed" and ticket["active_proposal_id"]:
                conn.execute(
                    "UPDATE proposals SET status = 'superseded', updated_at = ? "
                    "WHERE proposal_id = ? AND status = 'pending'",
                    (now, ticket["active_proposal_id"]),
                )
                conn.execute(
                    "UPDATE after_sales_tickets SET status = 'open', active_proposal_id = NULL, "
                    "updated_at = ? WHERE ticket_id = ?",
                    (now, ticket_id),
                )
                self._audit(
                    conn,
                    ticket_id,
                    ticket["order_id"],
                    "proposal_invalidated_by_customer_message",
                    "system",
                    {"previous_proposal_id": ticket["active_proposal_id"]},
                )
            else:
                conn.execute(
                    "UPDATE after_sales_tickets SET updated_at = ? WHERE ticket_id = ?",
                    (now, ticket_id),
                )
            self._audit(conn, ticket_id, ticket["order_id"], "message_added", actor, {"role": role})
        return self.get_ticket_detail(ticket_id)

    # ------------------------------------------------------------------
    # 提案精算、保存与驳回
    # ------------------------------------------------------------------

    def save_proposal(
        self,
        ticket_id: str,
        draft: DraftProposal,
        *,
        actor: str = "agent",
    ) -> dict[str, Any]:
        now = utc_now()
        pid = f"PR-{uuid.uuid4().hex[:10].upper()}"
        auto_execute = False
        with self.store.connect(write=True) as conn:
            ticket = conn.execute(
                "SELECT * FROM after_sales_tickets WHERE ticket_id = ?", (ticket_id,)
            ).fetchone()
            if ticket is None:
                raise WorkbenchError("TICKET_NOT_FOUND", f"工单 {ticket_id} 不存在", status=404)
            if ticket["status"] in {"resolved", "needs_reconciliation"}:
                raise WorkbenchError(
                    "TICKET_CLOSED",
                    f"工单当前状态为 {ticket['status']}，不可继续生成处置方案",
                    status=409,
                )
            order = self._load_order_snapshot(conn, ticket["order_id"])
            skus = {
                row["sku_id"]: dict(row)
                for row in conn.execute("SELECT * FROM inventory_skus")
            }
            recent_count = conn.execute(
                "SELECT COUNT(*) FROM after_sales_tickets WHERE customer_id = ?",
                (ticket["customer_id"],),
            ).fetchone()[0]
            evaluation = evaluate_proposal(
                ticket_id=ticket_id,
                order=order,
                order_items=order["items"],
                skus=skus,
                already_refunded_cents=order["refunded_cents"],
                recent_ticket_count=recent_count,
                draft=draft,
                policy=self.policy,
            )
            conn.execute(
                "UPDATE proposals SET status = 'superseded', updated_at = ? "
                "WHERE ticket_id = ? AND status = 'pending'",
                (now, ticket_id),
            )
            conn.execute(
                "INSERT INTO proposals "
                "(proposal_id, ticket_id, order_id, action, status, risk_level, "
                "params_json, params_hash, expected_order_version, "
                "computed_refund_cents, computed_charge_cents, reasons_json, "
                "source, evidence_quote, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    pid,
                    ticket_id,
                    ticket["order_id"],
                    draft.action,
                    evaluation.risk_level,
                    json.dumps(evaluation.params, ensure_ascii=False),
                    evaluation.params_hash,
                    order["version"],
                    evaluation.refund_cents,
                    evaluation.charge_cents,
                    json.dumps(evaluation.reasons, ensure_ascii=False),
                    draft.source,
                    draft.evidence_quote,
                    now,
                    now,
                ),
            )
            conn.execute(
                "UPDATE after_sales_tickets "
                "SET status = 'proposed', risk_level = ?, active_proposal_id = ?, "
                "last_error = NULL, updated_at = ? WHERE ticket_id = ?",
                (evaluation.risk_level, pid, now, ticket_id),
            )
            self._audit(
                conn,
                ticket_id,
                ticket["order_id"],
                "proposal_created",
                actor,
                {
                    "proposal_id": pid,
                    "action": draft.action,
                    "risk_level": evaluation.risk_level,
                    "refund_cents": evaluation.refund_cents,
                    "charge_cents": evaluation.charge_cents,
                    "expected_order_version": order["version"],
                    "source": draft.source,
                    "params_hash": evaluation.params_hash[:16],
                },
            )
            auto_execute = self.policy.auto_execute_l0 and evaluation.risk_level == "L0"

        if auto_execute:
            self.execute_proposal(
                ticket_id,
                pid,
                idempotency_key=f"auto:{pid}",
                actor="policy_auto_l0",
            )
        return self.get_ticket_detail(ticket_id)

    def reject_proposal(
        self,
        ticket_id: str,
        proposal_id: str,
        *,
        note: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        now = utc_now()
        with self.store.connect(write=True) as conn:
            proposal = conn.execute(
                "SELECT * FROM proposals WHERE proposal_id = ? AND ticket_id = ?",
                (proposal_id, ticket_id),
            ).fetchone()
            if proposal is None:
                raise WorkbenchError("PROPOSAL_NOT_FOUND", "提案不存在", status=404)
            if proposal["status"] != "pending":
                raise WorkbenchError("PROPOSAL_NOT_PENDING", f"提案状态为 {proposal['status']}，无法驳回", status=409)
            conn.execute(
                "UPDATE proposals SET status = 'rejected', updated_at = ? WHERE proposal_id = ?",
                (now, proposal_id),
            )
            conn.execute(
                "UPDATE after_sales_tickets SET status = 'rejected', active_proposal_id = NULL, "
                "updated_at = ? WHERE ticket_id = ?",
                (now, ticket_id),
            )
            if note.strip():
                conn.execute(
                    "INSERT INTO ticket_messages (ticket_id, role, content, created_at) "
                    "VALUES (?, 'system', ?, ?)",
                    (ticket_id, f"方案已驳回：{note.strip()}", now),
                )
            self._audit(
                conn,
                ticket_id,
                proposal["order_id"],
                "proposal_rejected",
                actor,
                {"proposal_id": proposal_id, "note": note.strip()},
            )
        return self.get_ticket_detail(ticket_id)

    # ------------------------------------------------------------------
    # 核心：批准直执行（幂等 + 乐观锁 + 防超退 + 原子库存 + 独立回读）
    # ------------------------------------------------------------------

    def execute_proposal(
        self,
        ticket_id: str,
        proposal_id: str,
        *,
        idempotency_key: str,
        expected_params_hash: str | None = None,
        supervisor_approved: bool = False,
        actor: str = "agent",
        fault_hook: FaultHook | None = None,
    ) -> dict[str, Any]:
        """在同一写事务内提交业务变更、账本与幂等回执，并在提交后独立回读核验。"""
        key = idempotency_key.strip()
        if not key:
            raise WorkbenchError("MISSING_IDEMPOTENCY_KEY", "执行写操作必须提供 idempotency_key")
        request_hash = canonical_hash(
            {
                "ticket_id": ticket_id,
                "proposal_id": proposal_id,
                "expected_params_hash": expected_params_hash,
            }
        )
        now = utc_now()
        expected_state: dict[str, Any] | None = None
        order_id = ""
        replayed_result: dict[str, Any] | None = None

        try:
            with self.store.connect(write=True) as conn:
                prior = conn.execute(
                    "SELECT request_hash, response_json FROM idempotency_receipts "
                    "WHERE idempotency_key = ?",
                    (key,),
                ).fetchone()
                if prior is not None:
                    if prior["request_hash"] != request_hash:
                        raise WorkbenchError(
                            "IDEMPOTENCY_CONFLICT",
                            "同一幂等键被用于不同的执行参数，已拒绝",
                            status=409,
                        )
                    payload = json.loads(prior["response_json"])
                    payload["replayed"] = True
                    self._audit(
                        conn,
                        ticket_id,
                        payload.get("order_id"),
                        "idempotent_replay",
                        actor,
                        {"idempotency_key": key, "proposal_id": proposal_id},
                    )
                    replayed_result = payload
                else:
                    proposal = conn.execute(
                        "SELECT * FROM proposals WHERE proposal_id = ? AND ticket_id = ?",
                        (proposal_id, ticket_id),
                    ).fetchone()
                    if proposal is None:
                        raise WorkbenchError("PROPOSAL_NOT_FOUND", "待执行方案不存在", status=404)
                    order_id = proposal["order_id"]
                    if proposal["status"] != "pending":
                        raise WorkbenchError(
                            "PROPOSAL_NOT_PENDING",
                            f"该方案当前状态为 {proposal['status']}，不可重复执行",
                            status=409,
                        )
                    if expected_params_hash and expected_params_hash != proposal["params_hash"]:
                        raise WorkbenchError(
                            "PROPOSAL_HASH_MISMATCH",
                            "方案指纹不一致，可能已被修改或过期，请重新核对",
                            status=409,
                        )
                    if proposal["risk_level"] == "L2" and not supervisor_approved:
                        raise WorkbenchError(
                            "SUPERVISOR_REQUIRED",
                            "L2 高风险方案必须经过主管复核批准",
                            status=403,
                        )

                    order_snap = self._load_order_snapshot(conn, order_id)
                    if order_snap["version"] != proposal["expected_order_version"]:
                        raise WorkbenchError(
                            "ORDER_VERSION_CONFLICT",
                            f"订单已被并发修改（预期 v{proposal['expected_order_version']}，当前 v{order_snap['version']}），请刷新方案后重试",
                            status=409,
                        )

                    params = json.loads(proposal["params_json"])
                    draft = DraftProposal(
                        action=params["action"],
                        items=[ProposalItem(**i) for i in params["items"]],
                        new_address=params["new_address"],
                        refund_only=params["refund_only"],
                        reason=params["reason"],
                        source=proposal["source"],
                        evidence_quote=proposal["evidence_quote"],
                    )
                    skus = {
                        row["sku_id"]: dict(row)
                        for row in conn.execute("SELECT * FROM inventory_skus")
                    }
                    recent_count = conn.execute(
                        "SELECT COUNT(*) FROM after_sales_tickets WHERE customer_id = ?",
                        (order_snap["customer_id"],),
                    ).fetchone()[0]
                    # 执行前以数据库最新真相重新精算校验，绝不盲信历史提案金额。
                    checked = evaluate_proposal(
                        ticket_id=ticket_id,
                        order=order_snap,
                        order_items=order_snap["items"],
                        skus=skus,
                        already_refunded_cents=order_snap["refunded_cents"],
                        recent_ticket_count=recent_count,
                        draft=draft,
                        policy=self.policy,
                    )
                    if checked.risk_level == "L2" and not supervisor_approved:
                        raise WorkbenchError(
                            "SUPERVISOR_REQUIRED",
                            "最新库存或风控校验已升为 L2 高风险，必须主管复核",
                            status=403,
                        )

                    if fault_hook is not None:
                        fault_hook("before_commit")

                    new_status = order_snap["status"]
                    new_address_json = json.dumps(order_snap["shipping_address"], ensure_ascii=False)
                    sku_deltas: dict[str, int] = {}
                    item_returned_deltas: dict[int, int] = {}

                    if draft.action == "modify_address":
                        assert draft.new_address is not None
                        new_address_json = json.dumps(draft.new_address.model_dump(), ensure_ascii=False)
                    elif draft.action == "cancel_order":
                        new_status = "cancelled"
                    elif draft.action == "return_refund":
                        new_status = "return_requested"
                        for entry in draft.items:
                            cur = conn.execute(
                                "UPDATE order_items SET returned_qty = returned_qty + ? "
                                "WHERE id = ? AND order_id = ? AND returned_qty + ? <= qty",
                                (entry.qty, entry.order_item_id, order_id, entry.qty),
                            )
                            if cur.rowcount != 1:
                                raise WorkbenchError("RETURN_QTY_CONFLICT", "商品可退数量被并发修改", status=409)
                            item_returned_deltas[entry.order_item_id] = entry.qty
                    elif draft.action == "exchange_items":
                        new_status = "exchanged"
                        for entry in draft.items:
                            assert entry.new_sku_id is not None
                            cur = conn.execute(
                                "UPDATE order_items SET returned_qty = returned_qty + ? "
                                "WHERE id = ? AND order_id = ? AND returned_qty + ? <= qty",
                                (entry.qty, entry.order_item_id, order_id, entry.qty),
                            )
                            if cur.rowcount != 1:
                                raise WorkbenchError("EXCHANGE_QTY_CONFLICT", "商品可换数量被并发修改", status=409)
                            inv = conn.execute(
                                "UPDATE inventory_skus SET available_qty = available_qty - ?, updated_at = ? "
                                "WHERE sku_id = ? AND available_qty >= ?",
                                (entry.qty, now, entry.new_sku_id, entry.qty),
                            )
                            if inv.rowcount != 1:
                                raise WorkbenchError("OUT_OF_STOCK", f"SKU {entry.new_sku_id} 已被抢占，库存不足", status=409)
                            sku_deltas[entry.new_sku_id] = sku_deltas.get(entry.new_sku_id, 0) + entry.qty
                            item_returned_deltas[entry.order_item_id] = entry.qty

                    updated_order = conn.execute(
                        "UPDATE orders SET status = ?, shipping_address_json = ?, "
                        "version = version + 1, updated_at = ? "
                        "WHERE order_id = ? AND version = ?",
                        (new_status, new_address_json, now, order_id, proposal["expected_order_version"]),
                    )
                    if updated_order.rowcount != 1:
                        raise WorkbenchError("ORDER_VERSION_CONFLICT", "订单版本冲突，本次操作已安全回滚", status=409)

                    refund_ledger_id = None
                    if checked.refund_cents > 0:
                        # 事务内二次聚合校验退款上限，保证任何路径都绝不超退。
                        already = conn.execute(
                            "SELECT COALESCE(SUM(amount_cents), 0) FROM refund_ledger "
                            "WHERE order_id = ? AND kind = 'refund' AND status IN ('pending', 'succeeded')",
                            (order_id,),
                        ).fetchone()[0]
                        if already + checked.refund_cents > order_snap["paid_amount_cents"]:
                            raise WorkbenchError("REFUND_LIMIT_EXCEEDED", "超出订单实付上限，已拦截", status=409)
                        refund_ledger_id = f"LG-{uuid.uuid4().hex[:10].upper()}"
                        conn.execute(
                            "INSERT INTO refund_ledger "
                            "(ledger_id, order_id, ticket_id, proposal_id, kind, amount_cents, status, note, created_at) "
                            "VALUES (?, ?, ?, ?, 'refund', ?, 'succeeded', ?, ?)",
                            (refund_ledger_id, order_id, ticket_id, proposal_id, checked.refund_cents, draft.action, now),
                        )

                    charge_ledger_id = None
                    if checked.charge_cents > 0:
                        charge_ledger_id = f"LG-{uuid.uuid4().hex[:10].upper()}"
                        conn.execute(
                            "INSERT INTO refund_ledger "
                            "(ledger_id, order_id, ticket_id, proposal_id, kind, amount_cents, status, note, created_at) "
                            "VALUES (?, ?, ?, ?, 'charge_diff', ?, 'pending', '换货待客户补差', ?)",
                            (charge_ledger_id, order_id, ticket_id, proposal_id, checked.charge_cents, now),
                        )

                    conn.execute(
                        "UPDATE proposals SET status = 'executed', computed_refund_cents = ?, "
                        "computed_charge_cents = ?, updated_at = ? WHERE proposal_id = ?",
                        (checked.refund_cents, checked.charge_cents, now, proposal_id),
                    )
                    conn.execute(
                        "UPDATE after_sales_tickets SET status = 'resolved', risk_level = ?, "
                        "last_error = NULL, updated_at = ? WHERE ticket_id = ?",
                        (checked.risk_level, now, ticket_id),
                    )
                    summary_text = "；".join(checked.summary_lines)
                    conn.execute(
                        "INSERT INTO ticket_messages (ticket_id, role, content, created_at) "
                        "VALUES (?, 'system', ?, ?)",
                        (ticket_id, f"已执行并入账（v{order_snap['version'] + 1}）：{summary_text}", now),
                    )
                    result = {
                        "ok": True,
                        "replayed": False,
                        "ticket_id": ticket_id,
                        "proposal_id": proposal_id,
                        "order_id": order_id,
                        "action": draft.action,
                        "risk_level": checked.risk_level,
                        "new_order_status": new_status,
                        "new_order_version": order_snap["version"] + 1,
                        "refund_cents": checked.refund_cents,
                        "charge_cents": checked.charge_cents,
                        "refund_ledger_id": refund_ledger_id,
                        "charge_ledger_id": charge_ledger_id,
                        "idempotency_key": key,
                        "readback_verified": False,
                    }
                    conn.execute(
                        "INSERT INTO idempotency_receipts "
                        "(idempotency_key, request_hash, response_json, created_at) "
                        "VALUES (?, ?, ?, ?)",
                        (key, request_hash, json.dumps(result, ensure_ascii=False), now),
                    )
                    self._audit(
                        conn,
                        ticket_id,
                        order_id,
                        "proposal_executed",
                        actor,
                        {
                            "proposal_id": proposal_id,
                            "action": draft.action,
                            "refund_cents": checked.refund_cents,
                            "charge_cents": checked.charge_cents,
                            "new_order_version": order_snap["version"] + 1,
                            "idempotency_key": key,
                        },
                    )
                    expected_state = {
                        "status": new_status,
                        "version": order_snap["version"] + 1,
                        "refunded_cents": order_snap["refunded_cents"] + checked.refund_cents,
                        "skus": {
                            sku_id: skus[sku_id]["available_qty"] - delta
                            for sku_id, delta in sku_deltas.items()
                        },
                        "returned": {
                            item["id"]: item["returned_qty"] + item_returned_deltas.get(item["id"], 0)
                            for item in order_snap["items"]
                        },
                        "result": result,
                    }
        except WorkbenchError as err:
            if err.status == 409:
                self._record_conflict(ticket_id, order_id or None, actor, err.code, err.message)
            raise

        if replayed_result is not None:
            return replayed_result

        if fault_hook is not None:
            fault_hook("after_commit")

        # 独立只读连接回查验证最终状态；发现不一致立即置为待核对，不盲重试。
        assert expected_state is not None
        verified = self._verify_readback(ticket_id, order_id, expected_state, fault_hook=fault_hook)
        result = expected_state["result"]
        result["readback_verified"] = verified
        return result

    def _verify_readback(
        self,
        ticket_id: str,
        order_id: str,
        expected: dict[str, Any],
        *,
        fault_hook: FaultHook | None = None,
    ) -> bool:
        try:
            if fault_hook is not None:
                fault_hook("before_readback")
            with self.store.connect() as conn:
                snap = self._load_order_snapshot(conn, order_id)
                mismatch: list[str] = []
                if snap["status"] != expected["status"]:
                    mismatch.append("status")
                if snap["version"] != expected["version"]:
                    mismatch.append("version")
                if snap["refunded_cents"] != expected["refunded_cents"]:
                    mismatch.append("refunded_cents")
                actual_returned = {item["id"]: item["returned_qty"] for item in snap["items"]}
                if actual_returned != expected["returned"]:
                    mismatch.append("returned_qty")
                for sku_id, expected_qty in expected["skus"].items():
                    row = conn.execute(
                        "SELECT available_qty FROM inventory_skus WHERE sku_id = ?", (sku_id,)
                    ).fetchone()
                    if row is None or row["available_qty"] != expected_qty:
                        mismatch.append(f"sku:{sku_id}")
        except Exception as error:
            mismatch = [f"readback_error:{type(error).__name__}"]

        now = utc_now()
        with self.store.connect(write=True) as conn:
            if not mismatch:
                self._audit(
                    conn, ticket_id, order_id, "readback_verified", "system",
                    {"version": expected["version"]},
                )
                return True
            conn.execute(
                "UPDATE after_sales_tickets SET status = 'needs_reconciliation', "
                "last_error = ?, updated_at = ? WHERE ticket_id = ?",
                ("回读不一致：" + ", ".join(mismatch), now, ticket_id),
            )
            self._audit(
                conn, ticket_id, order_id, "readback_mismatch", "system",
                {"mismatch": mismatch},
            )
        raise WorkbenchError(
            "READBACK_MISMATCH",
            "事务可能已提交，但回读核验不一致；工单已暂停为待核对，请勿重复提交",
            status=500,
        )

    # ------------------------------------------------------------------
    # 工作台内置并发压测（使用独立临时数据库，绝不污染业务数据）
    # ------------------------------------------------------------------

    @staticmethod
    def run_self_stress_test(tmp_db_path: str, *, concurrency: int = 50, stock: int = 10) -> dict[str, Any]:
        """运行两组真并发验证：抢库存换货防超卖 + 同订单并发退款防超退。"""
        store = Store(tmp_db_path)
        engine = AfterSalesEngine(store, PolicyConfig(l2_min_refund_cents=1_000_000))
        now = utc_now()
        with store.connect(write=True) as conn:
            conn.execute(
                "INSERT INTO inventory_skus VALUES (?, ?, ?, ?, ?, ?)",
                ("SKU-OLD", "保温水瓶", "黑色 500ml", 12_900, 100, now),
            )
            conn.execute(
                "INSERT INTO inventory_skus VALUES (?, ?, ?, ?, ?, ?)",
                ("SKU-HOT", "护眼台灯", "白色 Pro", 12_900, stock, now),
            )
            addr = json.dumps(
                {"recipient": "压测用户", "phone": "13800000000", "province": "上海", "city": "上海市", "detail": "张江路 1 号"},
                ensure_ascii=False,
            )
            for i in range(concurrency):
                oid = f"EX-{i:03d}"
                conn.execute(
                    "INSERT INTO orders VALUES (?, ?, ?, 'delivered', 12900, ?, 1, ?, ?)",
                    (oid, f"CU-{i:03d}", f"买家{i}", addr, now, now),
                )
                conn.execute(
                    "INSERT INTO order_items (order_id, sku_id, product_name, variant_label, qty, returned_qty, unit_price_cents) "
                    "VALUES (?, 'SKU-OLD', '保温水瓶', '黑色 500ml', 1, 0, 12900)",
                    (oid,),
                )
            conn.execute(
                "INSERT INTO orders VALUES ('RF-001', 'CU-RF', '退款并发买家', 'delivered', 10000, ?, 1, ?, ?)",
                (addr, now, now),
            )
            conn.execute(
                "INSERT INTO order_items (order_id, sku_id, product_name, variant_label, qty, returned_qty, unit_price_cents) "
                "VALUES ('RF-001', 'SKU-OLD', '保温水瓶', '黑色 500ml', 1, 0, 10000)",
                (),
            )

        exchange_tasks: list[tuple[str, str]] = []
        for i in range(concurrency):
            detail = engine.create_ticket(
                order_id=f"EX-{i:03d}", subject="并发抢换货", customer_message="换成白色 Pro"
            )
            item_id = detail["order"]["items"][0]["id"]
            saved = engine.save_proposal(
                detail["ticket"]["ticket_id"],
                DraftProposal(
                    action="exchange_items",
                    items=[ProposalItem(order_item_id=item_id, qty=1, new_sku_id="SKU-HOT")],
                ),
            )
            exchange_tasks.append((saved["ticket"]["ticket_id"], saved["active_proposal"]["proposal_id"]))

        ex_ok = ex_fail = 0
        with ThreadPoolExecutor(max_workers=min(24, concurrency)) as pool:
            futs = [
                pool.submit(
                    engine.execute_proposal, tid, pid,
                    idempotency_key=f"stress-ex-{tid}", supervisor_approved=True,
                )
                for tid, pid in exchange_tasks
            ]
            for fut in as_completed(futs):
                try:
                    fut.result()
                    ex_ok += 1
                except WorkbenchError:
                    ex_fail += 1

        refund_tasks: list[tuple[str, str]] = []
        for i in range(concurrency):
            detail = engine.create_ticket(
                order_id="RF-001", subject=f"并发退款-{i}", customer_message="申请退货退款"
            )
            item_id = detail["order"]["items"][0]["id"]
            saved = engine.save_proposal(
                detail["ticket"]["ticket_id"],
                DraftProposal(
                    action="return_refund",
                    items=[ProposalItem(order_item_id=item_id, qty=1)],
                ),
            )
            refund_tasks.append((saved["ticket"]["ticket_id"], saved["active_proposal"]["proposal_id"]))

        rf_ok = rf_fail = 0
        with ThreadPoolExecutor(max_workers=min(24, concurrency)) as pool:
            futs = [
                pool.submit(
                    engine.execute_proposal, tid, pid,
                    idempotency_key=f"stress-rf-{tid}", supervisor_approved=True,
                )
                for tid, pid in refund_tasks
            ]
            for fut in as_completed(futs):
                try:
                    fut.result()
                    rf_ok += 1
                except WorkbenchError:
                    rf_fail += 1

        with store.connect() as conn:
            final_stock = conn.execute(
                "SELECT available_qty FROM inventory_skus WHERE sku_id = 'SKU-HOT'"
            ).fetchone()[0]
            total_refunded = conn.execute(
                "SELECT COALESCE(SUM(amount_cents), 0) FROM refund_ledger "
                "WHERE order_id = 'RF-001' AND kind = 'refund' AND status = 'succeeded'"
            ).fetchone()[0]

        return {
            "concurrency": concurrency,
            "initial_stock": stock,
            "exchange_succeeded": ex_ok,
            "exchange_blocked": ex_fail,
            "final_stock": final_stock,
            "oversell_count": max(0, stock - final_stock - ex_ok) + max(0, -final_stock),
            "refund_succeeded": rf_ok,
            "refund_blocked": rf_fail,
            "total_refunded_cents": total_refunded,
            "over_refund": total_refunded > 10_000,
            "passed": (
                ex_ok == stock
                and final_stock == 0
                and rf_ok == 1
                and total_refunded == 10_000
            ),
        }

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    @staticmethod
    def _load_order_snapshot(conn: sqlite3.Connection, order_id: str) -> dict[str, Any]:
        order = row_dict(conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone())
        if order is None:
            raise WorkbenchError("ORDER_NOT_FOUND", f"订单 {order_id} 不存在", status=404)
        order["shipping_address"] = json.loads(order.pop("shipping_address_json"))
        order["items"] = [
            dict(r)
            for r in conn.execute(
                "SELECT oi.*, sku.available_qty AS current_stock "
                "FROM order_items oi "
                "JOIN inventory_skus sku ON sku.sku_id = oi.sku_id "
                "WHERE oi.order_id = ? ORDER BY oi.id",
                (order_id,),
            )
        ]
        refunded = conn.execute(
            "SELECT COALESCE(SUM(amount_cents), 0) FROM refund_ledger "
            "WHERE order_id = ? AND kind = 'refund' AND status IN ('pending', 'succeeded')",
            (order_id,),
        ).fetchone()[0]
        order["refunded_cents"] = refunded
        order["remaining_refundable_cents"] = max(0, order["paid_amount_cents"] - refunded)
        return order

    @staticmethod
    def _decode_proposal(row: dict[str, Any]) -> dict[str, Any]:
        row["params"] = json.loads(row.pop("params_json"))
        row["reasons"] = json.loads(row.pop("reasons_json"))
        return row

    @staticmethod
    def _decode_audit(row: dict[str, Any]) -> dict[str, Any]:
        row["payload"] = json.loads(row.pop("payload_json"))
        return row

    @staticmethod
    def _audit(
        conn: sqlite3.Connection,
        ticket_id: str | None,
        order_id: str | None,
        event_type: str,
        actor: str,
        payload: dict[str, Any],
    ) -> None:
        conn.execute(
            "INSERT INTO audit_events (ticket_id, order_id, event_type, actor, payload_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (ticket_id, order_id, event_type, actor, json.dumps(payload, ensure_ascii=False), utc_now()),
        )

    def _record_conflict(
        self, ticket_id: str, order_id: str | None, actor: str, code: str, message: str
    ) -> None:
        try:
            with self.store.connect(write=True) as conn:
                self._audit(
                    conn, ticket_id, order_id, "execution_conflict", actor,
                    {"code": code, "message": message},
                )
        except Exception:
            pass
