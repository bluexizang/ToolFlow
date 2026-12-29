"""售后事务引擎：乐观锁、防超退账本、原子库存、幂等回执与写后独立回读。"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from toolflow_support.replies import quote_reply, receipt_reply

from .conversation import CustomerScope, describe_items, publish
from .effects import (
    load_targets,
    move_stock,
    order_digest,
    record_change,
    stock_demand,
    verify_effect,
)
from .models import (
    Capabilities,
    CaseVersion,
    DraftProposal,
    PolicyConfig,
    ServiceReply,
    WorkbenchError,
)
from .policy import canonical_hash, evaluate_proposal
from .store import Database, Transaction, row_dict, utc_now

# 仅供故障注入测试在事务提交与响应返回之间模拟断电/响应丢失。
FaultHook = Callable[[str], None]


class AfterSalesEngine:
    """高并发安全的售后工单处置引擎。"""

    capabilities = Capabilities(
        conditional_write=True,
        idempotent_execution=True,
        receipt_lookup=True,
    )

    def __init__(
        self,
        store: Database,
        policy: PolicyConfig | None = None,
        *,
        customer: CustomerScope | None = None,
    ) -> None:
        self.customer = customer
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
                    "SELECT status, COUNT(*) AS cnt FROM ticket_state GROUP BY status"
                )
            }
            l2_pending = conn.execute(
                "SELECT COUNT(*) AS value FROM ticket_state "
                "WHERE status IN ('open', 'proposed') AND risk_level = 'L2'"
            ).fetchone()["value"]
            refund_total = conn.execute(
                "SELECT COALESCE(SUM(amount_cents), 0) AS value FROM refund_ledger "
                "WHERE kind = 'refund' AND status IN ('pending', 'succeeded')"
            ).fetchone()["value"]
            idempotent_replays = conn.execute(
                "SELECT COUNT(*) AS value FROM audit_events WHERE event_type = 'idempotent_replay'"
            ).fetchone()["value"]
            conflicts = conn.execute(
                "SELECT COUNT(*) AS value FROM audit_events WHERE event_type = 'execution_conflict'"
            ).fetchone()["value"]
        return {
            "tickets_total": sum(ticket_counts.values()),
            "open": ticket_counts.get("open", 0),
            "proposed": ticket_counts.get("proposed", 0),
            "verifying": ticket_counts.get("verifying", 0),
            "awaiting_payment": ticket_counts.get("awaiting_payment", 0),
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
            return [
                dict(r)
                for r in conn.execute("SELECT * FROM inventory_skus ORDER BY sku_id")
            ]

    def available_variants(self, order_id: str) -> list[dict[str, Any]]:
        """只将订单涉及的同款在售规格暴露给客服。"""
        if self.customer and self.customer.order_id != order_id:
            raise WorkbenchError("CUSTOMER_SCOPE", "无法读取其他订单的商品", 403)
        with self.store.connect() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM inventory_skus WHERE listed = 1 AND product_id IN "
                    "(SELECT s.product_id FROM order_items i JOIN inventory_skus s "
                    "ON i.sku_id = s.sku_id WHERE i.order_id = ?) ORDER BY sku_id",
                    (order_id,),
                )
            ]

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
            "FROM ticket_state t "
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
                    "SELECT * FROM ticket_state WHERE ticket_id = ?", (ticket_id,)
                ).fetchone()
            )
            if ticket is None:
                raise WorkbenchError(
                    "TICKET_NOT_FOUND", f"工单 {ticket_id} 不存在", status=404
                )
            order = self._load_order_snapshot(conn, ticket["order_id"])
            if self.customer:
                self.customer.check(ticket, order)
            verifying = (
                conn.execute(
                    "SELECT 1 FROM pending_readbacks WHERE ticket_id = ? LIMIT 1",
                    (ticket_id,),
                ).fetchone()
                is not None
            )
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
                (
                    p
                    for p in proposals
                    if p["proposal_id"] == ticket["active_proposal_id"]
                ),
                None,
            )
            ledger = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM refund_ledger WHERE order_id = ? ORDER BY created_at DESC",
                    (ticket["order_id"],),
                )
            ]
            hold = row_dict(
                conn.execute(
                    "SELECT * FROM exchange_holds WHERE proposal_id = ?",
                    (ticket["active_proposal_id"],),
                ).fetchone()
            )
            advice_row = conn.execute(
                "SELECT payload_json FROM audit_events WHERE ticket_id = ? "
                "AND event_type = 'service_advice' ORDER BY id DESC LIMIT 1",
                (ticket_id,),
            ).fetchone()
            advice = json.loads(advice_row["payload_json"]) if advice_row else {}
            audits = [
                self._decode_audit(dict(r))
                for r in conn.execute(
                    "SELECT * FROM audit_events WHERE ticket_id = ? ORDER BY id DESC LIMIT 40",
                    (ticket_id,),
                )
            ]
        reply = (
            advice.get("reply")
            if (
                advice.get("revision") == ticket["revision"]
                and advice.get("order_version") == order["version"]
            )
            else None
        )
        quote = None
        if (
            active
            and ticket["status"] == "proposed"
            and active["expected_order_version"] == order["version"]
        ):
            quote = quote_reply(active).model_dump()
        return {
            "ticket": ticket,
            "verifying": verifying,
            "reply": quote or reply,
            "hold": hold,
            "order": order,
            "messages": messages,
            "active_proposal": active,
            "proposals": proposals,
            "ledger": ledger,
            "audits": audits,
            "advice": reply,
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
        with self.store.connect(write=True) as conn:
            tid = self.insert_ticket(
                conn,
                order_id=order_id,
                subject=subject,
                customer_message=customer_message,
                ticket_id=ticket_id,
                actor=actor,
            )
        return self.get_ticket_detail(tid)

    @staticmethod
    def insert_ticket(
        conn: Transaction,
        *,
        order_id: str,
        subject: str,
        customer_message: str,
        ticket_id: str | None = None,
        actor: str = "system",
    ) -> str:
        """在调用方的事务中创建工单，供模拟历史订单与工单原子写入。"""
        now = utc_now()
        tid = ticket_id or f"TK-{uuid.uuid4().hex[:12].upper()}"
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", tid):
            raise WorkbenchError(
                "INVALID_TICKET_ID", "工单号仅支持 1 至 128 位字母、数字、横线或下划线"
            )
        if not subject.strip() or not customer_message.strip():
            raise WorkbenchError("EMPTY_MESSAGE", "工单主题和客户消息不能为空")
        conn.lock("order", order_id)
        order = conn.execute(
            "SELECT order_id, customer_id FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
        if order is None:
            raise WorkbenchError(
                "ORDER_NOT_FOUND", f"订单 {order_id} 不存在", status=404
            )
        conn.lock("customer", order["customer_id"])
        created = conn.execute(
            "INSERT INTO after_sales_tickets "
            "(ticket_id, order_id, customer_id, subject, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'open', ?, ?) ON CONFLICT (ticket_id) DO NOTHING",
            (tid, order["order_id"], order["customer_id"], subject.strip(), now, now),
        )
        if not created.rowcount:
            raise WorkbenchError("TICKET_EXISTS", "工单号已存在", 409)
        conn.execute(
            "INSERT INTO ticket_messages (ticket_id, role, content, created_at) "
            "VALUES (?, 'customer', ?, ?)",
            (tid, customer_message.strip(), now),
        )
        AfterSalesEngine._audit(
            conn, tid, order_id, "ticket_created", actor, {"subject": subject}
        )
        return tid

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
        if role not in {"customer", "agent", "system", "reply"}:
            raise WorkbenchError("INVALID_ROLE", "不支持的消息角色")
        now = utc_now()
        with self.store.connect(write=True) as conn:
            conn.lock("ticket", ticket_id)
            ticket = conn.execute(
                "SELECT * FROM ticket_state WHERE ticket_id = ?", (ticket_id,)
            ).fetchone()
            if ticket is None:
                raise WorkbenchError(
                    "TICKET_NOT_FOUND", f"工单 {ticket_id} 不存在", status=404
                )
            if self.customer:
                self._check_customer(conn, ticket)
                if role != "customer" or ticket["status"] not in {
                    "open",
                    "proposed",
                    "awaiting_payment",
                }:
                    raise WorkbenchError("CASE_PAUSED", "当前售后已暂停或结束", 409)
            if role == "reply":
                publish(conn, ticket_id, text)
            else:
                conn.execute(
                    "INSERT INTO ticket_messages (ticket_id, role, content, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (ticket_id, role, text, now),
                )
            # 客户发来新消息可能意味着改口，自动将尚未执行的旧提案置为过期，防止误批。
            if (
                role == "customer"
                and ticket["status"] == "proposed"
                and ticket["active_proposal_id"]
            ):
                conn.execute(
                    "UPDATE proposals SET status = 'superseded', updated_at = ? "
                    "WHERE proposal_id = ? AND status = 'pending'",
                    (now, ticket["active_proposal_id"]),
                )
                conn.execute(
                    "UPDATE after_sales_tickets SET status = 'open', active_proposal_id = NULL, risk_level = NULL, revision = revision + 1, "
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
            elif role == "customer" and ticket["status"] == "awaiting_payment":
                conn.execute(
                    "UPDATE exchange_holds SET interrupted = 1, updated_at = ? "
                    "WHERE proposal_id = ? AND state = 'reserved'",
                    (now, ticket["active_proposal_id"]),
                )
                conn.execute(
                    "UPDATE after_sales_tickets SET revision = revision + 1, owner = 'human', "
                    "last_error = ?, updated_at = ? WHERE ticket_id = ?",
                    ("补款前收到新消息，暂停自动换货，需核对最新意愿", now, ticket_id),
                )
            else:
                conn.execute(
                    "UPDATE after_sales_tickets SET revision = revision + 1, updated_at = ? WHERE ticket_id = ?",
                    (now, ticket_id),
                )
            self._audit(
                conn,
                ticket_id,
                ticket["order_id"],
                "message_added",
                actor,
                {"role": role},
            )
        detail = self.get_ticket_detail(ticket_id)
        if self.customer and detail["ticket"]["revision"] != ticket["revision"] + 1:
            raise WorkbenchError("STALE_CONTEXT", "对话已更新，请查看最新消息", 409)
        return detail

    def _check_customer(self, conn: Transaction, ticket: Any) -> None:
        """在工单锁内验证当前登录范围，按工单、订单的顺序加锁。"""
        if self.customer:
            conn.lock("order", ticket["order_id"])
            order = conn.execute(
                "SELECT customer_id, order_id FROM orders WHERE order_id = ?",
                (ticket["order_id"],),
            ).fetchone()
            self.customer.check(dict(ticket), dict(order))

    # ------------------------------------------------------------------
    # 提案精算、保存与驳回
    # ------------------------------------------------------------------

    def record_advice(
        self,
        context: CaseVersion,
        reply: ServiceReply,
    ) -> dict[str, Any]:
        """原子保存无交易建议，并撤掉该轮仍可执行的旧方案。"""
        tid = context.ticket_id
        with self.store.connect(write=True) as conn:
            conn.lock("ticket", tid)
            ticket = conn.execute(
                "SELECT * FROM ticket_state WHERE ticket_id = ?", (tid,)
            ).fetchone()
            if not ticket or ticket["revision"] != context.revision:
                raise WorkbenchError("STALE_CONTEXT", "案件已发生变化，请重新读取", 409)
            if ticket["owner"] != "agent" or ticket["status"] not in {
                "open",
                "proposed",
            }:
                raise WorkbenchError("CASE_PAUSED", "已接管或案件暂不可变更", 409)
            oid = ticket["order_id"]
            conn.lock("order", oid)
            current = conn.execute(
                "SELECT order_id, customer_id, version FROM orders WHERE order_id = ?",
                (oid,),
            ).fetchone()
            if current["version"] != context.order_version:
                raise WorkbenchError(
                    "ORDER_VERSION_CONFLICT", "订单已更新，请重新查询", 409
                )
            if self.customer:
                self.customer.check(dict(ticket), dict(current))
                publish(conn, tid, reply.message)
            now = utc_now()
            conn.execute(
                "UPDATE proposals SET status = 'superseded', updated_at = ? "
                "WHERE ticket_id = ? AND status = 'pending'",
                (now, tid),
            )
            conn.execute(
                "UPDATE after_sales_tickets SET status = 'open', revision = revision + 1, "
                "active_proposal_id = NULL, risk_level = NULL, updated_at = ? "
                "WHERE ticket_id = ?",
                (now, tid),
            )
            self._audit(
                conn,
                tid,
                oid,
                "service_advice",
                "agent",
                {
                    "revision": context.revision + 1,
                    "order_version": context.order_version,
                    "reply": reply.model_dump(),
                },
            )
        return self.get_ticket_detail(tid)

    def set_owner(self, ticket_id: str, owner: str, revision: int) -> dict[str, Any]:
        """切换人工接管状态，使上一位处理人的待批提案和未返回的请求失效。"""
        if owner not in {"human", "agent"}:
            raise WorkbenchError("INVALID_OWNER", "接管方不正确")
        with self.store.connect(write=True) as conn:
            conn.lock("ticket", ticket_id)
            ticket = conn.execute(
                "SELECT * FROM ticket_state WHERE ticket_id = ?", (ticket_id,)
            ).fetchone()
            if not ticket:
                raise WorkbenchError("TICKET_NOT_FOUND", "工单不存在", 404)
            if ticket["revision"] != revision:
                raise WorkbenchError("STALE_CONTEXT", "案件已更新，请刷新后再接管", 409)
            if ticket["status"] not in {"open", "proposed"}:
                raise WorkbenchError("TICKET_CLOSED", "该状态不能转交", 409)
            if owner != ticket["owner"]:
                now = utc_now()
                conn.execute(
                    "UPDATE proposals SET status = 'superseded', updated_at = ? "
                    "WHERE ticket_id = ? AND status = 'pending'",
                    (now, ticket_id),
                )
                conn.execute(
                    "UPDATE after_sales_tickets SET owner = ?, revision = revision + 1, "
                    "status = 'open', active_proposal_id = NULL, risk_level = NULL, "
                    "updated_at = ? WHERE ticket_id = ?",
                    (owner, now, ticket_id),
                )
                self._audit(
                    conn,
                    ticket_id,
                    ticket["order_id"],
                    "ownership_changed",
                    "operator",
                    {"owner": owner},
                )
        return self.get_ticket_detail(ticket_id)

    def _recent_ticket_count(self, conn: Transaction, customer_id: str) -> int:
        """按用户维度统计最近一段时间内的工单，覆盖本次申请。"""
        start = datetime.now(timezone.utc) - timedelta(days=self.policy.frequency_days)
        return int(
            conn.execute(
                "SELECT COUNT(*) AS n FROM after_sales_tickets "
                "WHERE customer_id = ? AND created_at >= ?",
                (customer_id, start.isoformat(timespec="milliseconds")),
            ).fetchone()["n"]
        )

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
            conn.lock("ticket", ticket_id)
            ticket = conn.execute(
                "SELECT * FROM ticket_state WHERE ticket_id = ?", (ticket_id,)
            ).fetchone()
            if ticket is None:
                raise WorkbenchError(
                    "TICKET_NOT_FOUND", f"工单 {ticket_id} 不存在", status=404
                )
            context = draft.based_on
            if context and (
                context.ticket_id != ticket_id or context.revision != ticket["revision"]
            ):
                raise WorkbenchError(
                    "STALE_CONTEXT", "对话或处理人已更新，旧草案已丢弃", 409
                )
            if draft.source != "manual" or actor == "requote":
                if context is None:
                    raise WorkbenchError(
                        "MISSING_CONTEXT", "生成草案必须绑定读取版本", 409
                    )
                if ticket["owner"] != "agent":
                    raise WorkbenchError("HUMAN_TAKEOVER", "已由人工接管", 409)
            if ticket["status"] not in {"open", "proposed"}:
                raise WorkbenchError(
                    "TICKET_CLOSED",
                    f"工单当前状态为 {ticket['status']}，不可继续生成处置方案",
                    status=409,
                )
            conn.lock("order", ticket["order_id"])
            order = self._load_order_snapshot(conn, ticket["order_id"])
            if context and context.order_version != order["version"]:
                raise WorkbenchError(
                    "ORDER_VERSION_CONFLICT", "订单已更新，请重新查询", 409
                )
            if self.customer:
                self.customer.check(dict(ticket), order)
            skus = load_targets(conn, draft)
            recent_count = self._recent_ticket_count(conn, ticket["customer_id"])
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
            notify = self.customer is not None
            if actor == "requote" and ticket["active_proposal_id"]:
                original = conn.execute(
                    "SELECT customer_notified FROM proposals WHERE proposal_id = ?",
                    (ticket["active_proposal_id"],),
                ).fetchone()
                notify = bool(original and original["customer_notified"])
            summary = describe_items(draft, order["items"], skus)
            conn.execute(
                "INSERT INTO proposals "
                "(proposal_id, ticket_id, order_id, action, status, risk_level, "
                "params_json, params_hash, expected_order_version, "
                "computed_refund_cents, computed_charge_cents, reasons_json, "
                "source, evidence_quote, customer_summary, customer_notified, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                    summary,
                    int(notify),
                    now,
                    now,
                ),
            )
            conn.execute(
                "UPDATE after_sales_tickets "
                "SET status = 'proposed', revision = revision + 1, risk_level = ?, active_proposal_id = ?, "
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
            if notify:
                reply = quote_reply(
                    {
                        "action": draft.action,
                        "customer_summary": summary,
                        "params": evaluation.params,
                        "computed_charge_cents": evaluation.charge_cents,
                        "computed_refund_cents": evaluation.refund_cents,
                    }
                )
                prefix = "原方案已失效，报价已更新。" if actor == "requote" else ""
                publish(conn, ticket_id, prefix + reply.message)
            auto_execute = (
                self.policy.auto_execute_l0
                and evaluation.risk_level == "L0"
                and draft.source == "manual"
                and context is None
                and ticket["owner"] == "agent"
            )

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
            conn.lock("ticket", ticket_id)
            proposal = conn.execute(
                "SELECT * FROM proposals WHERE proposal_id = ? AND ticket_id = ?",
                (proposal_id, ticket_id),
            ).fetchone()
            if proposal is None:
                raise WorkbenchError("PROPOSAL_NOT_FOUND", "提案不存在", status=404)
            if proposal["status"] != "pending":
                raise WorkbenchError(
                    "PROPOSAL_NOT_PENDING",
                    f"提案状态为 {proposal['status']}，无法驳回",
                    status=409,
                )
            conn.execute(
                "UPDATE proposals SET status = 'rejected', updated_at = ? WHERE proposal_id = ?",
                (now, proposal_id),
            )
            conn.execute(
                "UPDATE after_sales_tickets SET status = 'rejected', revision = revision + 1, active_proposal_id = NULL, "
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

    @staticmethod
    def _request_hash(
        ticket_id: str,
        proposal_id: str,
        expected_params_hash: str | None,
    ) -> str:
        return canonical_hash(
            {
                "ticket_id": ticket_id,
                "proposal_id": proposal_id,
                "expected_params_hash": expected_params_hash,
            }
        )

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
        """先锁幂等键和工单，再锁订单及目标库存。外部推理不占用事务。"""
        key = idempotency_key.strip()
        if not key or len(key) > 200:
            raise WorkbenchError(
                "MISSING_IDEMPOTENCY_KEY", "需要 1 到 200 个字符的操作键"
            )
        request_hash = self._request_hash(ticket_id, proposal_id, expected_params_hash)
        order_id = None
        try:
            with self.store.connect(write=True) as conn:
                conn.lock("receipt", key)
                previous = conn.execute(
                    "SELECT request_hash FROM idempotency_receipts WHERE idempotency_key = ?",
                    (key,),
                ).fetchone()
                if previous and previous["request_hash"] != request_hash:
                    raise WorkbenchError(
                        "IDEMPOTENCY_CONFLICT", "同一操作键不能更换请求参数", 409
                    )
                if not previous:
                    conn.lock("ticket", ticket_id)
                    ticket = conn.execute(
                        "SELECT * FROM ticket_state WHERE ticket_id = ?", (ticket_id,)
                    ).fetchone()
                    if not ticket:
                        raise WorkbenchError("TICKET_NOT_FOUND", "找不到工单", 404)
                    order_id = ticket["order_id"]
                    conn.lock("order", order_id)
                    result, expected = self._commit_operation(
                        conn,
                        dict(ticket),
                        proposal_id,
                        key,
                        expected_params_hash,
                        supervisor_approved,
                        actor,
                    )
                    conn.execute(
                        "INSERT INTO idempotency_receipts "
                        "(idempotency_key, request_hash, response_json, verification_json, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            key,
                            request_hash,
                            json.dumps(result),
                            json.dumps(expected),
                            utc_now(),
                        ),
                    )
                    conn.execute(
                        "INSERT INTO pending_readbacks (idempotency_key, ticket_id, created_at) "
                        "VALUES (?, ?, ?)",
                        (key, ticket_id, utc_now()),
                    )
                    if fault_hook:
                        fault_hook("before_commit")
        except WorkbenchError as error:
            if error.status == 409:
                self._record_conflict(
                    ticket_id, order_id, actor, error.code, error.message
                )
            raise

        if fault_hook and not previous:
            fault_hook("after_commit")
            fault_hook("before_readback")
        return self._read_receipt(
            key, request_hash, replayed=bool(previous), actor=actor
        )

    def lookup_receipt(
        self,
        ticket_id: str,
        proposal_id: str,
        *,
        idempotency_key: str,
        expected_params_hash: str | None = None,
    ) -> dict[str, Any]:
        """只查询或核对已提交的操作。未查到时不发起新交易。"""
        return self._read_receipt(
            idempotency_key.strip(),
            self._request_hash(ticket_id, proposal_id, expected_params_hash),
            replayed=True,
            actor="receipt_lookup",
        )

    def recover_pending(self, *, limit: int = 100) -> dict[str, int]:
        """恢复进程中断后未完成的核对。只读交易结果，不重新发起操作。"""
        if not 1 <= limit <= 1000:
            raise ValueError("每轮核对数量应在 1 至 1000 之间")
        with self.store.connect() as conn:
            pending = list(
                conn.execute(
                    "SELECT r.idempotency_key, r.request_hash FROM pending_readbacks p "
                    "JOIN idempotency_receipts r ON p.idempotency_key = r.idempotency_key "
                    "ORDER BY p.created_at LIMIT ?",
                    (limit,),
                )
            )
        verified = 0
        errors = 0
        for row in pending:
            try:
                self._read_receipt(
                    row["idempotency_key"],
                    row["request_hash"],
                    replayed=False,
                    actor="recovery",
                )
                verified += 1
            except WorkbenchError as error:
                if error.code != "READBACK_MISMATCH":
                    raise
                errors += 1
        return {"checked": len(pending), "verified": verified, "mismatches": errors}

    def _read_receipt(
        self, key: str, request_hash: str, *, replayed: bool, actor: str
    ) -> dict[str, Any]:
        """重启或并发重放也必须经过核对，已失败的回执不会变成成功。"""
        mismatch: list[str] = []
        with self.store.connect(write=True) as conn:
            conn.lock("receipt", key)
            row = conn.execute(
                "SELECT * FROM idempotency_receipts WHERE idempotency_key = ?", (key,)
            ).fetchone()
            if not row:
                raise WorkbenchError(
                    "OUTCOME_UNKNOWN", "尚未查到回执，须继续核对原操作", 409
                )
            if row["request_hash"] != request_hash:
                raise WorkbenchError("IDEMPOTENCY_CONFLICT", "请求与回执不一致", 409)
            result = json.loads(row["response_json"])
            tid, oid = result["ticket_id"], result["order_id"]
            if not row["verification_json"]:
                raise WorkbenchError(
                    "LEGACY_RECEIPT", "旧回执缺少核对信息，请人工核对原操作", 409
                )
            if not result.get("ok"):
                raise WorkbenchError(
                    "READBACK_MISMATCH", "此操作已进入人工核对，请勿再次提交", 500
                )
            if not result.get("readback_verified"):
                expected = json.loads(row["verification_json"])
                conn.lock("ticket", tid)
                conn.lock("order", oid)
                for sku in sorted(expected["movements"]):
                    conn.lock("sku", sku)
                mismatch = verify_effect(conn, expected)
                result["readback_verified"] = not mismatch
                result["ok"] = not mismatch
                conn.execute(
                    "UPDATE idempotency_receipts SET response_json = ? WHERE idempotency_key = ?",
                    (json.dumps(result), key),
                )
                conn.execute(
                    "DELETE FROM pending_readbacks WHERE idempotency_key = ?", (key,)
                )
                if mismatch:
                    conn.execute(
                        "UPDATE after_sales_tickets SET status = 'needs_reconciliation', owner = 'human', "
                        "revision = revision + 1, last_error = ?, updated_at = ? WHERE ticket_id = ?",
                        ("回读不一致：" + ", ".join(mismatch), utc_now(), tid),
                    )
                if mismatch:
                    publish(conn, tid, "本次操作仍需人工核对，请勿重复提交或付款。")
                else:
                    reply = receipt_reply(result)
                    if reply and result["ticket_status"] == "awaiting_payment":
                        hold = conn.execute(
                            "SELECT state, interrupted FROM exchange_holds WHERE proposal_id = ?",
                            (result["proposal_id"],),
                        ).fetchone()
                        if (
                            not hold
                            or hold["state"] != "reserved"
                            or hold["interrupted"]
                        ):
                            reply = None
                    if reply:
                        publish(conn, tid, reply.message)
                self._audit(
                    conn,
                    tid,
                    oid,
                    "readback_mismatch" if mismatch else "readback_verified",
                    "system",
                    {"mismatch": mismatch, "version": expected["version"]},
                )
            if replayed:
                self._audit(
                    conn,
                    tid,
                    oid,
                    "idempotent_replay",
                    actor,
                    {"idempotency_key": key, "proposal_id": result["proposal_id"]},
                )
        if mismatch:
            raise WorkbenchError(
                "READBACK_MISMATCH", "已提交但回读不一致，请先人工核对", 500
            )
        return {**result, "replayed": replayed}

    def _commit_operation(
        self,
        conn: Transaction,
        ticket: dict[str, Any],
        proposal_id: str,
        key: str,
        expected_params_hash: str | None,
        supervisor_approved: bool,
        actor: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """以最新事实核对原报价，对受影响的状态进行一次原子提交。"""
        tid, oid = ticket["ticket_id"], ticket["order_id"]
        proposal = conn.execute(
            "SELECT * FROM proposals WHERE proposal_id = ? AND ticket_id = ?",
            (proposal_id, tid),
        ).fetchone()
        if not proposal:
            raise WorkbenchError("PROPOSAL_NOT_FOUND", "待执行方案不存在", 404)
        if (
            proposal["status"] != "pending"
            or ticket["status"] != "proposed"
            or ticket["active_proposal_id"] != proposal_id
        ):
            raise WorkbenchError(
                "PROPOSAL_NOT_PENDING", "方案已失效或已处理，请刷新", 409
            )
        if ticket["owner"] == "human" and actor not in {"human", "supervisor"}:
            raise WorkbenchError("HUMAN_TAKEOVER", "已由人工接管，自动操作已暂停", 409)
        if (
            expected_params_hash is not None
            and expected_params_hash != proposal["params_hash"]
        ):
            raise WorkbenchError(
                "PROPOSAL_HASH_MISMATCH", "确认内容与待执行方案不一致", 409
            )
        if proposal["risk_level"] == "L2" and supervisor_approved is not True:
            raise WorkbenchError("SUPERVISOR_REQUIRED", "此方案需要主管复核", 403)
        order = self._load_order_snapshot(conn, oid)
        if order["version"] != proposal["expected_order_version"]:
            raise WorkbenchError(
                "ORDER_VERSION_CONFLICT", "订单状态已变更，需重新查询", 409
            )
        draft = DraftProposal.model_validate_json(proposal["params_json"])
        conn.lock("customer", order["customer_id"])
        skus = load_targets(conn, draft, lock=True)
        count = self._recent_ticket_count(conn, order["customer_id"])
        checked = evaluate_proposal(
            ticket_id=tid,
            order=order,
            order_items=order["items"],
            skus=skus,
            already_refunded_cents=order["refunded_cents"],
            recent_ticket_count=count,
            draft=draft,
            policy=self.policy,
        )
        if (
            checked.params_hash != proposal["params_hash"]
            or checked.refund_cents != proposal["computed_refund_cents"]
            or checked.charge_cents != proposal["computed_charge_cents"]
        ):
            raise WorkbenchError("QUOTE_CHANGED", "报价已变化，必须重新试算并确认", 409)
        if checked.risk_level == "L2" and supervisor_approved is not True:
            raise WorkbenchError("SUPERVISOR_REQUIRED", "当前状态需要主管复核", 403)
        before = order_digest(conn, oid)
        now = utc_now()
        new_status = order["status"]
        address = order["shipping_address"]
        pending = checked.charge_cents > 0
        movements = {}
        operation = f"execute:{proposal_id}"
        if draft.action == "modify_address" and draft.new_address:
            address = draft.new_address.model_dump()
        elif draft.action == "cancel_order":
            new_status = "cancelled"
        elif draft.action in {"return_refund", "exchange_items"}:
            if not pending:
                new_status = (
                    "exchanged"
                    if draft.action == "exchange_items"
                    else "return_requested"
                )
            for item in draft.items:
                change = conn.execute(
                    "UPDATE order_items SET returned_qty = returned_qty + ?, "
                    "held_qty = held_qty + ? WHERE id = ? AND order_id = ? "
                    "AND returned_qty + held_qty + ? <= qty",
                    (
                        0 if pending else item.qty,
                        item.qty if pending else 0,
                        item.order_item_id,
                        oid,
                        item.qty,
                    ),
                )
                if change.rowcount != 1:
                    raise WorkbenchError(
                        "ITEM_QTY_CONFLICT", "原商品已被其他申请占用", 409
                    )
            for sku_id, qty in stock_demand(draft).items():
                movements[sku_id] = move_stock(
                    conn, sku_id, -qty, operation, "reserve" if pending else "exchange"
                )
        version = order["version"] + 1
        updated = conn.execute(
            "UPDATE orders SET status = ?, shipping_address_json = ?, "
            "version = version + 1, updated_at = ? WHERE order_id = ? AND version = ?",
            (
                new_status,
                json.dumps(address, ensure_ascii=False),
                now,
                oid,
                order["version"],
            ),
        )
        if updated.rowcount != 1:
            raise WorkbenchError(
                "ORDER_VERSION_CONFLICT", "并发更新冲突，操作已回滚", 409
            )
        if checked.refund_cents + order["refunded_cents"] > order["paid_amount_cents"]:
            raise WorkbenchError("REFUND_LIMIT_EXCEEDED", "超过实付上限", 409)
        ledger_id = None
        deadline = None
        if pending or checked.refund_cents:
            ledger_id = f"LG-{uuid.uuid4().hex}"
            conn.execute(
                "INSERT INTO refund_ledger "
                "(ledger_id, order_id, ticket_id, proposal_id, kind, amount_cents, status, note, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ledger_id,
                    oid,
                    tid,
                    proposal_id,
                    "charge_diff" if pending else "refund",
                    checked.charge_cents if pending else checked.refund_cents,
                    "pending" if pending else "succeeded",
                    "预留库存，等待客户补差" if pending else draft.action,
                    now,
                ),
            )
        if pending:
            deadline = (
                datetime.now(timezone.utc) + timedelta(minutes=self.policy.hold_minutes)
            ).isoformat(timespec="milliseconds")
            conn.execute(
                "INSERT INTO exchange_holds (proposal_id, ticket_id, state, expires_at, updated_at) VALUES (?, ?, 'reserved', ?, ?)",
                (proposal_id, tid, deadline, now),
            )
        conn.execute(
            "UPDATE proposals SET status = ?, updated_at = ? WHERE proposal_id = ?",
            ("approved" if pending else "executed", now, proposal_id),
        )
        conn.execute(
            "UPDATE after_sales_tickets SET status = ?, revision = revision + 1, "
            "risk_level = ?, last_error = NULL, updated_at = ? WHERE ticket_id = ?",
            ("open" if pending else "resolved", checked.risk_level, now, tid),
        )
        summary = ("已预留，等待补款。" if pending else "模拟操作已提交。") + "。".join(
            checked.summary_lines
        )
        conn.execute(
            "INSERT INTO ticket_messages (ticket_id, role, content, created_at) "
            "VALUES (?, 'system', ?, ?)",
            (tid, summary, now),
        )
        result = {
            "ok": True,
            "replayed": False,
            "ticket_id": tid,
            "proposal_id": proposal_id,
            "order_id": oid,
            "action": draft.action,
            "risk_level": checked.risk_level,
            "new_order_status": new_status,
            "new_order_version": version,
            "ticket_status": "awaiting_payment" if pending else "resolved",
            "hold_expires_at": deadline,
            "refund_cents": checked.refund_cents,
            "charge_cents": checked.charge_cents,
            "refund_ledger_id": ledger_id if not pending else None,
            "charge_ledger_id": ledger_id if pending else None,
            "idempotency_key": key,
            "readback_verified": False,
            "params_hash": checked.params_hash,
        }
        self._audit(
            conn,
            tid,
            oid,
            "exchange_reserved" if pending else "proposal_executed",
            actor,
            {
                "proposal_id": proposal_id,
                "action": draft.action,
                "new_order_version": version,
                "idempotency_key": key,
            },
        )
        expected = record_change(conn, oid, version, operation, before, movements)
        return result, expected

    @staticmethod
    def run_self_stress_test(
        tmp_db_path: str, *, concurrency: int = 50, stock: int = 10
    ) -> dict[str, Any]:
        """保留原工作台与 CLI 的临时库压测入口。"""
        from .lab.stress import stress
        from .store import Store

        return stress(Store(tmp_db_path), concurrency=concurrency, stock=stock)

    @staticmethod
    def _load_order_snapshot(conn: Transaction, order_id: str) -> dict[str, Any]:
        order = row_dict(
            conn.execute(
                "SELECT * FROM orders WHERE order_id = ?", (order_id,)
            ).fetchone()
        )
        if order is None:
            raise WorkbenchError(
                "ORDER_NOT_FOUND", f"订单 {order_id} 不存在", status=404
            )
        order["shipping_address"] = json.loads(order.pop("shipping_address_json"))
        order["items"] = [
            dict(r)
            for r in conn.execute(
                "SELECT oi.*, sku.product_id, sku.available_qty AS current_stock "
                "FROM order_items oi "
                "JOIN inventory_skus sku ON sku.sku_id = oi.sku_id "
                "WHERE oi.order_id = ? ORDER BY oi.id",
                (order_id,),
            )
        ]
        refunded = conn.execute(
            "SELECT COALESCE(SUM(amount_cents), 0) AS value FROM refund_ledger "
            "WHERE order_id = ? AND kind = 'refund' AND status IN ('pending', 'succeeded')",
            (order_id,),
        ).fetchone()["value"]
        order["refunded_cents"] = refunded
        order["remaining_refundable_cents"] = max(
            0, order["paid_amount_cents"] - refunded
        )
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
        conn: Transaction,
        ticket_id: str | None,
        order_id: str | None,
        event_type: str,
        actor: str,
        payload: dict[str, Any],
    ) -> None:
        conn.execute(
            "INSERT INTO audit_events (ticket_id, order_id, event_type, actor, payload_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                ticket_id,
                order_id,
                event_type,
                actor,
                json.dumps(payload, ensure_ascii=False),
                utc_now(),
            ),
        )

    def _record_conflict(
        self, ticket_id: str, order_id: str | None, actor: str, code: str, message: str
    ) -> None:
        try:
            with self.store.connect(write=True) as conn:
                self._audit(
                    conn,
                    ticket_id,
                    order_id,
                    "execution_conflict",
                    actor,
                    {"code": code, "message": message},
                )
        except Exception:
            logging.getLogger(__name__).exception(
                "冲突审计写入失败，保留原业务错误 %s", code
            )
