"""可嵌入的客服决策层。仅通过业务接口读写，不持有数据库或商城管理权限。"""

from __future__ import annotations

from typing import Any, Protocol

import httpx

from .drafter import DrafterConfig, draft_from_ticket
from .models import (
    Capabilities,
    CaseVersion,
    DraftProposal,
    ServiceReply,
    WorkbenchError,
)
from .replies import quote_reply, with_receipt_reply

Payload = dict[str, Any]


class SupportGateway(Protocol):
    """接入方提供的客服工具，版本校验与写入必须在业务侧原子完成。"""

    @property
    def capabilities(self) -> Capabilities: ...

    def get_ticket_detail(self, ticket_id: str) -> Payload: ...

    def available_variants(self, order_id: str) -> list[Payload]: ...

    def record_advice(self, context: CaseVersion, reply: ServiceReply) -> Payload: ...

    def save_proposal(
        self, ticket_id: str, draft: DraftProposal, *, actor: str
    ) -> Payload: ...

    def execute_proposal(
        self,
        ticket_id: str,
        proposal_id: str,
        *,
        idempotency_key: str,
        expected_params_hash: str,
        supervisor_approved: bool,
        actor: str,
    ) -> Payload: ...

    def lookup_receipt(
        self,
        ticket_id: str,
        proposal_id: str,
        *,
        idempotency_key: str,
        expected_params_hash: str,
    ) -> Payload: ...


def case_version(detail: Payload) -> CaseVersion:
    """捕获读取时的版本，不能在模型返回后重新绑定。"""
    return CaseVersion(
        ticket_id=detail["ticket"]["ticket_id"],
        revision=detail["ticket"]["revision"],
        order_version=detail["order"]["version"],
    )


class CustomerServiceAgent:
    """协调查询、建议、待批方案和一次显式授权的工具调用。

    Parameters
    ----------
    gateway : SupportGateway
        由宿主提供的业务适配器。缺少必要原子写保证时只允许咨询。
    config : DrafterConfig, optional
        省略时使用离线规则。启用模型需由宿主显式传入配置。
    """

    def __init__(
        self,
        gateway: SupportGateway,
        config: DrafterConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.gateway = gateway
        self.config = config or DrafterConfig()
        self.transport = transport

    def plan(
        self, ticket_id: str, *, expected_context: CaseVersion | None = None
    ) -> Payload:
        """分析最新对话。此入口永不提交交易。"""
        detail = self.gateway.get_ticket_detail(ticket_id)
        ticket = detail["ticket"]
        context = case_version(detail)
        if context.ticket_id != ticket_id or (
            "order_id" in detail["order"]
            and detail["order"]["order_id"] != ticket["order_id"]
        ):
            raise WorkbenchError(
                "GATEWAY_MISMATCH", "业务接口返回了其他工单或订单", 502
            )
        if expected_context is not None and context != expected_context:
            raise WorkbenchError("STALE_CONTEXT", "对话已更新，请查看最新进度", 409)
        if ticket.get("customer_id") != detail["order"].get("customer_id"):
            raise WorkbenchError("GATEWAY_MISMATCH", "工单和订单归属不一致", 502)
        if ticket["owner"] != "agent":
            raise WorkbenchError("HUMAN_TAKEOVER", "人工已接管，请先交还客服助手", 409)
        if ticket["status"] not in {"open", "proposed"}:
            raise WorkbenchError("CASE_PAUSED", "请先核对当前处理进度", 409)
        tools_used: list[str] = []
        decision = draft_from_ticket(
            detail,
            lambda: self.gateway.available_variants(ticket["order_id"]),
            config=self.config,
            transport=self.transport,
            tools_used=tools_used,
        )
        if not self.gateway.capabilities.conditional_write:
            suggestion = (
                decision
                if isinstance(decision, ServiceReply)
                else ServiceReply(
                    action="handoff", message="业务接口未提供版本校验，请由人工处理。"
                )
            ).model_dump()
            return {
                **detail,
                "advice": suggestion,
                "reply": suggestion,
                "tools_used": tools_used,
            }
        if isinstance(decision, ServiceReply):
            result = self.gateway.record_advice(context, decision)
        else:
            try:
                result = self.gateway.save_proposal(
                    ticket_id, decision, actor=decision.source
                )
            except WorkbenchError as error:
                if error.code not in {"OUT_OF_STOCK", "SKU_UNLISTED", "SKU_NOT_FOUND"}:
                    raise
                result = self._offer_alternatives(detail, decision)
        saved = result["ticket"]
        if (
            saved["ticket_id"] != ticket_id
            or saved["order_id"] != ticket["order_id"]
            or saved["revision"] != context.revision + 1
            or result["order"]["version"] != context.order_version
        ):
            raise WorkbenchError(
                "STALE_CONTEXT", "对话或订单已变化，请刷新当前状态", 409
            )
        proposal = result.get("active_proposal")
        reply = result.get("advice")
        if proposal and saved["status"] == "proposed":
            reply = quote_reply(proposal).model_dump()
        return {**result, "reply": reply, "tools_used": tools_used}

    def _offer_alternatives(self, detail: Payload, draft: DraftProposal) -> Payload:
        """重新查询可行的同款规格，保留选择权，绝不自动替换客户的目标。"""
        variants = self.gateway.available_variants(detail["ticket"]["order_id"])
        lines = {item["id"]: item for item in detail["order"]["items"]}
        offers = []
        for change in draft.items:
            item = lines.get(change.order_item_id)
            if not item:
                continue
            choices = [
                v["variant_label"]
                for v in variants
                if item.get("product_id")
                and v.get("product_id") == item["product_id"]
                and v["sku_id"] not in (item["sku_id"], change.new_sku_id)
                and v["available_qty"] >= change.qty
                and v.get("listed", 1)
            ]
            if choices:
                offers.append(f"{item['product_name']}可选{'、'.join(choices)}")
        text = "原规格当前无法换入，未更换任何商品。"
        if offers:
            text += "。".join(offers)[:350] + "。请确认是否改选，差价将重新核算。"
        else:
            text += "请确认是否等待补货或转人工。"
        return self.gateway.record_advice(
            case_version(detail), ServiceReply(action="clarify", message=text)
        )

    def execute(
        self,
        ticket_id: str,
        proposal_id: str,
        *,
        idempotency_key: str,
        expected_params_hash: str,
        supervisor_approved: bool = False,
        actor: str = "agent",
    ) -> Payload:
        """执行给定的确认内容，超时只查原流水，冲突最多重规划一次。"""
        caps = self.gateway.capabilities
        if not (
            caps.conditional_write and caps.idempotent_execution and caps.receipt_lookup
        ):
            raise WorkbenchError(
                "MANUAL_REQUIRED", "当前接入方缺少安全执行保证，请转人工", 409
            )
        key = idempotency_key.strip()
        fingerprint = expected_params_hash.strip()
        if not key or not fingerprint or type(supervisor_approved) is not bool:
            raise WorkbenchError("MISSING_CONFIRMATION", "需要明确的方案确认和操作键")
        try:
            result = self.gateway.execute_proposal(
                ticket_id,
                proposal_id,
                idempotency_key=key,
                expected_params_hash=fingerprint,
                supervisor_approved=supervisor_approved,
                actor=actor,
            )
            if self._matches(result, ticket_id, proposal_id, key, fingerprint):
                return with_receipt_reply(result)
        except (TimeoutError, ConnectionError, httpx.TransportError):
            # 网络中断和缺失核对证据都只能查询原操作。
            return self.lookup_receipt(
                ticket_id,
                proposal_id,
                idempotency_key=key,
                expected_params_hash=fingerprint,
            )
        except WorkbenchError as error:
            if error.code == "OUTCOME_UNKNOWN":
                return self.lookup_receipt(
                    ticket_id,
                    proposal_id,
                    idempotency_key=key,
                    expected_params_hash=fingerprint,
                )
            if error.code in {
                "QUOTE_CHANGED",
                "OUT_OF_STOCK",
                "SKU_UNLISTED",
                "ORDER_VERSION_CONFLICT",
                "SUPERVISOR_REQUIRED",
            }:
                self._recover_conflict(ticket_id, proposal_id, error.code)
            raise

        return self.lookup_receipt(
            ticket_id,
            proposal_id,
            idempotency_key=key,
            expected_params_hash=fingerprint,
        )

    @staticmethod
    def _matches(
        result: Payload, ticket_id: str, proposal_id: str, key: str, fingerprint: str
    ) -> bool:
        """验证接口回执属于此次确认，防止跨工单误报成功。"""
        return (
            isinstance(result, dict)
            and result.get("ok") is True
            and result.get("readback_verified") is True
            and result.get("ticket_id") == ticket_id
            and result.get("proposal_id") == proposal_id
            and result.get("idempotency_key") == key
            and result.get("params_hash") == fingerprint
        )

    def lookup_receipt(
        self,
        ticket_id: str,
        proposal_id: str,
        *,
        idempotency_key: str,
        expected_params_hash: str,
    ) -> Payload:
        """查询原操作。回执不可用或与确认内容不符时保留未知状态。"""
        if not self.gateway.capabilities.receipt_lookup:
            raise WorkbenchError("MANUAL_REQUIRED", "接入方缺少回执查询能力", 409)
        key = idempotency_key.strip()
        fingerprint = expected_params_hash.strip()
        if not key or not fingerprint:
            raise WorkbenchError("MISSING_CONFIRMATION", "缺少原操作键或方案指纹")
        try:
            result = self.gateway.lookup_receipt(
                ticket_id,
                proposal_id,
                idempotency_key=key,
                expected_params_hash=fingerprint,
            )
        except (TimeoutError, ConnectionError, httpx.TransportError) as error:
            raise WorkbenchError(
                "OUTCOME_UNKNOWN", "交易结果仍未知，请按原操作键核对，勿重复提交", 409
            ) from error
        if not self._matches(result, ticket_id, proposal_id, key, fingerprint):
            raise WorkbenchError(
                "OUTCOME_UNKNOWN", "回执未验证或与确认不符，请人工核对", 409
            )
        return with_receipt_reply(result)

    def _recover_conflict(self, ticket_id: str, proposal_id: str, code: str) -> None:
        """只处理仍属当前对话的原提案，已接管或已改口时不覆盖新工作。"""
        current = self.gateway.get_ticket_detail(ticket_id)
        ticket = current["ticket"]
        active = current.get("active_proposal")
        if (
            not active
            or active["proposal_id"] != proposal_id
            or ticket["owner"] != "agent"
            or ticket["status"] != "proposed"
        ):
            return
        if code == "SUPERVISOR_REQUIRED" and active["risk_level"] == "L2":
            return
        context = case_version(current)
        if (
            code == "ORDER_VERSION_CONFLICT"
            or context.order_version != active["expected_order_version"]
        ):
            self.gateway.record_advice(
                context,
                ServiceReply(
                    action="handoff",
                    message="订单已变化，未执行旧方案。请核对发货和售后记录。",
                ),
            )
            return
        draft = DraftProposal.model_validate(
            {
                **active["params"],
                "based_on": context,
                "source": active["source"],
                "evidence_quote": active["evidence_quote"],
            }
        )
        if code in {"OUT_OF_STOCK", "SKU_UNLISTED"}:
            self._offer_alternatives(current, draft)
        else:
            self.gateway.save_proposal(ticket_id, draft, actor="requote")
