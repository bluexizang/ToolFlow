"""模拟宿主的最小客服 HTTP 合约。这里直接调用业务引擎，不递归调用助手。"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from toolflow_support.reads import public_conversation

from .engine import AfterSalesEngine
from .models import CaseVersion, DraftProposal, ServiceReply, WorkbenchError

Record = dict[str, Any]
Identifier = Annotated[str, Field(min_length=1, max_length=128)]


class Request(BaseModel):
    """拒绝隐式转换和未声明的参数。"""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class TicketRequest(Request):
    ticket_id: Identifier


class VariantRequest(Request):
    order_id: Identifier


class AdviceRequest(Request):
    context: CaseVersion
    reply: ServiceReply


class ProposalRequest(TicketRequest):
    draft: DraftProposal
    actor: Literal["llm", "heuristic_fallback", "requote"]


class ReceiptRequest(TicketRequest):
    proposal_id: Identifier
    expected_params_hash: Identifier
    idempotency_key: str = Field(min_length=1, max_length=200)


class ConfirmationRequest(ReceiptRequest):
    supervisor_approved: bool
    actor: Literal["agent", "human", "supervisor"]


def _case(detail: Record) -> Record:
    """提供助手必需的上下文，排除收货地址、其他工单的账本和内部审计。"""
    order = detail["order"]
    ticket = detail["ticket"]
    if ticket["customer_id"] != order["customer_id"]:
        raise WorkbenchError("GATEWAY_MISMATCH", "订单归属不一致", 409)
    return {
        "ticket": {
            k: ticket[k]
            for k in ("ticket_id", "revision", "owner", "status", "order_id")
        },
        "order": {
            k: order[k]
            for k in (
                "order_id",
                "status",
                "version",
                "items",
                "paid_amount_cents",
                "refunded_cents",
                "remaining_refundable_cents",
            )
        },
        "messages": public_conversation(detail["messages"]),
        "advice": detail.get("advice"),
        "active_proposal": detail.get("active_proposal"),
    }


def serve_tool(engine: AfterSalesEngine, operation: str, data: Record) -> Record:
    """演示六个工具。真实宿主应从已登录身份校验客户、操作人和审批权限。"""
    if operation == "case":
        ticket = TicketRequest.model_validate(data)
        return _case(engine.get_ticket_detail(ticket.ticket_id))
    if operation == "variants":
        variants = VariantRequest.model_validate(data)
        return {"variants": engine.available_variants(variants.order_id)}
    if operation == "advice":
        advice = AdviceRequest.model_validate(data)
        return _case(engine.record_advice(advice.context, advice.reply))
    if operation == "propose":
        proposal = ProposalRequest.model_validate(data)
        draft = proposal.draft
        if draft.based_on is None or (
            proposal.actor != "requote" and proposal.actor != draft.source
        ):
            raise WorkbenchError("MISSING_CONTEXT", "缺少版本或来源不符", 409)
        return _case(
            engine.save_proposal(proposal.ticket_id, draft, actor=proposal.actor)
        )
    if operation == "execute":
        confirmation = ConfirmationRequest.model_validate(data)
        return engine.execute_proposal(**confirmation.model_dump())
    if operation == "receipt":
        receipt = ReceiptRequest.model_validate(data)
        return engine.lookup_receipt(**receipt.model_dump())
    raise WorkbenchError("NOT_FOUND", "未知的客服工具", 404)
