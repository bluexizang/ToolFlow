"""领域模型、错误契约与配置定义。金额统一使用整数“分”。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ActionType = Literal[
    "cancel_order",
    "modify_address",
    "return_refund",
    "exchange_items",
]
OrderStatus = Literal[
    "pending_shipment",
    "shipped",
    "delivered",
    "cancelled",
    "return_requested",
    "exchanged",
]
TicketStatus = Literal[
    "open",
    "proposed",
    "resolved",
    "rejected",
    "needs_reconciliation",
]
RiskLevel = Literal["L0", "L1", "L2"]
ProposalStatus = Literal[
    "pending",
    "approved",
    "rejected",
    "superseded",
    "executed",
    "failed",
]
LedgerStatus = Literal["pending", "succeeded", "failed", "reversed"]


class WorkbenchError(Exception):
    """带结构化错误码与 HTTP 状态映射的业务/并发异常。"""

    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "error": self.message}


class Address(BaseModel):
    """收货地址快照。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    recipient: str = Field(min_length=1, max_length=64)
    phone: str = Field(min_length=5, max_length=32)
    province: str = Field(min_length=1, max_length=64)
    city: str = Field(min_length=1, max_length=64)
    detail: str = Field(min_length=1, max_length=256)

    def one_line(self) -> str:
        return f"{self.province}{self.city}{self.detail}（{self.recipient} {self.phone}）"


class ProposalItem(BaseModel):
    """单条售后变更明细：退货数量或换货映射。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    order_item_id: int = Field(gt=0)
    qty: int = Field(gt=0, le=100)
    new_sku_id: str | None = Field(default=None, max_length=64)

    @field_validator("new_sku_id")
    @classmethod
    def _empty_to_none(cls, value: str | None) -> str | None:
        return value or None


class DraftProposal(BaseModel):
    """可由人工或 LLM 生成的处置草案；不含任何信任金额字段。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: ActionType
    items: list[ProposalItem] = Field(default_factory=list)
    new_address: Address | None = None
    refund_only: bool = False
    reason: str = Field(default="", max_length=300)
    evidence_quote: str = Field(default="", max_length=400)
    source: Literal["manual", "llm", "heuristic_fallback"] = "manual"


class PolicyConfig(BaseModel):
    """风险分级与售后风控阈值，全部金额单位为分。"""

    model_config = ConfigDict(extra="forbid")

    l0_max_cancel_cents: int = Field(default=30_000, ge=0)
    l2_min_refund_cents: int = Field(default=50_000, ge=0)
    low_stock_threshold: int = Field(default=2, ge=0)
    frequent_ticket_limit: int = Field(default=3, ge=1)
    auto_execute_l0: bool = False
