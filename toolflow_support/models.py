"""领域模型、错误契约与配置定义。金额统一使用整数“分”。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ActionType = Literal[
    "cancel_order",
    "modify_address",
    "return_refund",
    "exchange_items",
]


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

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    recipient: str = Field(min_length=1, max_length=64)
    phone: str = Field(min_length=5, max_length=32)
    province: str = Field(min_length=1, max_length=64)
    city: str = Field(min_length=1, max_length=64)
    detail: str = Field(min_length=1, max_length=256)

    def one_line(self) -> str:
        return (
            f"{self.province}{self.city}{self.detail}（{self.recipient} {self.phone}）"
        )


class ProposalItem(BaseModel):
    """单条售后变更明细：退货数量或换货映射。"""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    order_item_id: int = Field(gt=0)
    qty: int = Field(gt=0, le=100)
    new_sku_id: str | None = Field(default=None, max_length=64)

    @field_validator("new_sku_id")
    @classmethod
    def _empty_to_none(cls, value: str | None) -> str | None:
        return value or None


@dataclass(frozen=True)
class Capabilities:
    """适配器必须显式声明能在业务侧兑现的保证。"""

    conditional_write: bool = False
    idempotent_execution: bool = False
    receipt_lookup: bool = False

    def __post_init__(self) -> None:
        flags = (self.conditional_write, self.idempotent_execution, self.receipt_lookup)
        if any(type(flag) is not bool for flag in flags):
            raise TypeError("接入能力必须显式使用布尔值")


class CaseVersion(BaseModel):
    """读取案件时记录的三个标识，防止旧请求附着到新会话。"""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    ticket_id: str
    revision: int = Field(gt=0)
    order_version: int = Field(gt=0)


class ServiceReply(BaseModel):
    """无需提交交易的客服回复建议，只展示在工作台。"""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    action: Literal["answer", "clarify", "withdraw", "handoff", "wait"]
    message: str = Field(min_length=1, max_length=500)
    source: Literal["llm", "heuristic_fallback", "system"] = "system"


class DraftProposal(BaseModel):
    """可由人工或 LLM 生成的处置草案；不含任何信任金额字段。"""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    based_on: CaseVersion | None = None
    action: ActionType
    items: list[ProposalItem] = Field(default_factory=list, max_length=100)
    new_address: Address | None = None
    refund_only: bool = False
    reason: str = Field(default="", max_length=300)
    evidence_quote: str = Field(default="", max_length=400)
    source: Literal["manual", "llm", "heuristic_fallback"] = "manual"

    @model_validator(mode="after")
    def validate_scope(self) -> DraftProposal:
        """限制动作的参数范围，避免隐藏字段被默默忽略。"""
        if self.items and self.action in {"cancel_order", "modify_address"}:
            raise ValueError("整单操作不能附带商品明细")
        if self.new_address is not None and self.action != "modify_address":
            raise ValueError("只有改址操作可以携带收货地址")
        if self.refund_only and self.action != "return_refund":
            raise ValueError("只有退货退款可以标记仅退款")
        if self.action != "exchange_items" and any(i.new_sku_id for i in self.items):
            raise ValueError("只有换货操作可以指定新规格")
        return self
