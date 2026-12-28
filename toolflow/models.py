"""模拟业务所需的配置、商品、订单及支付事件模型。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from toolflow_support.models import ActionType as ActionType
from toolflow_support.models import Address as Address
from toolflow_support.models import Capabilities as Capabilities
from toolflow_support.models import CaseVersion as CaseVersion
from toolflow_support.models import DraftProposal as DraftProposal
from toolflow_support.models import ProposalItem as ProposalItem
from toolflow_support.models import ServiceReply as ServiceReply
from toolflow_support.models import WorkbenchError as WorkbenchError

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
    "awaiting_payment",
    "verifying",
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


class PolicyConfig(BaseModel):
    """风险分级与售后风控阈值，全部金额单位为分。"""

    model_config = ConfigDict(extra="forbid")

    l0_max_cancel_cents: int = Field(default=30_000, ge=0)
    l2_min_refund_cents: int = Field(default=50_000, ge=0)
    low_stock_threshold: int = Field(default=2, ge=0)
    frequency_days: int = Field(default=30, ge=1, le=3650)
    frequent_ticket_limit: int = Field(default=3, ge=1)
    auto_execute_l0: bool = False
    hold_minutes: int = Field(default=15, ge=1, le=1440)


class NewSku(BaseModel):
    """向模拟库添加一种商品规格。"""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    sku_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    product_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    product_name: str = Field(min_length=1, max_length=120)
    variant_label: str = Field(min_length=1, max_length=120)
    unit_price_cents: int = Field(ge=0, le=100_000_000)
    available_qty: int = Field(ge=0, le=1_000_000)


class CatalogChange(BaseModel):
    """模拟商城独占的管理命令，库存由增量流水驱动。"""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    event_id: str = Field(min_length=1, max_length=128)
    expected_version: int = Field(gt=0)
    unit_price_cents: int | None = Field(default=None, ge=0, le=100_000_000)
    listed: bool | None = None
    stock_delta: int = Field(default=0, ge=-1_000_000, le=1_000_000)


class SampleCase(BaseModel):
    """用某个已保存规格构造一张历史订单和对应售后工单。"""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    event_id: str = Field(min_length=1, max_length=128)
    sku_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    expected_version: int = Field(gt=0)
    qty: int = Field(ge=1, le=100)
    order_status: Literal["pending_shipment", "delivered"]
    customer_message: str = Field(min_length=1, max_length=8000)


class PaymentEvent(BaseModel):
    """模拟渠道的支付或到期通知。"""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    event_id: str = Field(min_length=1, max_length=128)
    proposal_id: str = Field(min_length=1, max_length=64)
    kind: Literal["paid", "expired"]
    amount_cents: int = Field(ge=0, le=2_000_000_000)
