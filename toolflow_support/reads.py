"""单轮模型可见的查询。只接收工单快照和已绑定订单的规格读取函数。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .models import WorkbenchError

Row = dict[str, Any]
VariantReader = Callable[[], list[Row]]


def public_conversation(messages: list[Row]) -> list[dict[str, str]]:
    """选择客户与公开客服消息。已有 SDK 宿主默认只提供公开消息。"""
    return [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m["role"] == "customer"
        or (m["role"] == "agent" and m.get("customer_visible", True))
    ]


class NoArguments(BaseModel):
    """当前订单和客户身份由宿主限定。"""

    model_config = ConfigDict(strict=True, extra="forbid")


class VariantQuery(NoArguments):
    """只能选择当前订单中的一条明细。"""

    order_item_id: int = Field(gt=0)


class FunctionCall(NoArguments):
    name: str = Field(min_length=1, max_length=64)
    arguments: str = Field(min_length=2, max_length=1024)


def _function(name: str, description: str, schema: type[BaseModel]) -> Row:
    """使用实际入参模型生成声明，避免协议与执行器漂移。"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": schema.model_json_schema(),
        },
    }


TOOLS = [
    _function(
        "get_order",
        "查当前订单状态、实购明细、单价和剩余数量。金额单位为分。",
        NoArguments,
    ),
    _function(
        "list_variants",
        "查指定已购明细的同款在售规格、价格（分）和库存快照。",
        VariantQuery,
    ),
    _function(
        "get_service_progress",
        "查询已退换件数、预留数、售后状态、退款累计与剩余上限（分）。上限不代表可退款承诺。",
        NoArguments,
    ),
]


class CaseReads:
    """对模型只开放此轮的只读投影，永远不持有写入接口。"""

    def __init__(self, detail: Row, variants: VariantReader) -> None:
        self._detail = detail
        self._variants = variants
        self._items = {item["id"]: item for item in detail["order"].get("items", [])}

    def invoke(self, call: FunctionCall) -> Row:
        """验证工具名与参数后按白名单返回字段，禁止动态方法分派。"""
        if call.name == "list_variants":
            args = VariantQuery.model_validate_json(call.arguments)
            item = self._items.get(args.order_item_id)
            if not item or not item.get("product_id"):
                raise WorkbenchError("TOOL_SCOPE", "只能查询本订单已购商品的规格", 502)
            return {
                "order_item_id": args.order_item_id,
                "variants": [
                    {
                        k: row[k]
                        for k in (
                            "sku_id",
                            "variant_label",
                            "unit_price_cents",
                            "available_qty",
                        )
                        if k in row
                    }
                    for row in self._variants()
                    if row.get("product_id") == item["product_id"]
                    and row.get("listed", 1)
                ],
            }
        NoArguments.model_validate_json(call.arguments)
        if call.name == "get_order":
            order = self._detail["order"]
            return {
                "status": order["status"],
                **{k: order[k] for k in ("paid_amount_cents",) if k in order},
                "items": [
                    {
                        "order_item_id": item["id"],
                        **{
                            k: item[k]
                            for k in (
                                "product_name",
                                "sku_id",
                                "variant_label",
                                "unit_price_cents",
                                "qty",
                            )
                            if k in item
                        },
                        "qty_remaining": item["qty"]
                        - item["returned_qty"]
                        - item.get("held_qty", 0),
                    }
                    for item in self._items.values()
                ],
            }
        if call.name == "get_service_progress":
            active = self._detail.get("active_proposal") or {}
            order = self._detail["order"]
            return {
                "status": self._detail["ticket"]["status"],
                **{
                    k: order[k]
                    for k in ("refunded_cents", "remaining_refundable_cents")
                    if k in order
                },
                "items": [
                    {
                        "order_item_id": item["id"],
                        "returned_qty": item["returned_qty"],
                        "held_qty": item.get("held_qty", 0),
                    }
                    for item in self._items.values()
                ],
                "proposal": {k: active[k] for k in ("action", "status") if k in active},
            }
        raise WorkbenchError("TOOL_DENIED", "模型请求了未开放的工具", 502)
