"""模拟宿主的登录上下文、客户视图及对外可见消息。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from toolflow_support.reads import public_conversation

from .models import DraftProposal, WorkbenchError
from .store import Transaction, utc_now

Record = dict[str, Any]


@dataclass(frozen=True)
class CustomerScope:
    """宿主签发的登录范围，不接受客户或模型传入的身份字段。"""

    ticket_id: str
    order_id: str
    customer_id: str

    @classmethod
    def from_case(cls, detail: Record) -> CustomerScope:
        """仅供本机坐席为已选演示工单创建模拟会话。"""
        ticket = detail["ticket"]
        scope = cls(ticket["ticket_id"], ticket["order_id"], ticket["customer_id"])
        scope.check(ticket, detail["order"])
        return scope

    def check(self, ticket: Record, order: Record) -> None:
        """同时检查工单、订单和两侧客户归属。"""
        if not (
            ticket["ticket_id"] == self.ticket_id
            and ticket["order_id"] == order["order_id"] == self.order_id
            and ticket["customer_id"] == order["customer_id"] == self.customer_id
        ):
            raise WorkbenchError("CUSTOMER_SCOPE", "会话与订单归属不符", 403)

    def view(self, detail: Record) -> Record:
        """客户仅看到自己的商品、公开对话和处理进度。"""
        ticket = detail["ticket"]
        order = detail["order"]
        self.check(ticket, order)
        status = ticket["status"]
        if detail.get("verifying"):
            status = "verifying"
        elif ticket["owner"] == "human" and status not in {
            "resolved",
            "needs_reconciliation",
            "rejected",
        }:
            status = "human"
        proposal = detail.get("active_proposal")
        settlement = None
        if status == "proposed" and (
            not proposal
            or not proposal["customer_notified"]
            or proposal["expected_order_version"] != order["version"]
        ):
            status = "open"
        if proposal and status in {"proposed", "awaiting_payment"}:
            settlement = {
                "charge_cents": proposal["computed_charge_cents"],
                "refund_cents": proposal["computed_refund_cents"],
            }
        return {
            "order_id": self.order_id,
            "status": status,
            "items": [
                {key: item[key] for key in ("product_name", "variant_label", "qty")}
                for item in order["items"]
            ],
            "messages": public_conversation(detail["messages"]),
            "settlement": settlement,
        }


def describe_items(
    draft: DraftProposal, items: list[Record], skus: dict[str, Record]
) -> str | None:
    """从商家刚刚核验的商品快照生成明细，不拼接模型原因或客户地址。"""
    if draft.action not in {"exchange_items", "return_refund"}:
        return None
    lines = {item["id"]: item for item in items}
    parts = []
    for entry in draft.items:
        item = lines[entry.order_item_id]
        label = f"{item['product_name']}（{item['variant_label']}）×{entry.qty}"
        if entry.new_sku_id:
            label += f" 换成{skus[entry.new_sku_id]['variant_label']}"
        parts.append(label)
    labels = "、".join(parts)
    return labels if len(labels) <= 300 else f"共 {len(parts)} 项商品"


def publish(conn: Transaction, ticket_id: str, text: str) -> None:
    """在原业务事务内写一条可见回复，不触发客户改口逻辑。"""
    conn.execute(
        "INSERT INTO ticket_messages (ticket_id, role, content, created_at, customer_visible) "
        "VALUES (?, 'agent', ?, ?, 1)",
        (ticket_id, text, utc_now()),
    )
