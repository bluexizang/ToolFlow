"""显式离线模式的演示规则，在线对话不会经过这些分支。"""

from __future__ import annotations

import re
from typing import Any

from .models import DraftProposal, ProposalItem, ServiceReply


def offline_decision(
    detail: dict[str, Any], skus: list[dict[str, Any]], latest: str
) -> DraftProposal | ServiceReply:
    """使用有限规则演示本地流程。"""
    return _non_transactional_reply(
        latest, detail["order"]["status"]
    ) or _heuristic_draft(detail, skus)


def _non_transactional_reply(latest: str, status: str) -> ServiceReply | None:
    """处理明确撤回、物流咨询。混合诉求交给后续判断。"""
    if re.search(
        r"别取消|不要取消|不取消|不用取消|照常发货|取消刚才|撤回申请|先别操作|先不要操作|先等等",
        latest,
    ):
        return ServiceReply(action="withdraw", message="已暂停本次申请。未变更订单。")
    if re.search(
        r"不(?:退|换)(?:货|款)?了|先不[退换]|不用[退换]了", latest
    ) and not re.search(r"(?:只|还要|改为|改成|帮我|另外).*(?:换|退)", latest):
        return ServiceReply(
            action="withdraw", message="已暂停处置，请确认是否还有其他需求。"
        )
    if re.search(
        r"什么时候发|何时发|几时发|发货时间|查.*物流|到哪了|发了吗|催发货|订单状态|发货了吗",
        latest,
    ):
        states = {
            "pending_shipment": "待发货",
            "shipped": "已发货",
            "delivered": "已签收",
            "cancelled": "已取消",
            "exchanged": "已换货",
            "return_requested": "退货处理中",
        }
        return ServiceReply(
            action="answer",
            message=(
                f"订单状态为{states.get(status, status)}。具体时间需查询仓库或物流，未对订单做变更。"
            ),
        )
    if re.search(
        r"退换货?|怎么[退换]|如何[退换]|条件|政策|规则|手续费|能否|可以[退换]|支持[退换]",
        latest,
    ):
        return ServiceReply(
            action="clarify",
            message="您是想了解办理条件，还是现在申请售后？请确认商品和数量。",
        )
    if re.search(
        r"如果|假如|到时候|万一|否则|要是|不需要取消|不用[退换]|不想取消|别[退换]",
        latest,
    ):
        return ServiceReply(
            action="clarify", message="请确认您的最新要求，暂不变更订单。"
        )
    if re.search(r"吗|么|[？?]", latest) and not re.search(r"帮我|麻烦|请给我", latest):
        return ServiceReply(
            action="clarify", message="请确认您是想了解情况，还是现在申请办理。"
        )
    return None


def _heuristic_draft(
    detail: dict[str, Any], skus: list[dict[str, Any]]
) -> DraftProposal | ServiceReply:
    """只在商品范围、数量和目标规格明确时给出离线候选。"""
    order = detail["order"]
    latest = next(
        m["content"] for m in reversed(detail["messages"]) if m["role"] == "customer"
    )
    clarify = ServiceReply(
        action="clarify", message="请确认要办理的操作、具体商品和数量。"
    )
    common = {"source": "heuristic_fallback", "evidence_quote": latest[:400]}
    if order["status"] == "pending_shipment":
        if re.search(r"地址|改寄|电话|收件人", latest):
            return ServiceReply(
                action="handoff", message="修改地址需要人工核对收件人、电话和完整地址。"
            )
        if re.search(
            r"(?:申请|帮我|我要|请|直接|现在|麻烦)?取消(?:订单|这单|全额|一下|吧|了|[。，！!]|$)",
            latest,
        ):
            if re.search(
                r"如果|假如|能否|能不能|可不可以|怎么|如何|[吗么？?]|不想取消|别.*取",
                latest,
            ):
                return ServiceReply(
                    action="clarify", message="请确认您是否要取消这笔待发货订单。"
                )
            return DraftProposal(
                action="cancel_order", reason="客户明确申请取消未发货订单", **common
            )
        return clarify

    if order["status"] not in {"delivered", "return_requested", "exchanged"}:
        return ServiceReply(
            action="handoff", message="请先核实订单状态及可办理的售后范围。"
        )
    entries = [
        item
        for item in order["items"]
        if item["qty"] - item["returned_qty"] - item.get("held_qty", 0) > 0
    ]
    if not entries:
        return ServiceReply(
            action="wait", message="当前没有可申请的商品，请核对已有的退换记录。"
        )
    # 一条消息里有多个分句时，否定句中的商品不能成为默认选择。
    clauses = re.split(r"[，,。；;！!]", latest)
    affirm = [
        c
        for c in clauses
        if c and not re.search(r"不换|不退了|先别|保留|留着|取消换", c)
    ]
    text = "，".join(affirm)
    exchange = bool(re.search(r"换", text))
    returning = bool(re.search(r"退款|退货|退一|退掉|申请退|我要退|帮我退", text))
    if exchange == returning or re.search(
        r"如果|假如|怎么|如何|我想问|取消换货|不想换|不想退|不要退|不要换|不退款|取消退款|撤销",
        latest,
    ):
        return clarify
    picked = [i for i in entries if i["product_name"].split()[0] in text]
    if not picked and len(entries) == 1 and len(order["items"]) == 1:
        picked = entries
    if len(picked) != 1:
        return ServiceReply(
            action="clarify", message="请确认是哪一件商品，需要退换几件？"
        )
    item = picked[0]
    remaining = item["qty"] - item["returned_qty"] - item.get("held_qty", 0)
    quantity = re.search(
        r"(?:退|换|另外|其中|只)\s*([一二两三四五六七八九]|\d+)\s*(?:件|把|个|台)", text
    )
    qty = 1
    if quantity:
        value = quantity.group(1)
        qty = (
            int(value)
            if value.isdigit() and len(value) <= 3
            else {
                "一": 1,
                "二": 2,
                "两": 2,
                "三": 3,
                "四": 4,
                "五": 5,
                "六": 6,
                "七": 7,
                "八": 8,
                "九": 9,
            }.get(value, 0)
        )
    elif remaining > 1:
        return ServiceReply(
            action="clarify",
            message=f"该商品可办理 {remaining} 件，请确认需要办理几件。",
        )
    if qty < 1 or qty > min(100, remaining):
        return clarify
    target_id = None
    if exchange:
        candidates = [
            s
            for s in skus
            if item.get("product_id")
            and s.get("product_id") == item["product_id"]
            and s["sku_id"] != item["sku_id"]
            and s.get("listed", 1)
        ]
        compact = re.sub(r"\s+", "", text)
        choices = [
            s
            for s in candidates
            if s["sku_id"] in text or re.sub(r"\s+", "", s["variant_label"]) in compact
        ]
        if not choices:
            choices = [
                s
                for s in candidates
                if any(
                    len(part) >= 2 and part in text
                    for part in s["variant_label"].split()
                )
            ]
        if len(choices) != 1:
            options = "、".join(
                s["variant_label"] for s in candidates if s["available_qty"] >= qty
            )
            return ServiceReply(
                action="clarify",
                message=(
                    f"请确认目标规格。可选规格有{options[:300]}。"
                    if options
                    else "暂时没有可换的同款规格，可以等待补货或联系人工客服。"
                ),
            )
        target_id = choices[0]["sku_id"]
    return DraftProposal(
        action="exchange_items" if exchange else "return_refund",
        items=[ProposalItem(order_item_id=item["id"], qty=qty, new_sku_id=target_id)],
        refund_only=not exchange and bool(re.search(r"仅退款|不退货|不用寄回", latest)),
        reason="根据客户最新明确要求生成，等待核对",
        **common,
    )
