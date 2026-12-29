"""将商家已经核定的报价和回执转换为客户可读的消息。"""

from __future__ import annotations

from typing import Any

from .models import ServiceReply

Record = dict[str, Any]
_ACTIONS = {
    "cancel_order": "取消订单",
    "modify_address": "修改收货地址",
    "exchange_items": "换货",
    "return_refund": "退货退款",
}


def _money(cents: int) -> str:
    """按整数分格式化人民币，保留两位小数。"""
    return f"¥{cents // 100}.{cents % 100:02d}"


def quote_reply(proposal: Record) -> ServiceReply:
    """只依据商家核价后的待批方案组织回复。"""
    action = proposal["action"]
    scope = _ACTIONS[action]
    if action == "return_refund" and proposal.get("params", {}).get("refund_only"):
        scope = "仅退款"
    summary = proposal.get("customer_summary")
    charge = proposal.get("computed_charge_cents")
    refund = proposal.get("computed_refund_cents")
    text = f"已准备{scope}方案。"
    if summary:
        text += f"{summary}。"
    if type(charge) is int and charge > 0:
        text += f"按当前报价需补款 {_money(charge)}。"
    elif type(refund) is int and refund > 0:
        text += f"预计可退 {_money(refund)}。"
    elif action == "exchange_items" and charge == refund == 0:
        text += "按当前报价无需补差。"
    text += "方案待客服确认，尚未执行。"
    if action == "exchange_items":
        text += "库存和差价以执行时复核为准。"
    return ServiceReply(action="answer", message=text)


def receipt_reply(result: Record) -> ServiceReply | None:
    """回执描述原操作，不将过往预留误报为当前应付账单。"""
    if result.get("ok") is not True or result.get("readback_verified") is not True:
        return None
    action = result.get("action")
    if action not in _ACTIONS:
        return None
    charge = result.get("charge_cents")
    refund = result.get("refund_cents")
    if result.get("ticket_status") == "awaiting_payment":
        if action != "exchange_items" or type(charge) is not int or charge <= 0:
            return None
        if result.get("replayed"):
            text = f"原操作为换货预留，当时待补款 {_money(charge)}。请查看最新进度，勿重复付款。"
        else:
            text = f"已预留换货商品，待补款 {_money(charge)}。补款确认后再完成换货。"
    elif result.get("ticket_status") == "resolved":
        text = {
            "cancel_order": "订单已取消。",
            "modify_address": "收货地址已更新。",
            "exchange_items": "换货已完成。",
            "return_refund": "退货退款申请已处理。",
        }[action]
        if type(refund) is int and refund > 0:
            text += f"已记录退款 {_money(refund)}，到账情况请以支付渠道为准。"
    else:
        return None
    return ServiceReply(action="answer", message=text)


def with_receipt_reply(result: Record) -> Record:
    """保留旧版精简回执兼容性，未能确认业务含义时省略文案。"""
    reply = receipt_reply(result)
    return {**result, "reply": reply.model_dump()} if reply else result
