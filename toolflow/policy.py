"""纯函数策略与精算引擎：确定性金额计算（整数分）、风险分级与提案指纹。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from .models import DraftProposal, PolicyConfig, WorkbenchError


@dataclass(frozen=True)
class Evaluation:
    """对一份草案进行规则校验与金额精算后的不可变结论。"""

    risk_level: str
    refund_cents: int
    charge_cents: int
    reasons: list[str]
    params: dict[str, Any]
    params_hash: str
    summary_lines: list[str]


def canonical_hash(payload: Any) -> str:
    """对规范化 JSON 计算 SHA-256，用于参数绑定和幂等冲突检查。"""
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def fmt_cents(cents: int) -> str:
    return f"¥{cents // 100}.{cents % 100:02d}"


def evaluate_proposal(
    *,
    ticket_id: str,
    order: dict[str, Any],
    order_items: list[dict[str, Any]],
    skus: dict[str, dict[str, Any]],
    already_refunded_cents: int,
    recent_ticket_count: int,
    draft: DraftProposal,
    policy: PolicyConfig,
) -> Evaluation:
    """校验售后草案并由程序独立计算退款/补差与 L0/L1/L2 风险等级。"""
    quote_lines: list[dict[str, Any]] = []
    remaining_cents = order["paid_amount_cents"] - already_refunded_cents
    if remaining_cents < 0:
        raise WorkbenchError(
            "LEDGER_INCONSISTENT",
            "订单退款账本超过实付金额，已拦截并需人工核对",
            status=409,
        )

    items_by_id = {item["id"]: item for item in order_items}
    status = order["status"]
    refund_cents = 0
    charge_cents = 0
    reasons: list[str] = []
    summary: list[str] = []
    level_rank = 0  # 0=L0, 1=L1, 2=L2

    def bump(level: int, why: str) -> None:
        nonlocal level_rank
        if level > level_rank:
            level_rank = level
        reasons.append(why)

    if recent_ticket_count >= policy.frequent_ticket_limit:
        bump(
            2,
            f"同客户近 {policy.frequency_days} 天已产生 {recent_ticket_count} 张售后工单，触发频次风控",
        )

    if draft.action == "modify_address":
        if status != "pending_shipment":
            raise WorkbenchError(
                "INVALID_ORDER_STATE",
                f"当前状态 {status} 不支持修改收货地址（仅待发货可改）",
                status=409,
            )
        if draft.new_address is None:
            raise WorkbenchError("MISSING_ADDRESS", "修改地址必须提供完整新地址")
        summary.append(f"更新收货地址为：{draft.new_address.one_line()}")
        reasons.append("未发货修改地址，默认低风险")

    elif draft.action == "cancel_order":
        if status != "pending_shipment":
            raise WorkbenchError(
                "INVALID_ORDER_STATE",
                f"当前状态 {status} 不支持直接取消（仅待发货可取消）",
                status=409,
            )
        if remaining_cents <= 0:
            raise WorkbenchError("NOTHING_TO_REFUND", "该订单已无可退金额", status=409)
        refund_cents = remaining_cents
        summary.append(f"取消未发货订单，退回剩余实付 {fmt_cents(refund_cents)}")
        if refund_cents > policy.l0_max_cancel_cents:
            bump(
                1,
                f"取消金额 {fmt_cents(refund_cents)} 超过 L0 自动阈值 {fmt_cents(policy.l0_max_cancel_cents)}",
            )
        else:
            reasons.append("待发货且金额在 L0 阈值内")

    elif draft.action == "return_refund":
        if status not in {"delivered", "return_requested", "exchanged"}:
            raise WorkbenchError(
                "INVALID_ORDER_STATE",
                f"当前状态 {status} 不支持退货退款（需已签收）",
                status=409,
            )
        if not draft.items:
            raise WorkbenchError("EMPTY_ITEMS", "退货退款至少需要选择一件商品")
        seen: set[int] = set()
        for entry in draft.items:
            if entry.order_item_id in seen:
                raise WorkbenchError("DUPLICATE_ITEM", "同一订单明细不能重复提交")
            seen.add(entry.order_item_id)
            item = items_by_id.get(entry.order_item_id)
            if item is None:
                raise WorkbenchError(
                    "ITEM_NOT_FOUND", f"订单明细 {entry.order_item_id} 不存在"
                )
            left = item["qty"] - item["returned_qty"] - item.get("held_qty", 0)
            if entry.qty > left:
                raise WorkbenchError(
                    "RETURN_QTY_EXCEEDED",
                    f"{item['product_name']} 可退数量不足（剩余 {left} 件，申请 {entry.qty} 件）",
                    status=409,
                )
            line_refund = item["unit_price_cents"] * entry.qty
            refund_cents += line_refund
            summary.append(
                f"退货：{item['product_name']}（{item['variant_label']}）× {entry.qty}，"
                f"应退 {fmt_cents(line_refund)}"
            )
        if refund_cents > remaining_cents:
            raise WorkbenchError(
                "REFUND_LIMIT_EXCEEDED",
                f"申请退款 {fmt_cents(refund_cents)} 超过剩余可退金额 {fmt_cents(remaining_cents)}",
                status=409,
            )
        if draft.refund_only:
            bump(2, "仅退款不退货，必须主管复核")
        else:
            bump(1, "常规退货退款，需客服一键确认")

    elif draft.action == "exchange_items":
        if status not in {"delivered", "return_requested", "exchanged"}:
            raise WorkbenchError(
                "INVALID_ORDER_STATE",
                f"当前状态 {status} 不支持换货（仅已签收可换）",
                status=409,
            )
        if not draft.items:
            raise WorkbenchError("EMPTY_ITEMS", "换货至少需要选择一件商品")
        seen = set()
        sku_demand: dict[str, int] = {}
        net_diff = 0
        for entry in draft.items:
            if entry.order_item_id in seen:
                raise WorkbenchError("DUPLICATE_ITEM", "同一订单明细不能重复提交")
            seen.add(entry.order_item_id)
            item = items_by_id.get(entry.order_item_id)
            if item is None:
                raise WorkbenchError(
                    "ITEM_NOT_FOUND", f"订单明细 {entry.order_item_id} 不存在"
                )
            left = item["qty"] - item["returned_qty"] - item.get("held_qty", 0)
            if entry.qty > left:
                raise WorkbenchError(
                    "EXCHANGE_QTY_EXCEEDED",
                    f"{item['product_name']} 可换数量不足（剩余 {left} 件，申请 {entry.qty} 件）",
                    status=409,
                )
            if not entry.new_sku_id:
                raise WorkbenchError(
                    "MISSING_TARGET_SKU", f"请为 {item['product_name']} 选择目标 SKU"
                )
            if entry.new_sku_id == item["sku_id"]:
                raise WorkbenchError("SAME_SKU", "换货目标 SKU 不能与原商品完全相同")
            target = skus.get(entry.new_sku_id)
            if target is None:
                raise WorkbenchError(
                    "SKU_NOT_FOUND", f"目标 SKU {entry.new_sku_id} 不存在"
                )
            if (
                not item.get("product_id")
                or target.get("product_id") != item["product_id"]
            ):
                raise WorkbenchError("WRONG_PRODUCT", "仅支持同款商品换规格", 409)
            if not target.get("listed", 1):
                raise WorkbenchError("SKU_UNLISTED", "目标规格已下架，请重新选择", 409)
            quote_lines.append(
                {
                    "item": entry.order_item_id,
                    "from_price": item["unit_price_cents"],
                    "to_price": target["unit_price_cents"],
                    "variant": target["variant_label"],
                }
            )
            sku_demand[entry.new_sku_id] = (
                sku_demand.get(entry.new_sku_id, 0) + entry.qty
            )
            line_diff = (
                target["unit_price_cents"] - item["unit_price_cents"]
            ) * entry.qty
            net_diff += line_diff
            diff_text = (
                f"补差 {fmt_cents(line_diff)}"
                if line_diff > 0
                else f"退差 {fmt_cents(-line_diff)}"
                if line_diff < 0
                else "平换无差价"
            )
            summary.append(
                f"换货：{item['product_name']}（{item['variant_label']}）× {entry.qty} "
                f"→ {target['product_name']}（{target['variant_label']}），{diff_text}"
            )
        for sku_id, need in sku_demand.items():
            sku = skus[sku_id]
            if sku["available_qty"] < need:
                raise WorkbenchError(
                    "OUT_OF_STOCK",
                    f"{sku['product_name']}（{sku['variant_label']}）库存不足（可用 {sku['available_qty']}，需 {need}）",
                    status=409,
                )
            if sku["available_qty"] - need <= policy.low_stock_threshold:
                bump(
                    2,
                    f"目标 SKU {sku['variant_label']} 扣减后仅剩 {sku['available_qty'] - need} 件，触发低库存复核",
                )
        if net_diff < 0:
            refund_cents = -net_diff
            if refund_cents > remaining_cents:
                raise WorkbenchError(
                    "REFUND_LIMIT_EXCEEDED",
                    f"换货退差 {fmt_cents(refund_cents)} 超过剩余可退金额 {fmt_cents(remaining_cents)}",
                    status=409,
                )
        elif net_diff > 2_000_000_000:
            raise WorkbenchError(
                "CHARGE_LIMIT_EXCEEDED", "补差金额超过模拟支付上限", 409
            )
        elif net_diff > 0:
            charge_cents = net_diff
        bump(1, "换货涉及库存扣减与差价结算，需人工确认")

    if refund_cents >= policy.l2_min_refund_cents and refund_cents > 0:
        bump(
            2,
            f"涉及退款 {fmt_cents(refund_cents)} 达到大额阈值 {fmt_cents(policy.l2_min_refund_cents)}",
        )

    risk_level = ("L0", "L1", "L2")[level_rank]
    params = {
        "action": draft.action,
        "items": [
            item.model_dump()
            for item in sorted(draft.items, key=lambda x: x.order_item_id)
        ],
        "new_address": draft.new_address.model_dump() if draft.new_address else None,
        "refund_only": draft.refund_only,
        "reason": draft.reason,
    }
    params_hash = canonical_hash(
        {
            "ticket_id": ticket_id,
            "order_id": order["order_id"],
            "expected_order_version": order["version"],
            "params": params,
            "refund_cents": refund_cents,
            "charge_cents": charge_cents,
            "quote_lines": sorted(quote_lines, key=lambda line: line["item"]),
        }
    )
    return Evaluation(
        risk_level=risk_level,
        refund_cents=refund_cents,
        charge_cents=charge_cents,
        reasons=reasons,
        params=params,
        params_hash=params_hash,
        summary_lines=summary,
    )
