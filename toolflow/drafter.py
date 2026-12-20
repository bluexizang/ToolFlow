"""结构化售后草案抽取器：LLM 只产出草案，金额与执行始终由程序掌控。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any

import httpx
from pydantic import ValidationError

from .models import Address, DraftProposal, ProposalItem, WorkbenchError

SYSTEM_PROMPT = """你是电商售后工单的结构化抽取助手。
只根据给出的订单明细、可选 SKU 和客户全部对话（以客户**最新**明确要求为准），输出一个 JSON 对象：
{
  "action": "cancel_order | modify_address | return_refund | exchange_items",
  "items": [{"order_item_id": 1, "qty": 1, "new_sku_id": "SKU-XXX 或 null"}],
  "new_address": {"recipient": "...", "phone": "...", "province": "...", "city": "...", "detail": "..."} 或 null,
  "refund_only": false,
  "reason": "简短原因",
  "evidence_quote": "客户原话中决定本次范围的关键句子"
}
要求：
1. 不要计算或输出任何金额字段。
2. 客户撤回的商品绝对不要放进 items。
3. 只输出纯 JSON，不要包含 Markdown 代码块或多余解释。"""


@dataclass(frozen=True)
class DrafterConfig:
    """可选的 OpenAI-compatible 端点配置；密钥仅保留环境变量名。"""

    base_url: str | None = None
    model: str | None = None
    api_key_env: str = "TOOLFLOW_API_KEY"
    timeout_seconds: float = 30.0
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> DrafterConfig:
        base_url = os.environ.get("TOOLFLOW_CLOUD_BASE_URL") or os.environ.get("TOOLFLOW_LLM_BASE_URL")
        model = os.environ.get("TOOLFLOW_CLOUD_MODEL") or os.environ.get("TOOLFLOW_LLM_MODEL")
        return cls(base_url=base_url, model=model)

    @property
    def enabled(self) -> bool:
        if not self.base_url or not self.model:
            return False
        local = any(host in self.base_url for host in ("127.0.0.1", "localhost", "::1"))
        return local or bool(os.environ.get(self.api_key_env, "").strip())


def draft_from_ticket(
    detail: dict[str, Any],
    skus: list[dict[str, Any]],
    *,
    config: DrafterConfig | None = None,
    transport: httpx.BaseTransport | None = None,
) -> DraftProposal:
    """优先调用 LLM 抽取结构化草案；未配置时显式退回轻量规则草案。"""
    cfg = config or DrafterConfig.from_env()
    if cfg.enabled:
        return _call_llm(detail, skus, cfg, transport=transport)
    return _heuristic_draft(detail, skus)


def _call_llm(
    detail: dict[str, Any],
    skus: list[dict[str, Any]],
    cfg: DrafterConfig,
    *,
    transport: httpx.BaseTransport | None = None,
) -> DraftProposal:
    assert cfg.base_url and cfg.model
    order = detail["order"]
    messages_text = [
        {"role": m["role"], "content": m["content"]}
        for m in detail["messages"]
        if m["role"] == "customer"
    ]
    user_payload = {
        "order": {
            "order_id": order["order_id"],
            "status": order["status"],
            "items": [
                {
                    "order_item_id": i["id"],
                    "sku_id": i["sku_id"],
                    "product_name": i["product_name"],
                    "variant_label": i["variant_label"],
                    "qty_remaining": i["qty"] - i["returned_qty"],
                }
                for i in order["items"]
            ],
        },
        "available_skus": [
            {
                "sku_id": s["sku_id"],
                "product_name": s["product_name"],
                "variant_label": s["variant_label"],
                "available_qty": s["available_qty"],
            }
            for s in skus
        ],
        "customer_messages": messages_text,
    }
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get(cfg.api_key_env, "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = cfg.base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }

    last_error: Exception | None = None
    with httpx.Client(timeout=cfg.timeout_seconds, transport=transport) as client:
        for attempt in range(cfg.max_retries + 1):
            try:
                resp = client.post(url, headers=headers, json=body)
                if resp.status_code in {429, 502, 503, 504} and attempt < cfg.max_retries:
                    time.sleep(0.2 * (attempt + 1))
                    continue
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                raw = _parse_json_object(content)
                raw["source"] = "llm"
                return DraftProposal.model_validate(raw)
            except (httpx.TimeoutException, httpx.TransportError) as error:
                last_error = error
                if attempt < cfg.max_retries:
                    time.sleep(0.2 * (attempt + 1))
                    continue
            except (KeyError, IndexError, ValueError, ValidationError) as error:
                raise WorkbenchError(
                    "INVALID_LLM_DRAFT",
                    f"模型返回的草案未通过结构化校验：{error}",
                    status=502,
                ) from error
            except httpx.HTTPStatusError as error:
                raise WorkbenchError(
                    "LLM_HTTP_ERROR",
                    f"草案模型请求失败：HTTP {error.response.status_code}",
                    status=502,
                ) from error
    raise WorkbenchError(
        "LLM_UNAVAILABLE",
        f"草案模型暂不可用：{last_error}",
        status=502,
    )


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("草案顶层必须是 JSON 对象")
    return parsed


def _heuristic_draft(detail: dict[str, Any], skus: list[dict[str, Any]]) -> DraftProposal:
    """无 LLM 配置时的轻量离线草案生成器（结果始终需经规则精算与人工确认）。"""
    order = detail["order"]
    customer_msgs = [m["content"] for m in detail["messages"] if m["role"] == "customer"]
    latest = customer_msgs[-1] if customer_msgs else ""
    combined = "\n".join(customer_msgs)

    if order["status"] == "pending_shipment":
        if any(k in latest for k in ("地址", "改寄", "电话", "收件人")):
            base = Address.model_validate(order["shipping_address"])
            return DraftProposal(
                action="modify_address",
                new_address=base,
                reason="客户请求修改待发货订单地址（请人工核对并补全具体字段）",
                evidence_quote=latest[:200],
                source="heuristic_fallback",
            )
        return DraftProposal(
            action="cancel_order",
            reason="客户申请取消待发货订单",
            evidence_quote=latest[:200],
            source="heuristic_fallback",
        )

    available_items = [i for i in order["items"] if i["qty"] - i["returned_qty"] > 0]
    if not available_items:
        raise WorkbenchError("NO_ACTIONABLE_ITEMS", "该订单已无可退换商品")

    if any(k in combined for k in ("换", "更换", "换货")) and "仅退款" not in latest:
        # 优先使用客户最新一句话明确提到的商品，避免把已撤回商品塞回草案。
        picked = [
            i for i in available_items
            if i["product_name"] in latest and not _negated_in(i["product_name"], latest)
        ] or available_items
        draft_items: list[ProposalItem] = []
        for item in picked:
            alt = next(
                (
                    s for s in skus
                    if s["product_name"] == item["product_name"]
                    and s["sku_id"] != item["sku_id"]
                    and s["available_qty"] > 0
                ),
                None,
            )
            if alt is not None:
                draft_items.append(
                    ProposalItem(order_item_id=item["id"], qty=1, new_sku_id=alt["sku_id"])
                )
        if draft_items:
            return DraftProposal(
                action="exchange_items",
                items=draft_items,
                reason="离线规则生成的换货草案，请在右侧核对商品与目标 SKU",
                evidence_quote=latest[:200],
                source="heuristic_fallback",
            )

    refund_only = any(k in combined for k in ("仅退款", "不退货", "不用寄回"))
    return DraftProposal(
        action="return_refund",
        items=[ProposalItem(order_item_id=available_items[0]["id"], qty=1)],
        refund_only=refund_only,
        reason="离线规则生成的退款草案，请在右侧核对勾选商品与数量",
        evidence_quote=latest[:200],
        source="heuristic_fallback",
    )


def _negated_in(name: str, text: str) -> bool:
    return bool(re.search(rf"(?:不换|不要|取消).{{0,4}}{re.escape(name)}|{re.escape(name)}.{{0,4}}(?:不换|不要了)", text))
