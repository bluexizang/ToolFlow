"""HTTP 业务工具适配器。宿主拥有客户端、凭据、超时和连接池的生命周期。"""

from __future__ import annotations

from typing import Any

import httpx

from .agent import Payload
from .models import (
    Capabilities,
    CaseVersion,
    DraftProposal,
    ServiceReply,
    WorkbenchError,
)


class HttpSupportGateway:
    """通过 HTTP 访问商家提供的六个客服工具。

    Parameters
    ----------
    client : httpx.Client
        由接入方配置认证和服务根路径，写操作的传输层应关闭自动重试。
    capabilities : Capabilities, optional
        由接入方明确声明的业务保证。缺省仅允许读取。
    """

    def __init__(
        self, client: httpx.Client, *, capabilities: Capabilities = Capabilities()
    ) -> None:
        self.client = client
        self.capabilities = capabilities

    def _call(self, operation: str, **payload: Any) -> Payload:
        """提交一次工具请求。无法判断是否提交时交由上层回查原键。"""
        caps = self.capabilities
        if (
            (
                operation in {"propose", "advice", "execute"}
                and not caps.conditional_write
            )
            or (operation == "execute" and not caps.idempotent_execution)
            or (operation in {"receipt", "execute"} and not caps.receipt_lookup)
        ):
            raise WorkbenchError("MANUAL_REQUIRED", "宿主未声明对应的业务保证", 409)
        response = self.client.post(
            f"support/v1/{operation}", json=payload, follow_redirects=False
        )
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.status_code == 408 and operation in {"execute", "receipt"}:
            raise TimeoutError("商家接口请求超时")
        if response.is_success and isinstance(body, dict):
            return body
        if isinstance(body, dict) and isinstance(body.get("code"), str):
            if response.is_client_error or body["code"] == "READBACK_MISMATCH":
                raise WorkbenchError(
                    body["code"],
                    str(body.get("error", "业务接口拒绝请求")),
                    response.status_code,
                )
        if operation in {"execute", "receipt"}:
            raise ConnectionError("无法确认提交结果")
        raise WorkbenchError("GATEWAY_ERROR", "业务接口未返回有效结果", 502)

    def get_ticket_detail(self, ticket_id: str) -> Payload:
        """读取同一快照中的工单、消息、订单和当前方案。"""
        return self._call("case", ticket_id=ticket_id)

    def available_variants(self, order_id: str) -> list[Payload]:
        """获取当前订单可用的同款规格。"""
        rows = self._call("variants", order_id=order_id).get("variants")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise WorkbenchError("GATEWAY_ERROR", "业务接口返回的规格列表无效", 502)
        return rows

    def record_advice(self, context: CaseVersion, reply: ServiceReply) -> Payload:
        """按读取版本保存建议，禁止旧消息覆盖新对话。"""
        return self._call(
            "advice", context=context.model_dump(), reply=reply.model_dump()
        )

    def save_proposal(
        self, ticket_id: str, draft: DraftProposal, *, actor: str
    ) -> Payload:
        """仅提交带版本的草案，由商家核算金额。"""
        if draft.based_on is None or draft.based_on.ticket_id != ticket_id:
            raise WorkbenchError("MISSING_CONTEXT", "提案缺少匹配的工单版本", 409)
        return self._call(
            "propose", ticket_id=ticket_id, draft=draft.model_dump(), actor=actor
        )

    def execute_proposal(
        self,
        ticket_id: str,
        proposal_id: str,
        *,
        idempotency_key: str,
        expected_params_hash: str,
        supervisor_approved: bool,
        actor: str,
    ) -> Payload:
        """仅发送一次已确认方案。接收方需独立鉴权。"""
        return self._call(
            "execute",
            ticket_id=ticket_id,
            proposal_id=proposal_id,
            idempotency_key=idempotency_key,
            expected_params_hash=expected_params_hash,
            supervisor_approved=supervisor_approved,
            actor=actor,
        )

    def lookup_receipt(
        self,
        ticket_id: str,
        proposal_id: str,
        *,
        idempotency_key: str,
        expected_params_hash: str,
    ) -> Payload:
        """只核对指定请求，不能创建新的业务交易。"""
        return self._call(
            "receipt",
            ticket_id=ticket_id,
            proposal_id=proposal_id,
            idempotency_key=idempotency_key,
            expected_params_hash=expected_params_hash,
        )
