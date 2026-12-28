"""极薄并发 HTTP 服务：REST API + 静态三栏售后工作台。"""

from __future__ import annotations

import json
import logging
import re
import secrets
import sqlite3
import tempfile
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Literal
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .agent import CustomerServiceAgent
from .drafter import DrafterConfig
from .engine import AfterSalesEngine
from .lab.scenarios import SCENARIOS, run_scenarios
from .models import (
    CatalogChange,
    DraftProposal,
    NewSku,
    PaymentEvent,
    SampleCase,
    WorkbenchError,
)
from .sandbox import Sandbox
from .seed import import_tickets_csv
from .support_api import Request, serve_tool

INDEX_HTML = Path(__file__).parent / "assets" / "index.html"
LAB_HTML = INDEX_HTML.with_name("lab.html")
SKU_ROUTE = re.compile(r"^/api/sandbox/skus/([A-Za-z0-9_-]+)$")
TICKET_ROUTE = re.compile(
    r"^/api/tickets/([A-Za-z0-9_-]+)(?:/(messages|draft|proposals|execute|receipt|reject|owner|ship|payment))?$"
)


class NewTicketRequest(Request):
    order_id: str = Field(min_length=1, max_length=128)
    subject: str = Field(default="售后工单", min_length=1, max_length=200)
    customer_message: str = Field(min_length=1, max_length=8000)


class MessageRequest(Request):
    content: str = Field(min_length=1, max_length=8000)
    role: Literal["customer", "agent"] = "customer"


class ShipmentRequest(Request):
    expected_version: int = Field(gt=0)


class LoadRequest(Request):
    concurrency: int = Field(default=40, ge=1, le=100)
    stock: int = Field(default=8, ge=1, le=100)


class ScenarioRequest(Request):
    scenario: str = "all"


class ExecutionRequest(BaseModel):
    """本地演示操作的显式确认，拒绝把字符串当作审批结果。"""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    proposal_id: str = Field(min_length=1, max_length=64)
    idempotency_key: str = Field(min_length=1, max_length=200)
    expected_params_hash: str = Field(min_length=1, max_length=128)
    supervisor_approved: bool = False
    human: bool = False


class TransferRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    owner: Literal["human", "agent"]
    revision: int = Field(gt=0)


class WorkbenchServer(ThreadingHTTPServer):
    """支持并发请求的本地工作台服务（含同源检查与会话 Token）。"""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        host: str,
        port: int,
        engine: AfterSalesEngine,
        *,
        drafter_config: DrafterConfig | None = None,
    ) -> None:
        if host not in {"127.0.0.1", "localhost"}:
            raise ValueError("模拟工作台只接受本机回环地址")
        super().__init__((host, port), WorkbenchHandler)
        self.engine = engine
        self.drafter_config = drafter_config or DrafterConfig.from_env()
        self.agent = CustomerServiceAgent(engine, self.drafter_config)
        self.sandbox = Sandbox(engine.store)
        self.lab_lock = Lock()
        self.token = secrets.token_urlsafe(32)

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        """由独立线程补扫到期预留，关闭服务时等待当前批次退出。"""
        stopped = Event()

        def sweep() -> None:
            while not stopped.is_set():
                try:
                    self.engine.recover_pending()
                except (WorkbenchError, sqlite3.Error):
                    logging.exception("模拟回执核对失败，下轮重新核对")
                try:
                    self.sandbox.expire_due()
                except (WorkbenchError, sqlite3.Error):
                    logging.exception("模拟预留扫描失败，下轮重新核对")
                stopped.wait(15.0)

        worker = Thread(target=sweep, daemon=True, name="toolflow-expiry")
        worker.start()
        try:
            super().serve_forever(poll_interval)
        finally:
            stopped.set()
            worker.join()


class WorkbenchHandler(BaseHTTPRequestHandler):
    """简洁路由分发；所有业务不变量严格下沉到 Engine/Store。"""

    server: WorkbenchServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _host_allowed(self) -> bool:
        port = self.server.server_port
        host = self.headers.get("Host", "")
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if host not in allowed:
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{host}"

    def _authorized(self) -> bool:
        if not self._host_allowed():
            self._send_json(
                403, {"code": "FORBIDDEN_ORIGIN", "error": "仅允许本机同源请求"}
            )
            return False
        supplied = self.headers.get("X-ToolFlow-Token", "")
        if not supplied.isascii() or not secrets.compare_digest(
            supplied, self.server.token
        ):
            self._send_json(403, {"code": "INVALID_TOKEN", "error": "无效的请求令牌"})
            return False
        return True

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 128_000:
            raise WorkbenchError("INVALID_BODY", "请求体必须为 1–128KB JSON")
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise WorkbenchError("INVALID_BODY", "请求体必须是 JSON 对象")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in {"/", "/lab"}:
            if not self._host_allowed():
                self._send_json(
                    403, {"code": "FORBIDDEN_ORIGIN", "error": "仅允许本机同源请求"}
                )
                return
            body = (LAB_HTML if path == "/lab" else INDEX_HTML).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/bootstrap":
            if not self._host_allowed():
                self._send_json(
                    403, {"code": "FORBIDDEN_ORIGIN", "error": "仅允许本机同源请求"}
                )
                return
            self._send_json(
                200,
                {
                    "token": self.server.token,
                    "llm_enabled": self.server.drafter_config.enabled,
                    "llm_model": self.server.drafter_config.model
                    if self.server.drafter_config.enabled
                    else None,
                    "policy": self.server.engine.policy.model_dump(),
                },
            )
            return

        if not self._authorized():
            return

        try:
            qs = parse_qs(parsed.query)
            if path == "/api/lab/scenarios":
                self._send_json(
                    200,
                    {
                        "scenarios": [
                            {"id": key, "name": case.name}
                            for key, case in SCENARIOS.items()
                        ]
                    },
                )
            elif path == "/api/sandbox/movements":
                with self.server.engine.store.connect() as conn:
                    rows = conn.execute(
                        "SELECT * FROM inventory_movements ORDER BY created_at DESC, movement_no DESC LIMIT 100"
                    )
                    movements = [dict(row) for row in rows]
                self._send_json(200, {"movements": movements})
            elif path == "/api/dashboard":
                self._send_json(200, self.server.engine.dashboard())
            elif path == "/api/skus":
                self._send_json(200, {"skus": self.server.engine.list_skus()})
            elif path == "/api/ledger":
                self._send_json(200, {"ledger": self.server.engine.list_ledger()})
            elif path == "/api/tickets":
                items = self.server.engine.list_tickets(
                    status=qs.get("status", [""])[0] or None,
                    risk_level=qs.get("risk_level", [""])[0] or None,
                    query=qs.get("q", [""])[0] or None,
                )
                self._send_json(200, {"tickets": items})
            else:
                match = TICKET_ROUTE.match(path)
                if match and match.group(2) is None:
                    self._send_json(
                        200, self.server.engine.get_ticket_detail(match.group(1))
                    )
                else:
                    self._send_json(404, {"code": "NOT_FOUND", "error": "接口不存在"})
        except WorkbenchError as error:
            self._send_json(error.status, error.to_dict())
        except Exception as error:
            self._send_json(
                500, {"code": "INTERNAL_ERROR", "error": type(error).__name__}
            )

    def do_POST(self) -> None:
        if not self._authorized():
            return
        path = urlparse(self.path).path
        try:
            data = self._read_json()
            engine = self.server.engine

            if path.startswith("/support/v1/"):
                self._send_json(
                    200, serve_tool(engine, path.removeprefix("/support/v1/"), data)
                )
                return

            if path == "/api/tickets/import":
                csv_text = data.get("csv", "")
                if not isinstance(csv_text, str) or not csv_text.strip():
                    raise WorkbenchError("INVALID_CSV", "请提供非空 CSV 内容")
                self._send_json(200, import_tickets_csv(engine, csv_text))
                return

            if path == "/api/tickets":
                request = NewTicketRequest.model_validate(data)
                detail = engine.create_ticket(**request.model_dump())
                self._send_json(201, detail)
                return

            if path == "/api/sandbox/sample":
                example = self.server.sandbox.sample_case(
                    SampleCase.model_validate(data)
                )
                self._send_json(200 if example["replayed"] else 201, example)
                return
            if path == "/api/sandbox/skus":
                self._send_json(
                    201, self.server.sandbox.add_sku(NewSku.model_validate(data))
                )
                return
            sku_match = SKU_ROUTE.fullmatch(path)
            if sku_match:
                result = self.server.sandbox.change_sku(
                    sku_match.group(1), CatalogChange.model_validate(data)
                )
                self._send_json(200, result)
                return
            if path in {"/api/lab/run", "/api/stress-test"}:
                if not self.server.lab_lock.acquire(blocking=False):
                    raise WorkbenchError("LAB_BUSY", "另一个实验正在进行", 409)
                try:
                    if path == "/api/lab/run":
                        scenario = ScenarioRequest.model_validate(data).scenario
                        if scenario != "all" and scenario not in SCENARIOS:
                            raise WorkbenchError("UNKNOWN_SCENARIO", "场景不存在")
                        report = run_scenarios(scenario)
                    else:
                        load = LoadRequest.model_validate(data)
                        with tempfile.TemporaryDirectory(
                            prefix="tf-stress-"
                        ) as tmp_dir:
                            report = AfterSalesEngine.run_self_stress_test(
                                str(Path(tmp_dir) / "stress.sqlite3"),
                                concurrency=load.concurrency,
                                stock=load.stock,
                            )
                    self._send_json(200, report)
                finally:
                    self.server.lab_lock.release()
                return

            match = TICKET_ROUTE.match(path)
            if not match or not match.group(2):
                self._send_json(404, {"code": "NOT_FOUND", "error": "接口不存在"})
                return

            ticket_id, action = match.group(1), match.group(2)
            if action == "messages":
                message = MessageRequest.model_validate(data)
                detail = engine.add_message(ticket_id, **message.model_dump())
                self._send_json(200, detail)
            elif action == "draft":
                self._send_json(200, self.server.agent.plan(ticket_id))
            elif action == "owner":
                transfer = TransferRequest.model_validate(data)
                self._send_json(
                    200, engine.set_owner(ticket_id, transfer.owner, transfer.revision)
                )
            elif action == "ship":
                detail = engine.get_ticket_detail(ticket_id)
                result = self.server.sandbox.ship_order(
                    detail["ticket"]["order_id"],
                    ShipmentRequest.model_validate(data).expected_version,
                )
                self._send_json(200, result)
            elif action == "payment":
                event = PaymentEvent.model_validate(data)
                if event.event_id.startswith("expiry:"):
                    raise WorkbenchError(
                        "RESERVED_EVENT_ID", "该事件号由到期扫描器使用"
                    )
                detail = engine.get_ticket_detail(ticket_id)
                if not any(
                    p["proposal_id"] == event.proposal_id for p in detail["proposals"]
                ):
                    raise WorkbenchError("WRONG_TICKET", "回调不属于该工单", 409)
                at = None
                if (
                    event.kind == "expired"
                    and detail["hold"]
                    and detail["hold"]["proposal_id"] == event.proposal_id
                ):
                    # 明确的沙盒操作，模拟渠道在预留截止时发送超时通知。
                    at = datetime.fromisoformat(detail["hold"]["expires_at"])
                self._send_json(200, self.server.sandbox.payment_event(event, at=at))
            elif action == "proposals":
                draft = DraftProposal.model_validate(data)
                if draft.based_on is None or draft.source != "manual":
                    raise WorkbenchError(
                        "MISSING_CONTEXT", "手工提案需携带当前工单和订单版本", 409
                    )
                self._send_json(
                    200, engine.save_proposal(ticket_id, draft, actor="human")
                )
            elif action in {"execute", "receipt"}:
                req = ExecutionRequest.model_validate(data)
                if action == "receipt":
                    result = self.server.agent.lookup_receipt(
                        ticket_id,
                        req.proposal_id,
                        idempotency_key=req.idempotency_key,
                        expected_params_hash=req.expected_params_hash,
                    )
                else:
                    result = self.server.agent.execute(
                        ticket_id,
                        req.proposal_id,
                        idempotency_key=req.idempotency_key,
                        expected_params_hash=req.expected_params_hash,
                        supervisor_approved=req.supervisor_approved,
                        actor="supervisor"
                        if req.supervisor_approved
                        else ("human" if req.human else "agent"),
                    )
                self._send_json(200, result)
            elif action == "reject":
                detail = engine.reject_proposal(
                    ticket_id,
                    str(data.get("proposal_id", "")),
                    note=str(data.get("note", "")),
                )
                self._send_json(200, detail)
        except WorkbenchError as error:
            self._send_json(error.status, error.to_dict())
        except (
            ValidationError,
            ValueError,
            TypeError,
            KeyError,
            json.JSONDecodeError,
        ) as error:
            self._send_json(400, {"code": "VALIDATION_ERROR", "error": str(error)})
        except Exception as error:
            self._send_json(
                500, {"code": "INTERNAL_ERROR", "error": type(error).__name__}
            )
