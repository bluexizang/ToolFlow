"""极薄并发 HTTP 服务：REST API + 静态三栏售后工作台。"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import tempfile
from typing import Any
from urllib.parse import parse_qs, urlparse

from pydantic import ValidationError

from .drafter import DrafterConfig, draft_from_ticket
from .engine import AfterSalesEngine
from .models import DraftProposal, WorkbenchError
from .seed import import_tickets_csv

INDEX_HTML = Path(__file__).parent / "assets" / "index.html"
TICKET_ROUTE = re.compile(r"^/api/tickets/([A-Za-z0-9_-]+)(?:/(messages|draft|proposals|execute|reject))?$")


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
        super().__init__((host, port), WorkbenchHandler)
        self.engine = engine
        self.drafter_config = drafter_config or DrafterConfig.from_env()
        self.token = secrets.token_urlsafe(32)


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
            self._send_json(403, {"code": "FORBIDDEN_ORIGIN", "error": "仅允许本机同源请求"})
            return False
        supplied = self.headers.get("X-ToolFlow-Token", "")
        if not secrets.compare_digest(supplied, self.server.token):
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
        if path == "/":
            if not self._host_allowed():
                self._send_json(403, {"code": "FORBIDDEN_ORIGIN", "error": "仅允许本机同源请求"})
                return
            body = INDEX_HTML.read_bytes()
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
                self._send_json(403, {"code": "FORBIDDEN_ORIGIN", "error": "仅允许本机同源请求"})
                return
            self._send_json(
                200,
                {
                    "token": self.server.token,
                    "llm_enabled": self.server.drafter_config.enabled,
                    "llm_model": self.server.drafter_config.model if self.server.drafter_config.enabled else None,
                    "policy": self.server.engine.policy.model_dump(),
                },
            )
            return

        if not self._authorized():
            return

        try:
            qs = parse_qs(parsed.query)
            if path == "/api/dashboard":
                self._send_json(200, self.server.engine.dashboard())
            elif path == "/api/skus":
                self._send_json(200, {"skus": self.server.engine.list_skus()})
            elif path == "/api/ledger":
                self._send_json(200, {"ledger": self.server.engine.list_ledger()})
            elif path == "/api/tickets":
                items = self.server.engine.list_tickets(
                    status=(qs.get("status") or [None])[0],
                    risk_level=(qs.get("risk_level") or [None])[0],
                    query=(qs.get("q") or [None])[0],
                )
                self._send_json(200, {"tickets": items})
            else:
                match = TICKET_ROUTE.match(path)
                if match and match.group(2) is None:
                    self._send_json(200, self.server.engine.get_ticket_detail(match.group(1)))
                else:
                    self._send_json(404, {"code": "NOT_FOUND", "error": "接口不存在"})
        except WorkbenchError as error:
            self._send_json(error.status, error.to_dict())
        except Exception as error:
            self._send_json(500, {"code": "INTERNAL_ERROR", "error": type(error).__name__})

    def do_POST(self) -> None:
        if not self._authorized():
            return
        path = urlparse(self.path).path
        try:
            data = self._read_json()
            engine = self.server.engine

            if path == "/api/tickets/import":
                csv_text = data.get("csv", "")
                if not isinstance(csv_text, str) or not csv_text.strip():
                    raise WorkbenchError("INVALID_CSV", "请提供非空 CSV 内容")
                self._send_json(200, import_tickets_csv(engine, csv_text))
                return

            if path == "/api/tickets":
                detail = engine.create_ticket(
                    order_id=str(data.get("order_id", "")),
                    subject=str(data.get("subject", "售后工单")),
                    customer_message=str(data.get("customer_message", "")),
                )
                self._send_json(201, detail)
                return

            if path == "/api/stress-test":
                concurrency = max(5, min(100, int(data.get("concurrency", 40))))
                stock = max(1, min(20, int(data.get("stock", 8))))
                with tempfile.TemporaryDirectory(prefix="tf-stress-") as tmp_dir:
                    report = AfterSalesEngine.run_self_stress_test(
                        str(Path(tmp_dir) / "stress.sqlite3"),
                        concurrency=concurrency,
                        stock=stock,
                    )
                self._send_json(200, report)
                return

            match = TICKET_ROUTE.match(path)
            if not match or not match.group(2):
                self._send_json(404, {"code": "NOT_FOUND", "error": "接口不存在"})
                return

            ticket_id, action = match.group(1), match.group(2)
            if action == "messages":
                detail = engine.add_message(
                    ticket_id,
                    str(data.get("content", "")),
                    role=str(data.get("role", "customer")),
                )
                self._send_json(200, detail)
            elif action == "draft":
                detail = engine.get_ticket_detail(ticket_id)
                draft = draft_from_ticket(
                    detail, engine.list_skus(), config=self.server.drafter_config
                )
                updated = engine.save_proposal(
                    ticket_id, draft, actor="llm_drafter" if draft.source == "llm" else "heuristic_drafter"
                )
                self._send_json(200, updated)
            elif action == "proposals":
                draft = DraftProposal.model_validate(data)
                self._send_json(200, engine.save_proposal(ticket_id, draft, actor="agent"))
            elif action == "execute":
                result = engine.execute_proposal(
                    ticket_id,
                    str(data.get("proposal_id", "")),
                    idempotency_key=str(data.get("idempotency_key", "")),
                    expected_params_hash=data.get("expected_params_hash"),
                    supervisor_approved=bool(data.get("supervisor_approved", False)),
                    actor="supervisor" if data.get("supervisor_approved") else "agent",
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
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as error:
            self._send_json(400, {"code": "VALIDATION_ERROR", "error": str(error)})
        except Exception as error:
            self._send_json(500, {"code": "INTERNAL_ERROR", "error": type(error).__name__})
