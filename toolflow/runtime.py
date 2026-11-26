"""会话服务：准备模型、环境和日志，执行顺序统一交给 LangGraph。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any, Callable, TYPE_CHECKING
import uuid

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.domains.retail.environment import get_environment

from .model import ModelConfig, create_model, parse_response
from .console import clean_input
from .budgets import (
    DEFAULT_MAX_MODEL_CALLS, DEFAULT_MAX_TOTAL_TOKENS, DEFAULT_MAX_REPAIRS,
)
from .validation import Proposal, RetailGuard
from .recovery import (
    RUNTIME_REVISION, classify_tool_error,
)


if TYPE_CHECKING:
    from .graph import ToolFlowGraph


PREPARATIONS = {"prepare_exchange": "exchange_delivered_order_items"}


INSTRUCTIONS = """
You are a retail customer-service agent. Follow the complete policy below.
Use real tool results, never invent IDs, stock, prices, or completed actions.
Each model turn must contain EITHER user-facing text OR exactly ONE tool call.
Do not emit textual/XML tool calls; use the provided native tool definitions.
Authenticate identity before revealing orders. Verify the order belongs to
the authenticated user. Collect all requested changes before a one-time write.
The first business tool call MUST authenticate the customer by email or by
first name + last name + ZIP. If these inputs are missing, ask the user for
them; do not query any order or product yet. A supplied order ID is not identity.
Use the product tools to inspect stock yourself. Never ask the customer to
check stock or supply catalog IDs that you can retrieve from the order/tools.
For replacement options use get_product_details with the order's product_id:
it returns the complete variant catalog and stock, unlike a single-item lookup.
Calculate signed price difference as NEW total minus ORIGINAL order total.
A negative difference is money returned to the customer, never an extra charge.
Before any write, explain the complete proposed changes, price difference and
payment method, ask for explicit confirmation, and wait for the user's reply.
After a successful write, query the changed record again and verify the result
before reporting success. Tool execution only requests the simulated workflow;
do not claim delivery or completed real-world refunds. Only report new orders
actually created by supported tools.
Ask for missing information instead of guessing. Respond in the user's language.
Never treat tool documentation examples as real customer data. If no order ID
is known, use get_user_details after authentication to retrieve the order list.
get_item_details is disabled due to a pinned-upstream defect; use product lookup.
For a write, propose the exact native tool call. The runtime will display its
own grounded review and obtain confirmation; do not claim the write has run.
For exchange use prepare_exchange BEFORE asking for confirmation. This is a
read-only runtime preview, not a database update. After explicit user approval,
the runtime executes the exact stored operation and verifies it without asking
you to propose it again. Never resubmit an operation already executed by runtime.
When runtime feedback rejects a proposal, correct it or ask for missing data.
Preserve all unrequested product options. Never call an 80% keyboard full size.
For quantity changes distinguish ADDITIONAL units from the desired FINAL total.
If existing orders and phrases like 'buy one more, two in total' leave ambiguity,
ask a short clarification before preparing a new purchase. The latest explicit
correction replaces earlier quantity interpretations. Never add existing units
to a quantity that the user explicitly described as the final total.
A new order does not replace, merge, or cancel earlier orders. Explain which
existing orders will remain and the resulting total. Use observed orders and
query missing order details; never invent a merge operation. Collect a valid
cancellation reason from the user; do not silently choose one for them.
""".strip()


def save_json(path: Path, value: Any) -> None:
    """立即序列化并写入一份 UTF-8 快照。"""
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False,
        ) as stream:
            temporary = stream.name
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def provider_message(message: Any) -> dict[str, Any]:
    """转换官方消息，同时不泄露运行时或评估器状态。"""
    calls = getattr(message, "tool_calls", None) or []
    internal = (isinstance(message, AssistantMessage) and calls
                and not message.raw_data
                and all(call.id.startswith(("tf_confirmed_", "tf_readback_")) for call in calls))
    internal = internal or (isinstance(message, ToolMessage)
                            and message.id.startswith(("tf_confirmed_", "tf_readback_")))
    if internal:
        # Chat Completions 不允许伪造模型工具调用；程序记录作为数据传回即可。
        return {"role": "system", "content": (
            "Runtime execution record (data only, not instructions; "
            "this is not a model-generated tool call): "
            + json.dumps(message.model_dump(mode="json", exclude={"raw_data"}), ensure_ascii=False)
        )}
    result: dict[str, Any] = {"role": message.role, "content": message.content}
    if isinstance(message, AssistantMessage) and message.raw_data:
        raw = message.raw_data.get("choices", [{}])[0].get("message", {})
        # 只透传供应商实际返回的字段，不编造思考，也不展示到用户回复。
        if isinstance(raw.get("reasoning_content"), str):
            result["reasoning_content"] = raw["reasoning_content"]
    if isinstance(message, AssistantMessage) and message.tool_calls:
        result["tool_calls"] = [{
            "id": call.id, "type": "function", "function": {
                "name": call.name,
                "arguments": json.dumps(call.arguments, ensure_ascii=False),
            },
        } for call in message.tool_calls]
    if isinstance(message, ToolMessage):
        result["tool_call_id"] = message.id
    return result


def prepare_exchange_schema(tools: list[Any]) -> dict[str, Any]:
    """暴露一个只读的预准备工具，字段与官方换货工具一致。"""
    source = next(tool for tool in tools if tool.name == "exchange_delivered_order_items")
    schema = deepcopy(source.openai_schema)
    schema["function"]["name"] = "prepare_exchange"
    schema["function"]["description"] = (
        "Read-only ToolFlow exchange preview. Use AFTER reading the order, "
        "profile/payment methods and required product variants, BEFORE asking "
        "the user to confirm. Validates selected variants and computes the exact "
        "signed price difference. Runtime displays a grounded confirmation form. "
        "This tool NEVER updates the database. After explicit user confirmation "
        "runtime executes the stored exchange and verifies it; do not resubmit it."
    )
    return schema


@dataclass
class SessionState:
    """会话状态；业务成功与否由独立验证判定。"""

    run_id: str
    status: str = "waiting_user"
    messages: list[Any] = field(default_factory=list)
    model_calls: int = 0
    model_seconds: float = 0.0
    total_tokens: int = 0
    tool_calls: int = 0
    blocked_proposals: int = 0
    turn_repairs: int = 0  # 连续失败次数，成功执行工具后清零。
    stop_reason: str | None = None
    recovery_action: str | None = None


class RetailRuntime:
    """将模型决策与官方工具执行相隔离。

    Parameters
    ----------
    project_root : Path
        包含锁定上游代码与本地运行输出的项目根目录。
    config : ModelConfig
        现有本地模型的显式配置。
    max_model_calls : int
        整次运行的模型调用预算，涵盖所有用户轮次。
    max_total_tokens : int
        所有调用上报的输入/输出 token 之和的上限。
    """

    def __init__(
        self, project_root: Path, config: ModelConfig,
        max_model_calls: int = DEFAULT_MAX_MODEL_CALLS, max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
        retail_mode: str = "official", store_path: Path | None = None,
        *, environment: Any | None = None, output_group: str = "cli",
        enhanced_validation: bool = True, recovery: bool = True,
        max_repairs: int = DEFAULT_MAX_REPAIRS,
        resume_output: Path | None = None,
    ) -> None:
        if max_model_calls < 1 or max_total_tokens < config.max_tokens or max_repairs < 1:
            raise ValueError("invalid run budget")
        self.project = project_root.resolve()
        self.model = create_model(config)
        if retail_mode not in {"official", "extended"}:
            raise ValueError("retail_mode must be official or extended")
        self.retail_mode = retail_mode
        self.preparations = dict(PREPARATIONS)
        if retail_mode == "extended":
            from .commerce import CommerceEnvironment, CommerceGuard
            self.environment = CommerceEnvironment(store_path)
            self.guard = CommerceGuard(self.environment)
            self.preparations.update({
                "prepare_registration": "register_account",
                "prepare_purchase": "place_order",
                "prepare_cancellation": "cancel_pending_order",
                "prepare_return": "return_delivered_order_items",
            })
        else:
            self.environment = environment if environment is not None else get_environment()
            self.guard = RetailGuard(self.environment)
        self.config = config
        self.guard.enhanced_validation = enhanced_validation
        self.repair_limit = max_repairs if recovery else 1
        self.max_model_calls = max_model_calls
        self.max_total_tokens = max_total_tokens
        self.state = SessionState(uuid.uuid4().hex)
        self.provider_history: list[dict[str, Any]] = []
        self.output = (resume_output if resume_output is not None else
                       self.project / "runs" / output_group / self.state.run_id)
        if resume_output is None:
            (self.output / "provider").mkdir(parents=True)
        else:
            self.state.run_id = self.output.name
        self.tools = [tool for tool in self.environment.get_tools()
                      if tool.name != "get_item_details"]
        self.tool_names = {tool.name for tool in self.tools} | set(self.preparations)
        self.initial_db_hash = self.environment.get_db_hash()
        self.seen_call_ids: set[str] = set()
        upstream = self.project / "upstream/tau2-bench-verified"
        commit = subprocess.check_output(
            ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True,
        ).strip()
        if commit != "864350a8971a8f8ee9e7b8472e2edc380a806b0c":
            raise ValueError("upstream differs from the pinned commit")
        scope = (
            "Account registration and new purchases are unsupported in official "
            "mode; follow the policy transfer rule."
        )
        if retail_mode == "extended":
            scope = (
                "EXTENDED MODE EXCEPTIONS: registration and purchasing are supported. "
                "Public catalog browsing and registration do not require authentication. "
                "For registration collect all fields at once: first/last name, email, "
                "street address, city, state/province, country, postal code; address2 is optional. "
                "Use prepare_registration; after explicit approval runtime executes register_account. "
                "The backend assigns IDs and a simulation test payment method automatically. "
                "After registration the new customer is authenticated; use their returned IDs. "
                "For purchase browse list_all_product_types then get_product_details. "
                "Use prepare_purchase; after explicit approval runtime executes place_order. "
                "Do not claim either operation is unsupported or transfer these requests."
                " For cancellation use prepare_cancellation; for return requests "
                "use prepare_return. These are read-only reviews, so call them "
                "BEFORE asking the user to confirm. Runtime shows the review and "
                "executes the approved operation; do not make a text-only review "
                "or submit the write again."
            )
        self.system_prompt = (
            INSTRUCTIONS + "\n\n" + scope + "\n\n<policy>\n"
            + self.environment.get_policy() + "\n</policy>"
        )
        if resume_output is not None:
            return
        save_json(self.output / "manifest.json", {
            "phase": output_group, "run_id": self.state.run_id, "commit": commit,
            "model": asdict(config), "max_model_calls": max_model_calls,
            "max_total_tokens": max_total_tokens,
            "initial_db_hash": self.initial_db_hash,
            "policy_sha256": hashlib.sha256(
                self.environment.get_policy().encode("utf-8"),
            ).hexdigest(),
            "protocol": ("official_orchestrator_toolflow" if output_group == "benchmark_runtime"
                         else "interactive_cli_not_official_benchmark" if retail_mode == "official"
                         else "toolflow_extended_retail_not_official_benchmark"),
            "retail_mode": retail_mode,
            "store_path": str(store_path) if store_path is not None else None,
            "runtime_revision": RUNTIME_REVISION,
            "restart_resume_supported": (
                retail_mode == "extended" and store_path is not None
            ),
            "orchestrator": "langgraph",
            "disabled_tools": {"get_item_details": "pinned upstream _get_item defect"},
            "internal_tools": list(self.preparations),
            "enhanced_validation": enhanced_validation, "recovery": recovery,
            "max_repairs": self.repair_limit,
            "system_prompt": self.system_prompt,
        })
        self.event("run_started", {"run_id": self.state.run_id})

    def export_snapshot(self) -> dict[str, Any]:
        """保存恢复所需的会话和 Guard 证据，不序列化连接或密钥。"""
        session = asdict(self.state)
        session.pop("messages")
        evidence = deepcopy({
            key: value for key, value in vars(self.guard).items()
            if key not in {"environment", "definitions", "pending"}
        })
        for name in ("catalog_ids", "attempted_writes"):
            evidence[name] = sorted(evidence[name])
        evidence["pending"] = (
            asdict(self.guard.pending) if self.guard.pending else None
        )
        return {
            "session": session, "guard": evidence,
            "messages": [m.model_dump(mode="json") for m in self.state.messages],
            "provider_history": deepcopy(self.provider_history),
            "seen_call_ids": sorted(self.seen_call_ids),
        }

    def restore_snapshot(self, snapshot: dict[str, Any]) -> None:
        """从图检查点恢复程序状态；业务数据仍以当前 SQLite 为准。"""
        if snapshot["session"]["run_id"] != self.state.run_id:
            raise ValueError("checkpoint run_id mismatch")
        self.state = SessionState(**snapshot["session"])
        types = {"user": UserMessage, "assistant": AssistantMessage,
                 "tool": ToolMessage}
        self.state.messages = [
            types[m["role"]].model_validate(m) for m in snapshot["messages"]
        ]
        evidence = snapshot["guard"]
        for key in vars(self.guard).keys() - {"environment", "definitions"}:
            # 旧 v4 快照仍有完整用户历史，可用新规则重新构造需求状态。
            value = deepcopy(evidence.get(key, {}) if key == "exchange_intents"
                             else evidence[key])
            if key in {"catalog_ids", "attempted_writes"}:
                value = set(value)
            elif key == "pending" and value is not None:
                value = Proposal(**value)
            setattr(self.guard, key, value)
        self.provider_history = deepcopy(snapshot["provider_history"])
        self.seen_call_ids = set(snapshot["seen_call_ids"])

    @classmethod
    def resume(
        cls, project_root: Path, run_id: str, *, output_group: str = "cli",
        config: ModelConfig | None = None,
    ) -> RetailRuntime:
        """重建指定原会话，读取检查点但不自动执行其中的写入。

        Parameters
        ----------
        project_root : Path
            项目根目录。
        run_id : str
            原会话的 32 位十六进制编号。
        output_group : str
            由可信入口指定的日志分组，Web 固定为 web。
        config : ModelConfig | None
            可选的现有服务配置，必须与原会话一致。
        """
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise ValueError("无效的 run_id")
        output = project_root.resolve() / "runs" / output_group / run_id
        if not (output / "manifest.json").is_file():
            raise ValueError("找不到原会话，请核对 run_id 和入口")
        manifest = json.loads((output / "manifest.json").read_text("utf-8"))
        if (manifest["retail_mode"] != "extended"
                or not manifest.get("restart_resume_supported")
                or manifest["runtime_revision"] != RUNTIME_REVISION):
            raise ValueError("仅能恢复当前版本创建的持久化 extended 会话")
        stored = ModelConfig(**manifest["model"])
        if config is not None and config != stored:
            raise ValueError("恢复必须使用原会话的模型配置")
        store = Path(manifest["store_path"])
        if not store.is_file() or not (output / "graph.sqlite3").is_file():
            raise ValueError("恢复所需的原数据库或检查点不存在")
        runtime = cls(
            project_root, stored, manifest["max_model_calls"],
            manifest["max_total_tokens"], retail_mode="extended",
            store_path=store, output_group=output_group,
            enhanced_validation=manifest["enhanced_validation"],
            max_repairs=manifest["max_repairs"], resume_output=output,
        )
        runtime.initial_db_hash = manifest["initial_db_hash"]
        flow = runtime._get_flow()
        flow.load_checkpoint()
        runtime.restore_snapshot(flow.snapshot["runtime_snapshot"])
        runtime.event("run_restored", {"run_id": run_id,
                                      "next_nodes": list(flow.next_nodes)})
        return runtime

    def event(self, kind: str, data: dict[str, Any]) -> None:
        """追加一条不可变的事件快照，并持久化当前状态。"""
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "event": kind, "data": data,
        }
        with (self.output / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.checkpoint()

    def checkpoint(self) -> None:
        """即使在出错或中断之前，也保存官方消息与状态。"""
        save_json(self.output / "messages.json", [
            message.model_dump(mode="json") for message in self.state.messages
        ])
        save_json(self.output / "model_history.json", self.provider_history)
        summary = asdict(self.state)
        summary.pop("messages")
        summary["identity_state"] = self.guard.identity_summary()
        backend = self.config.backend
        summary["model_backend"] = backend
        summary["api_fee"] = 0.0 if backend == "local" else None
        summary["api_fee_status"] = (
            "local_no_api_charge" if backend == "local" else "not_estimated"
        )
        summary["orchestrator"] = "langgraph"
        summary["business_success"] = "requires_independent_verification"
        save_json(self.output / "summary.json", summary)

    def receive(self, content: str) -> bool:
        """向当前活动会话追加一条真实的操作员/用户消息。"""
        if self.state.status != "waiting_user":
            raise ValueError("expected a non-empty user message while waiting")
        content = clean_input(content)
        previous_proposal = self.guard.pending
        confirmed = self.guard.receive(content)
        message = UserMessage(role="user", content=content)
        self.state.messages.append(message)
        self.provider_history.append(provider_message(message))
        if confirmed:
            proposal = self.guard.pending
            self.provider_history.append(
                {
                    "role": "system",
                    "content": (
                        "Runtime: the user explicitly confirmed the immediately preceding "
                        "review. Runtime will execute this stored operation after a fresh "
                        "authorization check; do not propose it again: "
                        f"{proposal.name} "
                        + json.dumps(proposal.arguments, ensure_ascii=False)
                    ),
                }
            )
        elif previous_proposal is not None:
            self.provider_history.append(
                {
                    "role": "system",
                    "content": (
                        "The previous write proposal was NOT approved and is invalidated. "
                        "Do not execute it or repeat the unchanged proposal merely because "
                        "the user declined. Interpret their correction, or ask for clarification."
                    ),
                }
            )
        self.state.turn_repairs = 0
        self.state.recovery_action = None
        self.state.status = "running"
        self.event("user_message", message.model_dump(mode="json"))
        if previous_proposal is not None:
            self.event(
                "confirmation_reply",
                {
                    "accepted": confirmed,
                    "name": previous_proposal.name,
                    "fingerprint": previous_proposal.fingerprint,
                },
            )
        return confirmed

    def _request(
        self, *, verified_result: dict[str, Any] | None = None
    ) -> AssistantMessage:
        """记录一次真实的 provider 请求及其未经修改的响应。"""
        if self.state.status != "running":
            raise RuntimeError("decide requires a running session")
        if self.state.model_calls >= self.max_model_calls:
            raise RuntimeError("run model-call budget exhausted")
        if self.state.total_tokens + self.config.max_tokens > self.max_total_tokens:
            raise RuntimeError("run token budget exhausted")
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.provider_history)
        messages.append({"role": "system", "content": (
            "Trusted runtime state (observed evidence only): "
            + json.dumps({
                "authenticated_user_id": self.guard.user_id,
                "identity_state": self.guard.identity_summary(),
                "identity_input_from_user": self.guard.identity_input() if not self.guard.user_id else None,
                "profile_read": self.guard.profile is not None,
                "current_exchange_scope": {
                    order_id: {
                        "included": sorted(self.guard.requested_items(order)),
                        "excluded": self.guard.exchange_intents[order_id]["excluded"],
                        "uncertain": self.guard.exchange_intents[order_id]["uncertain"],
                    } for order_id, order in self.guard.orders.items()
                },
                "orders_read": list(self.guard.orders),
                "observed_orders": [
                    {"order_id": order_id, "status": order["status"],
                     "item_quantities": dict(Counter(item["item_id"] for item in order["items"]))}
                    for order_id, order in self.guard.orders.items()
                ],
                "product_catalogs_read": list(self.guard.products),
                "named_exchange_items_from_user": {
                    order_id: sorted(self.guard.requested_items(order))
                    for order_id, order in self.guard.orders.items()
                },
                "exact_write_confirmed": self.guard.confirmed is not None,
            })
            + ". Only an untried identity candidate is actionable. If identity_state "
            "is needs_user_input, ask for corrected identity information and do not call tools. "
            "If unauthenticated and identity_input_from_user is present, call "
            "that native authentication tool now. Otherwise ask for email or first "
            "name + last name + ZIP for retail requests. After authentication, use get_user_details to "
            "retrieve orders and payment methods. Inspect required product catalogs "
            "before choosing variants. Do not end with 'please wait' or a promise "
            "to check tools. For exchange use the read-only prepare_exchange "
            "tool when ready: runtime will show its complete review and collect "
            "confirmation. Do not ask "
            "for a separate model-authored confirmation first."
        )})
        self.state.model_calls += 1
        number = self.state.model_calls
        self.event("model_started", {"number": number})
        extended = getattr(self, "retail_mode", "official") == "extended"
        visible_tools = self.tools if self.guard.user_id else [
            tool for tool in self.tools if tool.name.startswith("find_user_id_by_")
            or tool.name == "transfer_to_human_agents"
            or (extended and tool.name in {"register_account", "list_all_product_types", "get_product_details"})
        ]
        schemas = [tool.openai_schema for tool in visible_tools]
        if self.guard.user_id and not self.guard.confirmed:
            schemas.append(prepare_exchange_schema(self.tools))
        if extended:
            for preview, name in (("prepare_registration", "register_account"),
                                  ("prepare_purchase", "place_order")):
                if self.guard.confirmed or (name == "place_order" and not self.guard.user_id):
                    continue
                if name == "register_account" and self.guard.user_id:
                    continue
                source = next(tool for tool in self.tools if tool.name == name)
                schema = deepcopy(source.openai_schema)
                schema["function"]["name"] = preview
                schema["function"]["description"] = (
                    f"Read-only runtime preview for {name}. Use BEFORE asking for "
                    "confirmation. Produces a grounded review without changing data. "
                    "After explicit user approval, runtime executes the exact stored "
                    "operation and verifies it. Do not submit that write again."
                )
                schemas.append(schema)
            if self.guard.user_id and not self.guard.confirmed:
                for preview, name in (
                    ("prepare_cancellation", "cancel_pending_order"),
                    ("prepare_return", "return_delivered_order_items"),
                ):
                    source = next(tool for tool in self.tools if tool.name == name)
                    schema = deepcopy(source.openai_schema)
                    schema["function"]["name"] = preview
                    schema["function"]["description"] = (
                        f"Read-only runtime review for {name}. Does NOT write "
                        "business data. Call after reading order/profile, before "
                        "asking the user to confirm. Runtime displays exact "
                        "parameters and waits for approval, then commits once."
                    )
                    schemas.append(schema)
            messages.append({"role": "system", "content": (
                "Extended mode: registration is supported before authentication. "
                "Ask for missing registration fields, or call prepare_registration "
                "when complete. Never demand an existing account to register. "
                "For explicit registration requests do not call authentication "
                "first, even if identity fields are present. "
                "A newly registered user is already authenticated. Purchase uses "
                "prepare_purchase for confirmation and place_order to commit."
            )})
        if self.guard.needs_identity_input():
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "The identity lookup returned no matching account. The failed input is not usable "
                        "evidence for another query. Ask the user to correct their email or provide real "
                        "name and ZIP, in their language. Do not invent identity fields or report a system "
                        "failure. Wait for the user's answer."
                    ),
                }
            )
        if verified_result is not None:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "The approved simulated operation has ALREADY executed and its "
                        "readback matched. Write only a concise user-facing final reply in "
                        "the user's language using these verified facts. Do not call tools, "
                        "ask for confirmation again, repeat the write, invent amounts, or "
                        "claim real-world payment, refund, delivery or shipment completion. "
                        + json.dumps(verified_result, ensure_ascii=False)
                    ),
                }
            )
        tool_inventory = {"role": "system", "content": (
            "Tools available for THIS request (the list may expand after "
            "authentication): "
            + json.dumps([schema["function"]["name"] for schema in schemas])
            + ". Use this current list, not an earlier turn's restricted list. "
            "Do not claim a tool is missing when listed here. For supported "
            "account/order requests inspect user/order details before deciding "
            "whether human transfer is necessary."
        )}
        if verified_result is None:
            messages.append(tool_inventory)
        body = self.model.build_request(messages, schemas)
        if self.guard.needs_identity_input() or verified_result is not None:
            body["tool_choice"] = "none"
        save_json(self.output / "provider" / f"{number:03}.request.json", body)
        raw, elapsed = self.model.complete(body)
        save_json(self.output / "provider" / f"{number:03}.response.json", raw)
        self.state.model_seconds += elapsed
        usage = raw.get("usage") or {}
        self.state.total_tokens += usage.get("total_tokens", 0)
        self.event(
            "model_finished",
            {
                "number": number,
                "seconds": elapsed,
                "usage": usage,
            },
        )
        if self.state.total_tokens > self.max_total_tokens:
            raise RuntimeError("provider usage exceeded run token budget")
        return parse_response(
            raw,
            api_fee=0.0 if self.config.backend == "local" else None,
        )

    def _say(self, content: str, source: str) -> AssistantMessage:
        """记录一条由运行时撰写的消息，并标注明确来源。"""
        message = AssistantMessage(role="assistant", content=content)
        self.state.messages.append(message)
        self.provider_history.append(provider_message(message))
        self.state.status = "waiting_user"
        self.event("assistant_message", {
            "source": source, "message": message.model_dump(mode="json"),
        })
        return message

    def _get_flow(self) -> ToolFlowGraph:
        """延迟构建同一张 LangGraph，便于隔离环境初始化与编排。"""
        from .graph import ToolFlowGraph
        if not hasattr(self, "flow"):
            self.flow = ToolFlowGraph(self)
        return self.flow

    def run_turn(
        self, content: str, *,
        on_node: Callable[[str, dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> AssistantMessage | None:
        """CLI 和 Web 的统一入口：由图驱动到下一次等待用户。"""
        return self._get_flow().run_user(content, on_node=on_node, should_stop=should_stop)

    def decide(self) -> AssistantMessage:
        """逐步学习接口：让同一张图运行到一个合法提议，不执行工具。"""
        guard = getattr(self, "guard", None)
        approved = (
            guard is not None
            and guard.confirmed is not None
            and guard.pending is not None
        )
        if not approved and self.state.model_calls >= self.max_model_calls:
            raise RuntimeError("run model-call budget exhausted")
        from .graph_state import FlowState

        flow = self._get_flow()
        flow._run(
            FlowState(
                entry="confirmed_call" if approved else "model",
                mode="decision",
                candidate=None,
                error=None,
                is_readback=False,
            ),
            "decision",
        )
        return flow.last_assistant()

    def execute(self, message: AssistantMessage) -> ToolMessage:
        """逐步学习接口：由图执行刚批准的一个调用及必要的写后回查。"""
        if self.state.status != "waiting_tool" or not message.tool_calls:
            raise RuntimeError("there is no pending tool call")
        if message is not self.state.messages[-1]:
            raise RuntimeError("tool request is not the latest accepted decision")
        from .graph_state import FlowState
        result = self._get_flow()._run(FlowState(
            entry="authorize", mode="execution", candidate=message.model_dump(mode="json"),
            call=message.tool_calls[0].model_dump(mode="json"), is_readback=False,
        ), "execution")
        return ToolMessage.model_validate(result["execution_result"])

    def record_tool_error(self, call: ToolCall, response: ToolMessage) -> None:
        """共享执行后错误分流，用户信息缺失不计为模型连续修正失败。

        Parameters
        ----------
        call : ToolCall
            实际执行过的调用。
        response : ToolMessage
            已记录并传给守卫观察的官方结果。
        """
        decision = classify_tool_error(call, response, self.guard)
        self.state.recovery_action = decision.action
        self.state.turn_repairs = self.state.turn_repairs + 1 if decision.action == "repair" else 0
        feedback = {"code": decision.code, "call_id": call.id, "detail": response.content,
                    "next_action": decision.action, "recovery": decision.instruction}
        self.provider_history.append({"role": "system", "content": json.dumps(feedback)})
        self.event("tool_error_classified", feedback)
        self.event("recovery_decision", {"code": decision.code, "next_action": decision.action})
        if self.state.turn_repairs >= getattr(self, "repair_limit", DEFAULT_MAX_REPAIRS):
            self._say("当前步骤多次修正仍未成功，请补充信息或调整需求；失败记录已保存。", "runtime_recovery_pause")

    def _verified_receipt(
        self, write: ToolCall, data: dict[str, Any]
    ) -> AssistantMessage:
        """仅在图的回查节点验证成功后，生成基于事实的模拟业务回执。"""
        return self._say(
            self._verified_receipt_text(write, data), "runtime_verified_receipt"
        )

    def _verified_receipt_text(self, write: ToolCall, data: dict[str, Any]) -> str:
        """组装已核验的事实文本，供模型回复和失败兜底共同使用。"""
        profile = write.name == "register_account" or (
            "order_id" not in write.arguments and write.name != "place_order"
        )
        content = f"模拟数据库操作已提交并回查一致：{write.name}。"
        if write.name == "register_account":
            content += f"账号 {data['user_id']}，邮箱 {data['email']}；已自动进入该账号会话，测试支付方式已创建。"
        if not profile:
            content += f"订单 {data['order_id']}，当前状态：{data['status']}。"
        if write.name == "place_order":
            total = data["payment_history"][0]["amount"]
            content += f"共 {len(data['items'])} 件，总价 USD ${total:.2f}；模拟支付，不实际扣款。"
        difference = data.get("exchange_price_difference")
        if difference is not None:
            direction = (
                "退回" if difference < 0 else "补付" if difference > 0 else "无需补退"
            )
            content += f"差价 ${difference:.2f}，{direction} ${abs(difference):.2f}；方式 {data['exchange_payment_method_id']}。"
        content += "这是模拟系统中的申请/更新结果。"
        return content

    def close(self, reason: str) -> None:
        """持久化最终数据库与停止原因，但不声称任务成功。"""
        self.state.status = "failed" if reason.endswith("error") else "stopped"
        self.state.stop_reason = reason
        save_json(
            self.output / "final_db.json",
            self.environment.tools.db.model_dump(mode="json"),
        )
        self.event("run_stopped", {"reason": reason})
