"""校验模型历史与真实执行轨迹的不同表示，不使用真实模型。"""

from __future__ import annotations

import unittest

from run_cli import bootstrap

bootstrap()

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage
from toolflow.model import parse_response
from toolflow.runtime import provider_message
import test_langgraph as graph_tests


class ProviderHistoryTests(unittest.TestCase):
    """模型字段原样保留，程序调用不得伪装成模型的原生调用。"""

    def test_native_reasoning_is_preserved_without_changing_visible_reply(self) -> None:
        raw = graph_tests.raw_call("get_order_details", {"order_id": "#test"}, "native-call")
        raw["choices"][0]["message"]["reasoning_content"] = "测试用供应商协议字段"
        message = parse_response(raw)
        history = provider_message(message)
        self.assertEqual(history["reasoning_content"], "测试用供应商协议字段")
        self.assertEqual(history["tool_calls"][0]["id"], "native-call")
        self.assertNotIn("测试用供应商协议字段", message.content or "")
        self.assertEqual(message.raw_data, raw)

    def test_absent_reasoning_is_not_fabricated(self) -> None:
        message = parse_response(graph_tests.raw_text("已查询"))
        self.assertNotIn("reasoning_content", provider_message(message))

    def test_runtime_calls_and_results_are_observations_in_provider_history(self) -> None:
        for prefix in ("tf_confirmed_", "tf_readback_"):
            with self.subTest(prefix=prefix):
                call = ToolCall(id=prefix + "test", name="get_order_details", arguments={"order_id": "#test"})
                official = AssistantMessage(role="assistant", tool_calls=[call])
                reply = ToolMessage(role="tool", id=call.id, content='{"status":"delivered"}')
                for message in (official, reply):
                    history = provider_message(message)
                    self.assertEqual(history["role"], "system")
                    self.assertNotIn("tool_calls", history)
                    self.assertNotIn("reasoning_content", history)
                    self.assertIn(call.id, history["content"])
                # 官方执行轨迹仍是原本的 AssistantMessage/ToolMessage。
                self.assertEqual(official.tool_calls[0], call)
                self.assertEqual(reply.role, "tool")
