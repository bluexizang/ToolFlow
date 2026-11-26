"""在真实 extended 订单上检验需求变更、撤回、重新加入和持久化。"""

from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from run_cli import bootstrap

bootstrap()

from toolflow.commerce import CommerceEnvironment, CommerceGuard
from toolflow.validation import GuardError


class ExchangeIntentTests(unittest.TestCase):
    """不从标准动作构造用户需求，不调用模型。"""

    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.environment = CommerceEnvironment(Path(self.folder.name) / "retail.db")
        self.guard = CommerceGuard(self.environment)
        self.order = self.environment.tools.db.orders["#W6390527"].model_dump()
        self.guard.orders[self.order["order_id"]] = self.order
        self.lamp = next(x["item_id"] for x in self.order["items"] if x["name"] == "Desk Lamp")
        self.bottle = next(x["item_id"] for x in self.order["items"] if x["name"] == "Water Bottle")

    def request(self, text: str) -> set[str]:
        self.guard.receive(text)
        return self.guard.requested_items(self.order)

    def test_initial_multiple_items_are_not_silently_omitted(self) -> None:
        self.assertEqual(self.request("Exchange the desk lamp and water bottle."), {self.lamp, self.bottle})

    def test_english_withdrawal_replaces_previous_scope(self) -> None:
        self.request("Exchange the water bottle and desk lamp.")
        result = self.request("Please only exchange the desk lamp for now. Do not exchange or alter the water bottle.")
        self.assertEqual(result, {self.lamp})
        state = self.guard.exchange_intents[self.order["order_id"]]
        self.assertIn(self.bottle, state["excluded"])
        self.assertTrue(any(e["turn"] == 2 and e["action"] == "remove" for e in state["events"]))

    def test_chinese_withdrawal(self) -> None:
        self.assertEqual(self.request("水瓶和台灯都换。"), {self.lamp, self.bottle})
        self.assertEqual(self.request("这次只换台灯，水瓶暂时不换。"), {self.lamp})

    def test_can_add_an_item_back_explicitly(self) -> None:
        self.request("Exchange water bottle and desk lamp.")
        self.request("Do not exchange the water bottle.")
        self.assertEqual(self.request("Actually add the water bottle back."), {self.lamp, self.bottle})

    def test_removing_both_preserves_empty_scope(self) -> None:
        self.request("Exchange water bottle and desk lamp.")
        self.assertEqual(self.request("Don't exchange the water bottle or desk lamp."), set())

    def test_incidental_mention_does_not_restore_removed_item(self) -> None:
        self.request("Exchange desk lamp and water bottle.")
        self.request("Do not exchange the water bottle.")
        self.assertEqual(self.request("The water bottle is black."), {self.lamp})

    def test_keep_unchanged_removes_item(self) -> None:
        self.request("Exchange desk lamp and water bottle.")
        self.assertEqual(self.request("Keep the water bottle unchanged."), {self.lamp})

    def test_conditional_scope_needs_clarification(self) -> None:
        self.request("Maybe exchange the water bottle.")
        state = self.guard.exchange_intents[self.order["order_id"]]
        self.assertEqual(state["uncertain"], [self.bottle])
        self.assertEqual(self.request("Exchange the water bottle."), {self.bottle})
        self.assertFalse(state["uncertain"])

    def test_other_order_does_not_change_current_scope(self) -> None:
        self.request("Exchange desk lamp and water bottle.")
        self.assertEqual(self.request("For #OTHER only exchange the desk lamp."), {self.lamp, self.bottle})

    def test_repeated_checks_do_not_duplicate_events(self) -> None:
        self.request("Exchange desk lamp and water bottle.")
        state = self.guard.exchange_intents[self.order["order_id"]]
        before = len(state["events"])
        for _ in range(3):
            self.guard.requested_items(self.order)
        self.assertEqual(len(state["events"]), before)

    def test_withdrawn_item_cannot_be_silently_added_by_model(self) -> None:
        self.request("Exchange desk lamp and water bottle.")
        self.request("Only exchange the desk lamp. Do not exchange the water bottle.")
        with self.assertRaises(GuardError) as caught:
            self.guard.exchange_details({
                "order_id": self.order["order_id"],
                "item_ids": [self.lamp, self.bottle],
                "new_item_ids": ["different-lamp", "different-bottle"],
            })
        self.assertEqual(caught.exception.code, "WITHDRAWN_EXCHANGE_ITEM")

    def test_empty_scope_is_not_replaced_with_historical_request(self) -> None:
        self.request("Exchange desk lamp and water bottle.")
        self.request("Don't exchange the desk lamp or water bottle.")
        with self.assertRaises(GuardError) as caught:
            self.guard.exchange_details({
                "order_id": self.order["order_id"], "item_ids": [self.lamp],
                "new_item_ids": ["different-lamp"],
            })
        self.assertEqual(caught.exception.code, "EXCHANGE_SCOPE_UNCLEAR")
