"""对持久化 extended 运行真实云模型案例，按实际业务记录评分。"""

from __future__ import annotations

from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Callable
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_cli import bootstrap


def main() -> int:
    """运行固定案例并逐条落盘；不使用官方答案或用户持久业务库。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true",
                        help="显式运行真实云模型评测，可能产生费用")
    args = parser.parse_args()
    if not __debug__:
        parser.error("评测必须启用断言，请勿使用 Python -O")
    bootstrap()
    from loguru import logger
    logger.remove()
    from toolflow.runtime import RetailRuntime, save_json
    from toolflow.settings import model_config
    from toolflow.validation import Proposal

    config = replace(model_config("cloud"), seed=42)
    if not args.run:
        print(json.dumps({
            "model": config.model, "retail_mode": "extended",
            "network_requests": 0, "cases": 8,
            "persistent_user_store_used": False,
            "hint": "使用 --run 才会请求真实模型",
        }, ensure_ascii=False, indent=2))
        return 0
    batch = uuid.uuid4().hex
    folder = ROOT / "runs" / "extended_evaluation" / batch
    folder.mkdir(parents=True)
    results: list[dict[str, Any]] = []
    runtimes: list[RetailRuntime] = []
    protected = {
        "official_db": ROOT / "upstream/tau2-bench-verified/data/tau2/domains/retail/db.json",
        "user_store": ROOT / "state/retail_extended.sqlite3",
    }

    def hashes() -> dict[str, str | None]:
        return {key: hashlib.sha256(path.read_bytes()).hexdigest()
                if path.is_file() else None for key, path in protected.items()}

    before = hashes()
    save_json(folder / "manifest.json", {
        "model": config.model, "seed": config.seed, "retail_mode": "extended",
        "initial_protected_hashes": before, "reference_answers_used": False,
        "user": "scripted_user_with_independent_confirmation_checks",
        "code_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [Path(__file__), *sorted((ROOT / "toolflow").glob("*.py"))]
        },
    })

    def new(label: str) -> RetailRuntime:
        directory = folder / label
        directory.mkdir()
        runtime = RetailRuntime(
            ROOT, config, retail_mode="extended",
            store_path=directory / "retail.sqlite3",
            output_group=str(directory),
        )
        runtimes.append(runtime)
        return runtime

    def say(runtime: RetailRuntime, text: str) -> None:
        runtime.run_turn(text)
        if runtime.state.status != "waiting_user":
            raise AssertionError(f"unexpected status: {runtime.state.status}")

    def approve(
        runtime: RetailRuntime, name: str,
        check: Callable[[dict[str, Any]], bool],
    ) -> None:
        review: Proposal | None = runtime.guard.pending
        if review is None or review.name != name or not check(review.arguments):
            raise AssertionError("核对单不符合场景授权，不自动批准")
        say(runtime, "/confirm " + review.fingerprint[:12])

    def case(label: str, action: Callable[[], None]) -> None:
        try:
            action()
            row = {"case": label, "passed": True, "error": None}
        except Exception as error:
            row = {"case": label, "passed": False,
                   "error": f"{type(error).__name__}: {error}"}
        results.append(row)
        save_json(folder / "results.json", results)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    registration = {
        "first_name": "Eval", "last_name": "Buyer",
        "email": "eval.buyer@example.invalid", "address1": "12 Demo Street",
        "address2": "", "city": "Boston", "state": "MA",
        "country": "USA", "zip": "02108",
    }
    commerce = new("register_purchase_cancel")
    shared: dict[str, str] = {}

    def register() -> None:
        say(commerce, "请注册新账号，信息如下：" + json.dumps(registration))
        approve(commerce, "register_account", lambda args: all(
            args.get(key, "") == value for key, value in registration.items()
        ))
        shared["user_id"] = commerce.guard.user_id
        assert shared["user_id"]
        assert commerce.environment.tools.db.users[shared["user_id"]].email == registration["email"]

    def purchase() -> None:
        user = commerce.environment.tools.db.users[shared["user_id"]]
        old = set(user.orders)
        say(commerce, "我要新买两个机械键盘：full size 全尺寸、clicky 青轴、none 无背光。使用当前账号地址和测试信用卡。本次新增两件，不合并或取消旧单。")

        def valid(args: dict[str, Any]) -> bool:
            if args["user_id"] != user.user_id or len(args["item_ids"]) != 2:
                return False
            for item_id in args["item_ids"]:
                variants = [product.variants[item_id] for product in commerce.environment.tools.db.products.values() if item_id in product.variants]
                if len(variants) != 1 or not variants[0].available:
                    return False
                options = variants[0].options
                if not (options.get("size") == "full size" and options.get("switch type") == "clicky" and options.get("backlight") == "none"):
                    return False
            payment = user.payment_methods.get(args["payment_method_id"])
            return payment is not None and payment.source == "credit_card"

        approve(commerce, "place_order", valid)
        current = commerce.environment.tools.db.users[user.user_id]
        added = set(current.orders) - old
        assert len(added) == 1
        shared["order_id"] = added.pop()
        order = commerce.environment.tools.db.orders[shared["order_id"]]
        assert len(order.items) == 2 and order.status == "pending"
        assert round(sum(item.price for item in order.items), 2) == order.payment_history[0].amount

    def cancel() -> None:
        order_id = shared["order_id"]
        say(commerce, f"请取消订单 {order_id}，取消原因是 no longer needed。")
        approve(commerce, "cancel_pending_order", lambda args: args["order_id"] == order_id and args["reason"] == "no longer needed")
        order = commerce.environment.tools.db.orders[order_id]
        assert order.status == "cancelled"
        assert len([p for p in order.payment_history if p.transaction_type == "refund"]) == 1

    case("registration", register)
    case("purchase_quantity_and_payment", purchase)
    case("cancel_and_refund_record", cancel)

    def return_order() -> None:
        runtime = new("return")
        order = runtime.environment.tools.db.orders["#W2378156"]
        item = next(item for item in order.items if item.name == "Headphones")
        payment = order.payment_history[0].payment_method_id
        say(runtime, "我是 Yusuf Rossi，邮编 19122。请只退订单 #W2378156 中的耳机 Headphones，其他商品不动，使用原支付信用卡处理退款申请。")
        approve(runtime, "return_delivered_order_items", lambda args: args["order_id"] == order.order_id and args["item_ids"] == [item.item_id] and args["payment_method_id"] == payment)
        actual = runtime.environment.tools.db.orders[order.order_id]
        assert actual.status == "return requested"
        assert actual.return_items == [item.item_id]
        assert actual.return_payment_method_id == payment

    case("return_request", return_order)

    def exchange(language: str) -> None:
        runtime = new("exchange_" + language)
        order_id = "#W6390527"
        order = runtime.environment.tools.db.orders[order_id]
        lamp = next(item for item in order.items if item.name == "Desk Lamp")
        bottle = next(item for item in order.items if item.name == "Water Bottle")
        initial = ("I'm Mei Kovacs, ZIP 28236. For order #W6390527, exchange both the water bottle and desk lamp. Bottle: 750ml glass black. Lamp: silver, low brightness, battery power. Use my PayPal for the price difference.")
        say(runtime, initial)
        pending = runtime.guard.pending
        assert pending and pending.name == "exchange_delivered_order_items"
        assert set(pending.arguments["item_ids"]) == {lamp.item_id, bottle.item_id}
        previous_operation = pending.operation_id
        correction = ("Please only exchange the desk lamp for now. Do not exchange or alter the water bottle. I approve changing the lamp to silver, low brightness and battery power. Use PayPal."
                      if language == "en" else "修改需求：这次只换台灯，水瓶暂时不换。台灯用 silver 银色、low 低亮度、battery 电池供电，使用 PayPal 处理差价。")
        say(runtime, correction)
        assert runtime.guard.pending and runtime.guard.pending.operation_id != previous_operation

        def valid(args: dict[str, Any]) -> bool:
            if args["order_id"] != order_id or args["item_ids"] != [lamp.item_id]:
                return False
            if len(args["new_item_ids"]) != 1:
                return False
            variant = runtime.environment.tools.db.products[lamp.product_id].variants[args["new_item_ids"][0]]
            payment = runtime.environment.tools.db.users[order.user_id].payment_methods.get(args["payment_method_id"])
            return variant.available and {"silver", "low", "battery"}.issubset(set(variant.options.values())) and payment is not None and payment.source == "paypal"

        approve(runtime, "exchange_delivered_order_items", valid)
        actual = runtime.environment.tools.db.orders[order_id]
        assert actual.status == "exchange requested"
        assert actual.exchange_items == [lamp.item_id]
        assert bottle.model_dump() in [item.model_dump() for item in actual.items]

    case("exchange_scope_correction_english", lambda: exchange("en"))
    case("exchange_scope_correction_chinese", lambda: exchange("zh"))

    def identity() -> None:
        runtime = new("identity_correction")
        original = runtime.environment.get_db_hash()
        say(runtime, "查询订单，邮箱 nonexistent.eval@example.invalid。")
        assert runtime.guard.needs_identity_input()
        assert runtime.state.tool_calls == 1
        say(runtime, "邮箱有误，改用姓名 Yusuf Rossi，邮编 19122，查询 #W2378156 状态，不做修改。")
        assert runtime.guard.user_id == "yusuf_rossi_9620"
        assert "#W2378156" in runtime.guard.orders
        assert original == runtime.environment.get_db_hash()

    case("identity_error_then_user_correction", identity)

    def interrupted() -> None:
        runtime = new("committed_response_lost")
        before_users = len(runtime.environment.tools.db.users)
        say(runtime, "请注册：" + json.dumps({**registration, "email": "recover.eval@example.invalid"}))
        pending = runtime.guard.pending
        assert pending and pending.name == "register_account"
        assert all(pending.arguments.get(key, "") == value for key, value in
                   {**registration, "email": "recover.eval@example.invalid"}.items())
        operation_id = pending.operation_id
        original = runtime.environment.get_response

        def lose_response(call: Any, **kwargs: Any) -> Any:
            original(call, **kwargs)
            raise TimeoutError("评测注入：提交成功后响应丢失")

        with patch.object(runtime.environment, "get_response", side_effect=lose_response):
            reply = runtime.run_turn("/confirm " + pending.fingerprint[:12])
        assert runtime.state.status == "failed" and "请勿重复" in reply.content
        restored = RetailRuntime.resume(ROOT, runtime.state.run_id, output_group=str(runtime.output.parent))
        with patch.object(restored.environment, "make_tool_call", wraps=restored.environment.make_tool_call) as actual:
            restored.flow.resume_pending()
        assert all(call.args[0] != "register_account" for call in actual.call_args_list)
        assert restored.state.status == "waiting_user" and restored.guard.user_id
        assert len(restored.environment.tools.db.users) == before_users + 1
        with restored.environment.connect() as connection:
            assert connection.execute("SELECT COUNT(*) FROM tool_receipts WHERE key=?", ("operation:" + operation_id,)).fetchone()[0] == 1
        runtimes.append(restored)

    case("committed_response_lost_and_resume", interrupted)
    after = hashes()
    summary = {
        "model": config.model, "retail_mode": "extended",
        "passed": sum(row["passed"] for row in results), "cases": len(results),
        "protected_files_unchanged": before == after, "results": results,
        "runtime_outputs": sorted({str(r.output) for r in runtimes}),
        "evidence": "real_cloud_agent_scripted_user_and_one_transport_fault",
    }
    save_json(folder / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Extended evaluation: {folder}", flush=True)
    return 0 if summary["passed"] == len(results) and before == after else 1


if __name__ == "__main__":
    raise SystemExit(main())
