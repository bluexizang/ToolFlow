"""可控时序的客服竞态演练。用真实事务验证结果，只替换外部模型和故障时机。"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from typing import Any
from unittest.mock import patch

import httpx

from ..agent import CustomerServiceAgent
from ..drafter import DrafterConfig
from ..engine import AfterSalesEngine
from ..models import (
    CatalogChange,
    DraftProposal,
    PaymentEvent,
    ProposalItem,
    WorkbenchError,
)
from ..sandbox import Sandbox
from ..seed import seed_demo_data
from ..store import Database, Store

Record = dict[str, Any]


def require(condition: bool, message: str) -> None:
    """实验判定不受解释器优化开关影响。"""
    if not condition:
        raise AssertionError(message)


def expect(code: str, operation: Callable[[], Any]) -> None:
    """要求业务拒绝类型精确匹配，避免把任意异常当成成功。"""
    try:
        operation()
    except WorkbenchError as error:
        require(error.code == code, f"期望 {code}，实际为 {error.code}")
        return
    raise AssertionError(f"预期拦截 {code}，实际未拦截")


class Experiment:
    """一份独立数据、一个客服、一个并发操作方。"""

    def __init__(self, store: Database) -> None:
        self.engine = AfterSalesEngine(store)
        self.agent = CustomerServiceAgent(self.engine)
        self.shop = Sandbox(store)
        self.trace: list[str] = []
        seed_demo_data(store, self.engine)
        self.initial_stock = {
            s["sku_id"]: s["available_qty"] for s in self.engine.list_skus()
        }

    def observe(self) -> Record:
        """从同一数据库快照读取证据，将真实余额与库存流水独立汇总。"""
        with self.engine.store.connect() as conn:
            inventory = []
            rows = conn.execute(
                "SELECT s.sku_id, s.available_qty, SUM(m.delta) AS delta "
                "FROM inventory_skus s LEFT JOIN inventory_movements m ON s.sku_id = m.sku_id "
                "GROUP BY s.sku_id, s.available_qty ORDER BY s.sku_id"
            )
            for row in rows:
                before = self.initial_stock[row["sku_id"]]
                if row["delta"] is not None or before != row["available_qty"]:
                    inventory.append(
                        {
                            "sku_id": row["sku_id"],
                            "before": before,
                            "after": row["available_qty"],
                            "recorded_delta": row["delta"] or 0,
                            "balanced": before + (row["delta"] or 0)
                            == row["available_qty"],
                        }
                    )
            counters = dict(
                conn.execute(
                    "SELECT (SELECT COUNT(*) FROM idempotency_receipts) AS receipts, "
                    "(SELECT COUNT(*) FROM pending_readbacks) AS pending_checks, "
                    "(SELECT COUNT(*) FROM ticket_state WHERE status = 'needs_reconciliation') "
                    "AS manual_reviews, "
                    "(SELECT COUNT(*) FROM audit_events WHERE event_type = 'idempotent_replay') "
                    "AS replays, "
                    "(SELECT COUNT(*) FROM audit_events WHERE event_type = 'execution_conflict') "
                    "AS conflicts"
                ).fetchone()
            )
            ledger = [
                dict(row)
                for row in conn.execute(
                    "SELECT kind, amount_cents, status FROM refund_ledger ORDER BY created_at, kind"
                )
            ]
        return {**counters, "inventory": inventory, "ledger": ledger}

    def sku(self, sku_id: str) -> Record:
        return next(s for s in self.engine.list_skus() if s["sku_id"] == sku_id)

    def change(self, sku_id: str, **changes: Any) -> None:
        version = self.sku(sku_id)["version"]
        self.shop.change_sku(
            sku_id,
            CatalogChange(
                event_id=f"change:{sku_id}:{version}",
                expected_version=version,
                **changes,
            ),
        )

    def confirm(self, prop: Record) -> Record:
        return self.agent.execute(
            prop["ticket_id"],
            prop["proposal_id"],
            idempotency_key=f"demo:{prop['proposal_id']}",
            expected_params_hash=prop["params_hash"],
            supervisor_approved=True,
        )

    def proposal(self, tid: str) -> Record:
        return self.engine.get_ticket_detail(tid)["active_proposal"]

    def delayed_model(self, *, takeover: bool) -> None:
        """模型读取快照后暂停。另一执行者写入成功才释放模型。"""
        started, release = Event(), Event()
        tid = "TK-1002"

        def model(request: httpx.Request) -> httpx.Response:
            messages = json.loads(request.content)["messages"]
            if messages[-1]["role"] == "user":
                query = {
                    "id": "order",
                    "type": "function",
                    "function": {"name": "get_order", "arguments": "{}"},
                }
                return httpx.Response(
                    200, json={"choices": [{"message": {"tool_calls": [query]}}]}
                )
            require(messages[-1].get("tool_call_id") == "order", "未收到订单查询结果")
            require(
                json.loads(messages[-1]["content"])["status"] == "pending_shipment",
                "订单状态错误",
            )
            started.set()
            require(release.wait(15), "模拟模型等待超时")
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"action":"cancel_order"}'}}]
                },
            )

        cfg = DrafterConfig(base_url="http://127.0.0.1/mock", model="offline")
        agent = CustomerServiceAgent(
            self.engine, cfg, transport=httpx.MockTransport(model)
        )
        old = self.proposal(tid)
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(agent.plan, tid)
            try:
                require(started.wait(15), "模型未到达同步点")
                self.trace.append("模型已收到订单查询结果，尚未返回草案")
                if takeover:
                    ticket = self.engine.get_ticket_detail(tid)["ticket"]
                    self.engine.set_owner(tid, "human", ticket["revision"])
                    self.trace.append("人工接管并撤销待批方案")
                else:
                    self.engine.add_message(tid, "别取消了，照常发货。")
                    self.trace.append("客户撤回取消请求")
            finally:
                release.set()
            expect("STALE_CONTEXT", task.result)
        expect("PROPOSAL_NOT_PENDING", lambda: self.confirm(old))
        detail = self.engine.get_ticket_detail(tid)
        require(
            not detail["active_proposal"]
            and not detail["ledger"]
            and detail["order"]["status"] == "pending_shipment",
            "旧方案恢复或误取消",
        )
        if takeover:
            expect("HUMAN_TAKEOVER", lambda: self.agent.plan(tid))
        else:
            require(
                self.agent.plan(tid)["advice"]["action"] == "withdraw", "助手未识别撤回"
            )
        self.trace.append("旧结果被拒绝，订单保留，退款 0 元")

    def stock(self) -> None:
        sku = "SKU-KB-BLU"
        self.change(sku, stock_delta=1 - self.sku(sku)["available_qty"])
        prop = self.agent.plan("TK-1006")["active_proposal"]
        self.trace.append("客户要青轴，试算时剩最后 1 件")
        self.change(sku, stock_delta=-1)
        self.trace.append("另一买家先买走了青轴")
        expect("OUT_OF_STOCK", lambda: self.confirm(prop))
        case = self.engine.get_ticket_detail("TK-1006")
        require(
            not case["active_proposal"] and "茶轴" in case["advice"]["message"],
            "未提出同款可选规格",
        )
        require(
            self.sku(sku)["available_qty"] == 0
            and self.sku("SKU-KB-BRN")["available_qty"] == 2
            and case["order"]["version"] == 1,
            "发生未授权换货",
        )
        self.trace.append("取消旧方案，提出茶轴选项，等待客户确认")

    def reprice(self) -> None:
        prop = self.proposal("TK-1003")
        self.trace.append("台灯从白色换成深空灰，原报价补 20 元")
        self.change("SKU-LMP-GRY", unit_price_cents=29900)
        self.trace.append("商品调价，当前需要补 40 元")
        expect("QUOTE_CHANGED", lambda: self.confirm(prop))
        latest = self.proposal("TK-1003")
        require(
            latest["computed_charge_cents"] == 4000
            and latest["params_hash"] != prop["params_hash"]
            and latest["status"] == "pending"
            and not self.engine.list_ledger()
            and self.sku("SKU-LMP-GRY")["available_qty"] == 2,
            "未经确认套用新报价",
        )
        self.trace.append("新报价单独待批，未收款、未占库存")

    def shipment(self) -> None:
        prop = self.proposal("TK-1002")
        self.trace.append("客服准备取消待发货订单")
        self.shop.ship_order(prop["order_id"], prop["expected_order_version"])
        self.trace.append("仓库抢先完成发货")
        expect("ORDER_VERSION_CONFLICT", lambda: self.confirm(prop))
        case = self.engine.get_ticket_detail("TK-1002")
        require(
            case["order"]["status"] == "shipped"
            and not case["ledger"]
            and case["advice"]["action"] == "handoff",
            "发货状态被覆盖",
        )
        self.trace.append("旧取消请求已拦截，需人工核查物流")

    def timeout(self) -> None:
        """在写入 COMMIT 后中断返回，通过另一个调用核实结果。"""
        prop = self.proposal("TK-1002")
        actual = self.engine.execute_proposal

        def lose_response(stage: str) -> None:
            if stage == "after_commit":
                self.trace.append("退款已提交，响应在回读前丢失")
                raise TimeoutError

        def call(*args: Any, **kwargs: Any) -> Record:
            return actual(*args, **kwargs, fault_hook=lose_response)

        with patch.object(self.engine, "execute_proposal", side_effect=call) as submit:
            result = self.confirm(prop)
            require(submit.call_count == 1, "发生盲目重试")
        require(
            result["replayed"]
            and result["readback_verified"]
            and len(self.engine.list_ledger()) == 1
            and result["refund_cents"] == 25900,
            "原回执没有被正确恢复",
        )
        self.trace.append("按原操作键核实回执，实际退款 1 笔，共 259 元")

    def duplicate(self) -> None:
        prop = self.proposal("TK-1004")
        gate = Barrier(6, timeout=15)

        def execute(_index: int) -> Record:
            gate.wait()
            return self.confirm(prop)

        self.trace.append("6 个请求同时确认退回一把键盘")
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(execute, range(6)))
        require(
            sum(r["replayed"] for r in results) == 5
            and all(r["readback_verified"] for r in results)
            and len(self.engine.list_ledger()) == 1
            and len({r["refund_ledger_id"] for r in results}) == 1,
            "重复入账或返回未核验回执",
        )
        self.trace.append("1 次提交、5 次重放，全部返回同一笔已核对流水")

    def callbacks(self) -> None:
        prop = self.proposal("TK-1003")
        result = self.confirm(prop)
        require(result["ticket_status"] == "awaiting_payment", "补款前提前解决")
        deadline = datetime.fromisoformat(result["hold_expires_at"])
        self.trace.append("仅预留了台灯，等待补款 20 元")
        timeout = PaymentEvent(
            event_id="expiry",
            proposal_id=prop["proposal_id"],
            kind="expired",
            amount_cents=0,
        )
        self.shop.payment_event(timeout, at=deadline)
        self.trace.append("到期事件释放库存")
        paid = PaymentEvent(
            event_id="arrival",
            proposal_id=prop["proposal_id"],
            kind="paid",
            amount_cents=2000,
        )
        late_time = deadline + timedelta(seconds=1)
        self.shop.payment_event(paid, at=late_time)
        duplicate = self.shop.payment_event(paid, at=late_time)
        case = self.engine.get_ticket_detail("TK-1003")
        require(
            duplicate["replayed"]
            and case["ticket"]["status"] == "needs_reconciliation"
            and self.sku("SKU-LMP-GRY")["available_qty"] == 2
            and len(case["ledger"]) == 1
            and case["ledger"][0]["status"] == "succeeded"
            and not any(
                i["returned_qty"] or i["held_qty"] for i in case["order"]["items"]
            ),
            "乱序回调导致重复扣库存或漏记实款",
        )
        self.trace.append("到账回调迟到且重复，款项只记一次，转人工核对")

    def deadline_race(self) -> None:
        """截止时刻同时送达补款和扫描请求，不依赖哪个线程先取得锁。"""
        prop = self.proposal("TK-1003")
        result = self.confirm(prop)
        pid = prop["proposal_id"]
        cutoff = datetime.fromisoformat(result["hold_expires_at"])
        paid = PaymentEvent(
            event_id="arrival", proposal_id=pid, kind="paid", amount_cents=2000
        )
        self.trace.append("台灯预留 1 件，补差金额 20 元")
        gate = Barrier(2, timeout=15)

        def payment() -> Record:
            gate.wait()
            return self.shop.payment_event(paid, at=cutoff)

        def expire() -> int:
            gate.wait()
            return self.shop.expire_due(at=cutoff)

        with ThreadPoolExecutor(max_workers=2) as pool:
            incoming = pool.submit(payment)
            sweep = pool.submit(expire)
            callback = incoming.result()
            released = sweep.result()
        self.trace.append("补款与到期扫描在截止时刻并发执行，截止时刻按逾期处理")
        with self.engine.store.connect() as conn:
            releases = conn.execute(
                "SELECT COUNT(*) AS n FROM inventory_movements WHERE reason = 'release'"
            ).fetchone()["n"]
        case = self.engine.get_ticket_detail("TK-1003")
        require(
            callback["state"] == "late_payment"
            and releases == 1
            and case["ticket"]["status"] == "needs_reconciliation"
            and case["ticket"]["owner"] == "human"
            and self.sku("SKU-LMP-GRY")["available_qty"] == 2
            and len(case["ledger"]) == 1
            and case["ledger"][0]["status"] == "succeeded"
            and not any(
                x["held_qty"] or x["returned_qty"] for x in case["order"]["items"]
            ),
            "截止时刻重复释放、重复入账或错误换货",
        )
        source = "到期扫描" if released else "到账处理"
        self.trace.append(f"{source}释放库存 1 次，补款入账 1 次，暂停换货并转人工")

    def restart(self) -> None:
        """交易已提交，服务恢复时通过持久化队列找到未核对的回执。"""
        prop = self.proposal("TK-1002")

        def interrupt(stage: str) -> None:
            if stage == "after_commit":
                raise TimeoutError

        try:
            self.engine.execute_proposal(
                "TK-1002",
                prop["proposal_id"],
                idempotency_key="restart",
                expected_params_hash=prop["params_hash"],
                fault_hook=interrupt,
            )
        except TimeoutError:
            self.trace.append("退款已提交，核对前模拟中断")
        fresh = AfterSalesEngine(self.engine.store)
        require(fresh.dashboard()["verifying"] == 1, "核对前错误展示为已完成")
        self.trace.append("新引擎读到 1 条未核对的回执")
        require(
            fresh.recover_pending() == {"checked": 1, "verified": 1, "mismatches": 0}
            and fresh.recover_pending()["checked"] == 0
            and len(fresh.list_ledger()) == 1
            and fresh.get_ticket_detail("TK-1002")["ticket"]["status"] == "resolved",
            "未恢复原操作或多次提交",
        )
        self.trace.append("完成核对，再次扫描没有待处理记录，退款共 1 笔")

    def hold_change(self) -> None:
        prop = self.proposal("TK-1003")
        self.confirm(prop)
        self.trace.append("主管批准换货，库存已预留，尚未收到补款")
        self.engine.add_message("TK-1003", "不换了，先别发货。")
        self.trace.append("客户改口，暂停自动换货")
        paid = PaymentEvent(
            event_id="paid",
            proposal_id=prop["proposal_id"],
            kind="paid",
            amount_cents=2000,
        )
        self.shop.payment_event(paid)
        case = self.engine.get_ticket_detail("TK-1003")
        require(
            case["ticket"]["status"] == "needs_reconciliation"
            and case["ledger"][0]["status"] == "succeeded"
            and self.sku("SKU-LMP-GRY")["available_qty"] == 2
            and all(
                i["returned_qty"] == i["held_qty"] == 0 for i in case["order"]["items"]
            ),
            "补款到账后仍按撤回的意图换货",
        )
        self.trace.append("支付到达，记录补款并释放预留，交人工核对")

    def missing_movement(self) -> None:
        prop = self.agent.plan("TK-1006")["active_proposal"]
        self.trace.append("准备换货，指定在提交后、回读前注入异常")

        def corrupt(stage: str) -> None:
            if stage == "before_readback":
                with self.engine.store.connect(write=True) as conn:
                    conn.execute(
                        "UPDATE inventory_skus SET available_qty = available_qty - 1 "
                        "WHERE sku_id = 'SKU-KB-BLU'"
                    )
                self.trace.append("实验库中的库存无对应流水又减少 1 件")

        def execute() -> None:
            self.engine.execute_proposal(
                "TK-1006",
                prop["proposal_id"],
                idempotency_key="readback",
                expected_params_hash=prop["params_hash"],
                fault_hook=corrupt,
            )

        expect("READBACK_MISMATCH", execute)
        expect("READBACK_MISMATCH", execute)
        require(
            self.engine.dashboard()["needs_reconciliation"] == 1
            and self.sku("SKU-KB-BLU")["available_qty"] == 10,
            "未暂停或重复扣减",
        )
        self.trace.append("核对告警，重放仍然拦截，未再次执行")

    def readback(self) -> None:
        sku = "SKU-KB-BLU"
        ticket = self.engine.get_ticket_detail("TK-1004")
        item = ProposalItem(
            order_item_id=ticket["order"]["items"][0]["id"], qty=1, new_sku_id=sku
        )
        first = self.engine.save_proposal(
            "TK-1004", DraftProposal(action="exchange_items", items=[item])
        )["active_proposal"]
        second = self.agent.plan("TK-1006")["active_proposal"]

        def intervene(stage: str) -> None:
            if stage == "before_readback":
                self.trace.append("甲已扣 1 件，剩 11 件，尚未回读")
                self.confirm(second)
                self.trace.append("乙也合法扣 1 件，剩 10 件")

        result = self.engine.execute_proposal(
            "TK-1004",
            first["proposal_id"],
            idempotency_key="first",
            expected_params_hash=first["params_hash"],
            fault_hook=intervene,
        )
        require(
            result["readback_verified"]
            and self.sku(sku)["available_qty"] == 10
            and self.engine.dashboard()["needs_reconciliation"] == 0,
            "合法后继扣减被误报",
        )
        self.trace.append("甲按库存流水核对，两笔均通过")

    def changed_intent(self) -> None:
        self.engine.add_message(
            "TK-1006", "改主意了，只把机械键盘 87键换成茶轴 黑色RGB。"
        )
        prop = self.agent.plan("TK-1006")["active_proposal"]
        require(
            prop["params"]["items"][0]["new_sku_id"] == "SKU-KB-BRN"
            and prop["computed_charge_cents"] == 5000,
            "错误选中默认规格",
        )
        self.trace.append("从青轴改到茶轴，按茶轴重新试算补差 50 元")
        self.engine.add_message("TK-1002", "请问什么时候发货？")
        case = self.agent.plan("TK-1002")
        require(
            not case["active_proposal"]
            and case["advice"]["action"] == "answer"
            and case["order"]["status"] == "pending_shipment",
            "纯咨询错误生成交易",
        )
        self.trace.append("发货咨询只产生建议回复，没有取消订单")


@dataclass(frozen=True)
class Scenario:
    """一个可重复触发的事件调度。"""

    name: str
    run: Callable[[Experiment], None]


SCENARIOS = {
    "intent": Scenario("客户临时改口", lambda e: e.delayed_model(takeover=False)),
    "takeover": Scenario("人工接管", lambda e: e.delayed_model(takeover=True)),
    "stock": Scenario("最后一件被抢走", Experiment.stock),
    "price": Scenario("确认后调价", Experiment.reprice),
    "ship": Scenario("仓库抢先发货", Experiment.shipment),
    "timeout": Scenario("提交成功但响应丢失", Experiment.timeout),
    "restart": Scenario("重启后补查回执", Experiment.restart),
    "duplicate": Scenario("重复确认", Experiment.duplicate),
    "callbacks": Scenario("补款迟到与重复回调", Experiment.callbacks),
    "deadline": Scenario("补款与到期同时发生", Experiment.deadline_race),
    "hold": Scenario("预留后客户改口", Experiment.hold_change),
    "readback": Scenario("合法扣减交错回读", Experiment.readback),
    "missing": Scenario("库存变动缺少流水", Experiment.missing_movement),
    "scope": Scenario("目标规格与纯咨询", Experiment.changed_intent),
}


def run_scenarios(
    scenario: str = "all", *, postgres: dict[str, Any] | None = None
) -> Record:
    """各场景独立建库，汇总轨迹。失败时继续其他场景，调用方可据此设置退出码。"""
    selected = SCENARIOS if scenario == "all" else {scenario: SCENARIOS[scenario]}
    reports = []
    with TemporaryDirectory(prefix="tf-races-") as tmp:
        for name, case in selected.items():
            record: Record = {"id": name, "name": case.name, "trace": []}
            try:
                if postgres is None:
                    store: Database = Store(Path(tmp) / f"{name}.db")
                else:
                    from .postgres import PostgresStore

                    store = PostgresStore(postgres)
                exp = Experiment(store)
                record["trace"] = exp.trace
                try:
                    case.run(exp)
                finally:
                    record["evidence"] = exp.observe()
                observed = record["evidence"]
                require(observed["pending_checks"] == 0, "仍有未核对回执")
                unbalanced = [
                    r["sku_id"] for r in observed["inventory"] if not r["balanced"]
                ]
                require(
                    unbalanced == (["SKU-KB-BLU"] if name == "missing" else []),
                    "实物库存与流水的差异不符合场景预期",
                )
            except (AssertionError, WorkbenchError) as error:
                record.update(passed=False, error=str(error))
            except Exception as error:
                logging.getLogger(__name__).exception("演练 %s 中断", name)
                record.update(passed=False, error=f"演练中断 ({type(error).__name__})")
            else:
                record.update(passed=True)
            reports.append(record)
    return {
        "backend": "postgres" if postgres else "sqlite",
        "passed": all(r["passed"] for r in reports),
        "scenarios": reports,
    }
