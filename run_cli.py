"""ToolFlow 命令行管理工具：初始化数据、导入 CSV、查看/批准工单、并发压测。"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from run_web import ROOT, bootstrap


def main() -> int:
    bootstrap()
    from toolflow import CustomerServiceAgent, WorkbenchError
    from toolflow.engine import AfterSalesEngine
    from toolflow.lab.scenarios import SCENARIOS, run_scenarios
    from toolflow.lab.stress import stress
    from toolflow.seed import import_tickets_csv, seed_demo_data
    from toolflow.store import Store

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "state/after_sales.sqlite3")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("seed", help="在空库中写入演示 SKU、订单与售后工单")
    sub.add_parser("dashboard", help="查看工作台汇总指标")

    ls = sub.add_parser("list", help="列出售后工单")
    ls.add_argument("--status", default="all")
    ls.add_argument("--risk", default="all")

    imp = sub.add_parser("import", help="从 CSV 文件批量导入售后工单")
    imp.add_argument("csv_file", type=Path)

    for name, help_text in [
        ("detail", "显示工单和当前报价的完整指纹"),
        ("plan", "使用离线规则分析对话，仅保存建议或待批方案"),
    ]:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("ticket_id")

    sub.add_parser("recover", help="核对上次提交后中断的操作，不重发交易")
    for name, help_text in [
        ("approve", "确认指定指纹并执行模拟操作"),
        ("receipt", "核对原操作回执，不重新执行"),
    ]:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("ticket_id")
        command.add_argument("proposal_id")
        command.add_argument("--idempotency-key", required=True)
        command.add_argument("--expected-params-hash", required=True)
        if name == "approve":
            command.add_argument(
                "--supervisor", action="store_true", help="模拟主管批准"
            )

    st = sub.add_parser("stress", help="在临时库中运行真并发抢库存与防超退压测")
    st.add_argument("--concurrency", type=int, default=50)
    st.add_argument("--stock", type=int, default=10)

    races = sub.add_parser("races", help="运行可控的独立竞态演练")
    races.add_argument("--scenario", choices=["all", *SCENARIOS], default="all")
    for command in [st, races]:
        command.add_argument(
            "--backend", choices=["sqlite", "postgres"], default="sqlite"
        )

    args = parser.parse_args()
    if args.cmd in {"stress", "races"}:
        if args.cmd == "stress" and not (
            1 <= args.stock <= 1_000_000 and 1 <= args.concurrency <= 500
        ):
            parser.error("库存须在 1 到 1000000 之间，请求数须在 1 到 500 之间")
        if args.backend == "postgres":
            from toolflow.lab.postgres import PostgresStore, temporary_postgres

            with temporary_postgres() as pg:
                if args.cmd == "races":
                    report = run_scenarios(args.scenario, postgres=pg)
                else:
                    report = stress(
                        PostgresStore(pg),
                        concurrency=args.concurrency,
                        stock=args.stock,
                    )
        elif args.cmd == "races":
            report = run_scenarios(args.scenario)
        else:
            with tempfile.TemporaryDirectory(prefix="tf-cli-stress-") as tmp:
                report = stress(
                    Store(Path(tmp) / "stress.sqlite3"),
                    concurrency=args.concurrency,
                    stock=args.stock,
                )
        report["backend"] = args.backend
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["passed"] else 1

    store = Store(args.db)
    engine = AfterSalesEngine(store)
    agent = CustomerServiceAgent(engine)
    result: Any
    try:
        if args.cmd == "seed":
            result = {"seeded": seed_demo_data(store, engine), "db": str(store.path)}
        elif args.cmd == "dashboard":
            result = engine.dashboard()
        elif args.cmd == "list":
            result = engine.list_tickets(status=args.status, risk_level=args.risk)
        elif args.cmd == "import":
            result = import_tickets_csv(
                engine, args.csv_file.read_text(encoding="utf-8")
            )
        elif args.cmd == "detail":
            result = engine.get_ticket_detail(args.ticket_id)
        elif args.cmd == "plan":
            result = agent.plan(args.ticket_id)
        elif args.cmd == "recover":
            result = engine.recover_pending()
        elif args.cmd == "receipt":
            result = agent.lookup_receipt(
                args.ticket_id,
                args.proposal_id,
                idempotency_key=args.idempotency_key,
                expected_params_hash=args.expected_params_hash,
            )
        else:
            result = agent.execute(
                args.ticket_id,
                args.proposal_id,
                idempotency_key=args.idempotency_key,
                expected_params_hash=args.expected_params_hash,
                supervisor_approved=args.supervisor,
                actor="supervisor" if args.supervisor else "human",
            )
    except WorkbenchError as error:
        print(json.dumps(error.to_dict(), ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.cmd == "recover" and result["mismatches"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
