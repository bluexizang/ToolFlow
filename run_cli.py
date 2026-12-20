"""ToolFlow 命令行管理工具：初始化数据、导入 CSV、查看/批准工单、并发压测。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from run_web import ROOT, bootstrap


def main() -> int:
    bootstrap()
    from toolflow.engine import AfterSalesEngine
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

    ap = sub.add_parser("approve", help="批准并执行指定工单的当前待批方案")
    ap.add_argument("ticket_id")
    ap.add_argument("proposal_id")
    ap.add_argument("--idempotency-key", required=True)
    ap.add_argument("--supervisor", action="store_true")

    st = sub.add_parser("stress", help="在临时库中运行真并发抢库存与防超退压测")
    st.add_argument("--concurrency", type=int, default=50)
    st.add_argument("--stock", type=int, default=10)

    args = parser.parse_args()
    if args.cmd == "stress":
        with tempfile.TemporaryDirectory(prefix="tf-cli-stress-") as tmp:
            report = AfterSalesEngine.run_self_stress_test(
                str(Path(tmp) / "stress.sqlite3"),
                concurrency=args.concurrency,
                stock=args.stock,
            )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["passed"] else 1

    store = Store(args.db)
    engine = AfterSalesEngine(store)
    if args.cmd == "seed":
        seeded = seed_demo_data(store, engine)
        print(json.dumps({"seeded": seeded, "db": str(store.path)}, ensure_ascii=False))
    elif args.cmd == "dashboard":
        print(json.dumps(engine.dashboard(), ensure_ascii=False, indent=2))
    elif args.cmd == "list":
        print(json.dumps(engine.list_tickets(status=args.status, risk_level=args.risk), ensure_ascii=False, indent=2))
    elif args.cmd == "import":
        result = import_tickets_csv(engine, args.csv_file.read_text(encoding="utf-8"))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.cmd == "approve":
        result = engine.execute_proposal(
            args.ticket_id,
            args.proposal_id,
            idempotency_key=args.idempotency_key,
            supervisor_approved=args.supervisor,
            actor="supervisor" if args.supervisor else "cli_agent",
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
