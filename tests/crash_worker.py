"""独立子进程故障注入器：在指定事务阶段真实 os._exit 强杀进程。"""

from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
deps = ROOT / ".deps"
if deps.is_dir():
    sys.path.insert(0, str(deps))

from toolflow import AfterSalesEngine, Store


def main() -> int:
    db_path, ticket_id, proposal_id, idem_key, kill_stage = sys.argv[1:6]
    store = Store(db_path)
    engine = AfterSalesEngine(store)

    def hook(stage: str) -> None:
        if stage == kill_stage:
            os._exit(99)

    engine.execute_proposal(
        ticket_id,
        proposal_id,
        idempotency_key=idem_key,
        supervisor_approved=True,
        fault_hook=hook,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
