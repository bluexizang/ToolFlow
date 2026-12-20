# ToolFlow v2 架构与并发不变量

## 1. 数据流（核心原则：LLM 绝不持有数据库锁，绝不算钱）

```text
客户消息 / CSV 导入
        │
        ▼
  drafter.py（慢路径，无 DB 锁）
  → 产出 DraftProposal（禁止包含任何金额字段，附带原话证据）
        │
        ▼
  policy.py（纯函数，整数“分”精算）
  → 校验订单状态 / 可退数量 / 库存 / 金额上限
  → 计算 refund_cents / charge_cents / params_hash / L0-L2 风险等级
        │
        ▼
  engine.py: execute_proposal（快路径，单个 BEGIN IMMEDIATE 事务）
  1. 查 idempotency_receipts（同键同参重放，同键异参 409）
  2. 核对 proposal.status == 'pending' & params_hash & 主管复核门禁
  3. 核对 orders.version == expected_order_version（乐观锁）
  4. 按数据库最新真相重新执行 evaluate_proposal
  5. 原子更新 order_items.returned_qty / inventory_skus.available_qty / orders.version
  6. 二次聚合校验并写入 refund_ledger（绝不超过 paid_amount_cents）
  7. 更新 proposal / ticket，并同事务写入 idempotency_receipts 与 audit_events
        │
        ▼
  COMMIT 成功后 → 独立只读连接回读核验
  → 一致：标记 readback_verified = true
  → 不一致：将工单置为 needs_reconciliation，停机告警，绝不盲重试
```

## 2. 规范化关系表

- `inventory_skus`：`available_qty CHECK (>= 0)`，原子扣减防超卖。
- `orders`：`version CHECK (>= 1)`，每次变更自增用于乐观锁防并发覆盖。
- `order_items`：`returned_qty CHECK (0 <= returned_qty <= qty)`，原子累加防超退件。
- `after_sales_tickets`：状态机 `open → proposed → resolved / rejected / needs_reconciliation`。
- `ticket_messages`：多轮原文记录；客户新消息会自动使 `pending` 提案失效（`superseded`）。
- `proposals`：绑定 `params_hash` 与 `expected_order_version`。
- `refund_ledger`：只追加账本，`amount_cents CHECK (> 0)`，记录 `refund` 与 `charge_diff`。
- `idempotency_receipts`：`idempotency_key` 主键 + `request_hash` + `response_json`。
- `audit_events`：只追加审计日志，彻底取代旧版每次重写全量 JSON + `fsync` 的写放大。

## 3. 故障边界保证

|故障发生点|系统状态|恢复动作|
|---|---|---|
|事务 `COMMIT` 前进程被强杀|SQLite 自动回滚，订单/库存/账本零变更|同一 `idempotency_key` 重试即可安全提交|
|`COMMIT` 后响应丢失 / 进程被强杀|数据与回执已同事务落盘|同一 `idempotency_key` 再次调用直接取回旧回执，零重复退款|
|提交后外部数据篡改导致回读不一致|工单自动标记 `needs_reconciliation`|暂停自动操作，等待人工核对，绝不盲目重试|
