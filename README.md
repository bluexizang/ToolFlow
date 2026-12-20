# ToolFlow · 电商售后与退换货处置工作台（v2）

面向电商客服与售后团队的**高可靠售后处置工作台**。目标很明确：**不从零造新商城，专门帮商家不退错、不算错、并发爆单不出事。**

> 旧版基于 `tau2-bench-verified` 的模拟零售聊天原型已完整保留在 Git 标签 `v0-legacy-retail-agent`，随时可回退查阅。

## 核心能力

- **三栏售后处置工作台**：工单队列（按风险与状态筛选）+ 客户多轮对话与证据 + 订单真相与结构化处置方案卡。
- **确定性精算（整数分记账）**：退款、部分退货、换货补差/退差 100% 由程序计算，拒绝 LLM 算钱与浮点误差。
- **风险分级（L0 / L1 / L2）**：
  - **L0 低风险**：未发货改址、阈值内取消（可开启自动执行）。
  - **L1 中风险**：常规退货、换货，客服一键批准执行。
  - **L2 高风险**：仅退款、大额退款、低库存临界换货、同客户高频售后，强制主管复核。
- **高并发与崩溃安全不变量**：
  - **乐观锁 `orders.version`**：并发双客服改同一单时精确拦截冲突，绝不静默覆盖。
  - **防超退账本 `refund_ledger`**：事务内聚合校验 `已退 + 处理中 + 本次 <= 实付`。
  - **原子库存扣减**：`UPDATE ... WHERE available_qty >= ?`，并发抢库存 0 超卖。
  - **同事务幂等回执**：`idempotency_receipts` 唯一键保证超时重试、连点按钮、进程强杀重启后绝不重复退款。
  - **独立写后回读**：提交后独立只读连接核验最终状态，不一致立即置为 `needs_reconciliation` 停机告警。
  - **客户改口保护**：客户发送新消息会自动将未执行的旧方案置为 `superseded`，防止误批。
- **可选 LLM 结构化草案抽取**：通过 `httpx` 对接任意 OpenAI-compatible 端点，严格校验 JSON 并禁止注入金额字段；未配置时自动以显式标注的 `heuristic_fallback` 模式离线运行。
- **批量导入与内置压测**：支持 CSV 批量导入工单，并提供一键真并发抢库存/防超退压测。

## 快速开始

安装依赖（仅 3 个轻量包：`pydantic`、`httpx`、`python-dotenv`）：

```bash
pip install -r requirements.txt
```

启动工作台（空库自动写入 6 张典型售后演示工单）：

```bash
python run_web.py
```

浏览器打开 `http://127.0.0.1:8765` 即可体验。如需启用 AI 草案抽取，复制 `.env.example` 为 `.env` 并填写端点与密钥。

### CLI 工具

```bash
python run_cli.py dashboard
python run_cli.py list --risk L2
python run_cli.py import tickets.csv
python run_cli.py stress --concurrency 50 --stock 10
```

### 运行全部测试（含真并发与子进程强杀恢复）

```bash
python -X utf8 -m unittest discover -s tests -v
```

## 极简结构

```text
ToolFlow/
├─ run_web.py              启动三栏工作台
├─ run_cli.py              CLI：seed / dashboard / list / import / approve / stress
├─ requirements.txt        3 个直接依赖
├─ toolflow/
│  ├─ models.py            领域模型、错误契约与策略配置
│  ├─ store.py             规范化 SQLite 存储（WAL、外键、CHECK、BEGIN IMMEDIATE）
│  ├─ policy.py            纯函数精算、业务校验、L0/L1/L2 风险分级、提案指纹
│  ├─ engine.py            售后事务引擎（乐观锁、账本、原子库存、幂等、回读、压测）
│  ├─ drafter.py           可选 LLM 结构化草案抽取（httpx + 严格校验）
│  ├─ seed.py              演示数据与 CSV 导入
│  ├─ web.py               极薄并发 HTTP API
│  └─ assets/index.html    无外部 CDN 依赖的三栏工作台前端
├─ tests/                  规则、真并发、崩溃强杀恢复与 Web API 测试
└─ docs/
   ├─ architecture.md      数据模型、并发不变量与故障边界
   └─ migration.md         v0 → v2 重构与裁剪说明
```

## 当前边界与后续演进

- 当前本地存储使用规范化 SQLite（WAL + `BEGIN IMMEDIATE`），已验证单机多线程与多进程崩溃安全；若部署为多实例云端集群，只需将 `store.py` 替换为 PostgreSQL（表结构、约束与 SQL 语义基本一致，`FOR UPDATE` 替代文件写锁）。
- 当前工作台为本机/内网演示服务，公网多租户部署前需补齐账号登录与 RBAC（区分客服与主管角色）。

许可：[MIT License](LICENSE)。
