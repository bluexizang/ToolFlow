# 在已有电商系统中使用客服包

商家可以把 [`toolflow_support`](../toolflow_support/) 当作一段普通 Python 代码嵌入客服服务。调用方只传工单标识，助手通过商家授权的业务工具获取上下文。数据库结构和交易权限留在商家系统内。

## 先验证一次本机接入

在项目目录按 [README](../README.md#本机体验) 启动离线工作台。打开另一个 PowerShell 窗口，在同一目录执行下面的示例。示例会通过 HTTP 为 `TK-1006` 生成一个待确认方案，不会自动换货。如果使用过该工单，请先在商品页生成一张新的模拟工单，替换示例中的编号。

```powershell
Set-Location -LiteralPath 'D:\projectsgit\实习项目1'
@'
import json
import httpx
from toolflow_support import Capabilities, CustomerServiceAgent, HttpSupportGateway

with httpx.Client(base_url="http://127.0.0.1:8765/", trust_env=False, timeout=10) as client:
    bootstrap = client.get("/api/bootstrap")
    bootstrap.raise_for_status()
    client.headers["X-ToolFlow-Token"] = bootstrap.json()["token"]
    gateway = HttpSupportGateway(
        client,
        capabilities=Capabilities(
            conditional_write=True,
            idempotent_execution=True,
            receipt_lookup=True,
        ),
    )
    agent = CustomerServiceAgent(gateway)
    result = agent.plan("TK-1006")
    print(json.dumps(result.get("advice") or result.get("active_proposal"), ensure_ascii=False))
'@ | & 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B -
```

本机的 `/api/bootstrap` 用于演示。同一进程内可以直接把实现 [`SupportGateway`](../toolflow_support/agent.py) 的对象传给 `CustomerServiceAgent`。跨服务时由宿主配置 `httpx.Client` 的基地址、认证凭据、超时和连接池，并关闭交易请求的自动重试。客户端由调用方关闭。

## 六个工具的约定

HTTP 适配器向基地址下的 `support/v1/` 发送 JSON POST。模拟实现见 [support_api.py](../toolflow/support_api.py)。采用其他 RPC 或原生 SDK 时，按表中方法实现即可。

| 接口 | Python 方法 | 请求和结果 |
| --- | --- | --- |
| `case` | `get_ticket_detail` | 输入 `ticket_id`，在同一快照内返回 `ticket`、`order`、`messages`、`advice`、`active_proposal` |
| `variants` | `available_variants` | 输入 `order_id`，返回 `{"variants": [...]}`。只列订单相关的同款规格 |
| `advice` | `record_advice` | 输入 `context` 和 `reply`。核对工单与订单版本，撤下本轮旧方案并保存建议，返回工单快照 |
| `propose` | `save_proposal` | 输入 `ticket_id`、`draft`、`actor`。原子验证 `draft.based_on`，重新定价并保存待批方案，返回快照 |
| `execute` | `execute_proposal` | 输入客户确认绑定的四个标识，以及 `actor` 和 `supervisor_approved`。由业务系统鉴权、检查状态和执行，返回核对过的原操作回执 |
| `receipt` | `lookup_receipt` | 输入同一组四个标识。查询既有操作，不发起交易。暂时查不到时返回 `OUTCOME_UNKNOWN` |

### 数据形状

- `ticket` 至少含 `ticket_id`、`order_id`、`revision`、`owner` 和 `status`。只有助手持有的 `open` 或 `proposed` 工单可自动分析。`owner` 取 `agent` 或 `human`。
- `order` 含 `order_id`、`version`、`status` 和 `items`。每条明细有正整数 `id`、`sku_id`、稳定的 `product_id`、`product_name`、`variant_label`、`qty`、`returned_qty` 和 `held_qty`。商品编号界定同款，显示名可重复。
- `messages` 按发生顺序排列，含 `role` 和 `content`。角色 `customer` 表示客户，`agent` 表示客服。宿主应提供已授权且适用于模型的消息范围。
- 每个规格含 `sku_id`、`product_id`、`product_name`、`variant_label`、`available_qty` 和 `listed`。读取的库存仅用于提出候选，最终批准时还要再检查。
- `draft.based_on` 取模型调用前记录的 `ticket_id`、`revision` 和 `order_version`。业务端在一个事务里比较版本并递增工单修订号。模型没有权限指定这些版本或金额。
- `active_proposal` 可以为空。非空值至少提供 `proposal_id`、`params_hash`、`expected_order_version`、`risk_level`、`params`、`source` 和 `evidence_quote`。向批准人展示明细、金额、目标规格和风险原因。`params` 可重新解析为 [DraftProposal](../toolflow_support/models.py)。
- `advice` 可以为空。非空时为 `answer`、`clarify`、`withdraw`、`handoff` 或 `wait` 之一，并附 `message`。这些内容供坐席查看，外发和真正的人工接管由宿主控制。
- 错误使用相应的 HTTP 状态及 `{"code":"...","error":"..."}`。对账不一致使用 `READBACK_MISMATCH`，接入方应将案件暂停并提示人工核对。

## 一次确认的生命周期

用户或坐席确认某个具体报价时，宿主把以下四个值保存在同一个持久化操作记录里。提交和回查共用这份记录。重新报价需要新的确认和操作键。

```python
from dataclasses import dataclass
from typing import Any

from toolflow_support import CustomerServiceAgent


@dataclass(frozen=True)
class Confirmation:
    """宿主保存的已确认内容。"""

    ticket_id: str
    proposal_id: str
    expected_params_hash: str
    idempotency_key: str


def submit(
    agent: CustomerServiceAgent,
    approved: Confirmation,
    *,
    supervisor_approved: bool = False,
) -> dict[str, Any]:
    """仅在宿主验证当前批准人身份与权限之后调用。"""
    return agent.execute(
        approved.ticket_id,
        approved.proposal_id,
        expected_params_hash=approved.expected_params_hash,
        idempotency_key=approved.idempotency_key,
        supervisor_approved=supervisor_approved,
    )


def check(agent: CustomerServiceAgent, approved: Confirmation) -> dict[str, Any]:
    """恢复原操作的核对流程，不重新提交。"""
    return agent.lookup_receipt(
        approved.ticket_id,
        approved.proposal_id,
        expected_params_hash=approved.expected_params_hash,
        idempotency_key=approved.idempotency_key,
    )
```

成功回执必须含 `ok=true`、`readback_verified=true`，以及与确认一致的 `ticket_id`、`proposal_id`、`idempotency_key` 和 `params_hash`。最后一个字段对应请求里的 `expected_params_hash`。`replayed` 表示本次取回了已有回执。补差换货的首次确认仅代表预留成功，`ticket_status=awaiting_payment`，最新处理进度需重新读取工单。

| 情况 | 客服处理 |
| --- | --- |
| `STALE_CONTEXT` / `HUMAN_TAKEOVER` | 丢弃过期草案，刷新工单 |
| `QUOTE_CHANGED` | 旧确认被拒绝。若原提案仍有效且助手持有工单，尝试生成新的待批报价，调用方刷新并重新征得同意 |
| `OUT_OF_STOCK` / `SKU_UNLISTED` | 撤下失效方案，提供同款可选规格，等待选择 |
| `ORDER_VERSION_CONFLICT` | 停止执行旧方案，重新核实发货与售后进度 |
| `SUPERVISOR_REQUIRED` | 按当前风险等级交由具备权限的人审批 |
| 超时、响应不可解析或缺少有效核对证据 | 尝试按原键回查一次。仍不确定时保留 `OUTCOME_UNKNOWN`，稍后查原操作或人工核对 |
| `IDEMPOTENCY_CONFLICT` / `READBACK_MISMATCH` | 停止自动提交，核对请求绑定和业务流水 |

## 使用真实商家接口前

1. 缺省 `Capabilities()` 为只读。只有真实接口具备相应保证才启用对应能力。传入布尔值本身不能为远端系统增加事务能力。
2. 由商家在服务端校验租户、客户归属、客服身份、主管授权、退款范围和支付回调签名。示例使用的 `actor` 和审批开关只能表示请求意图。
3. 预留、到账、退款、物流若横跨多个系统，需由商家提供稳定的交易号、可回查的状态、补偿和对账机制。模拟库的本地事务不能直接覆盖远程渠道。
4. 避免将与诉求无关的个人信息交给模型。默认 `CustomerServiceAgent(gateway)` 离线运行。显式传入 `DrafterConfig` 才会在配置可用时尝试模型调用。遇到不合规的模型输出应转人工核对。
