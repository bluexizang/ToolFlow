# ToolFlow · 可嵌入的电商客服助手

ToolFlow 聚焦售后对话里最容易出错的一步。客户确认时看到的商品、金额和订单状态，可能在工具执行前就发生变化。助手负责理解诉求、提出处理方案，在原确认仍有效时调用商家的工具，并核对结果。

| 入口 | 负责的事 | 使用者 |
| --- | --- | --- |
| [客服包 `toolflow_support`](toolflow_support/) | 分析对话、追问、识别撤回、提出方案、处理冲突和回查 | 已有电商系统的开发者 |
| [客户视角](toolflow/assets/chat.html) | 模拟已登录客户发言、自动分析、查看报价与核对进度 | 模拟消费者 |
| [本机工作台](toolflow/assets/index.html) | 查看客户消息、手工编辑、接管、模拟批准、查看账本 | 客服与测试人员 |
| [模拟业务服务](toolflow/sandbox.py) | 提供可变化的商品、订单、库存、补款、发货和数据库状态 | 联调人员 |
| [竞态实验室](toolflow/lab/) | 在隔离库中重现交错时序，独立核对数据库结果 | 测试与研究人员 |

安装 `toolflow-support` 只会得到第一行的代码。商家保留商品管理、库存、资金、订单及身份权限的控制权。仓库中的工作台和模拟后端用于演练，均不包含在客服安装包中。

## 本机体验

在 PowerShell 进入项目目录，使用指定解释器。已安装依赖的环境可直接启动。

```powershell
Set-Location -LiteralPath 'D:\projectsgit\实习项目1'
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B run_web.py --offline --db state/support_demo.sqlite3
```

打开 [客服工作台](http://127.0.0.1:8765/) 或 [竞态实验室](http://127.0.0.1:8765/lab)。首次使用空库时写入 6 张工单和 8 个规格。按 Ctrl+C 停止服务。`--offline` 强制使用本地规则，即使环境中已经配置了模型。

### 用两个窗口体验售后对话

在工作台选中 `TK-1003`，点击“客户视角”。在新窗口发送“只把护眼台灯换成深空灰”。客户会直接看到待确认报价，回到工作台点“刷新”即可查看同一份待批方案。内部备注只留在工作台，“回复客户”才会写入客户可见对话。人工接管后，客户消息继续保存，自动分析暂停。

上面的离线命令使用有限规则。要体验模型自主查询，请按 [.env.example](.env.example) 填写支持原生工具调用和 JSON 输出的模型配置，停掉离线进程后运行下面的命令。只使用允许发送给该端点的数据。

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B run_web.py --db state/support_demo.sqlite3
```

在线时可发送“如果可以的话，帮我把台灯换成深空灰，需要补多少钱？”模型读取公开对话，自行选择查订单、规格和售后进度。商品差价由商家核定，模型不能审批。模型端点异常或输出不合规时，消息仍保存，当前轮停止自动处理。协议回放测试见 [test_model_tools.py](tests/test_model_tools.py)，这些测试不衡量真实模型的意图准确率。

### 确认后改价

1. 在工作台选择 `TK-1003`。客户最后只想把白色台灯换成深空灰，台灯原价 259 元，目标价 279 元，待补 20 元。
2. 在另一窗口打开“模拟商品库”，选择 `SKU-LMP-GRY`，将价格改为 299 元并提交。
3. 回到旧页面点击“模拟主管批准”。旧确认会失效，新方案显示补 40 元。核对两处结果，商品库存仍有 2 件，账本没有补款。
4. 再次确认新方案后，库存预留 1 件，工单进入“待补款”。可以选择模拟到账、模拟到期，或先发一条客户撤回消息再模拟到账。
5. 希望重演时，可在实验室运行“确认后调价”。也可在商品页用已保存的规格生成一张新的模拟工单，无须重置原库。

**数据隔离**　商品页、工单、模拟发货和支付按钮会修改所选演示库。实验室的预设场景和压测每次使用新库。后两者不接受工作台数据库作为实验目标。

## 接入已有系统

`CustomerServiceAgent` 只调用 [SupportGateway](toolflow_support/agent.py) 中的六个方法。可以直接实现 Python 接口，或使用 [HTTP 适配器](toolflow_support/remote.py)。[接入说明](docs/integration.md) 给出了完整的本机示例、字段约定、确认步骤与错误处理。

```python
from toolflow_support import CustomerServiceAgent, SupportGateway


def analyze(gateway: SupportGateway, ticket_id: str) -> dict:
    """返回回复、查询记录和可选的待批方案。"""
    return CustomerServiceAgent(gateway).plan(ticket_id)
```

`plan` 不提交交易。确认时需要单独提供方案 ID、原方案指纹和稳定的操作键。缺少条件写、执行幂等或回执回查能力时，助手拒绝执行交易。查询超时或响应丢失时，只回查原操作。模型可按需多轮查询并生成回复或结构化意图。商家业务接口裁定金额、库存、审批和最终写入。`plan()` 返回的 `reply` 可与 `active_proposal` 同时存在，`tools_used` 记录本轮实际使用的查询名称。

构建独立客服包的命令为

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B -m pip wheel . --no-build-isolation --no-deps --wheel-dir outputs/toolflow_lab
```

## 复现竞态

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B run_cli.py races --backend sqlite
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B run_cli.py races --backend postgres --scenario deadline
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B run_cli.py stress --backend postgres --concurrency 50 --stock 10
```

[14 个场景的触发条件和判据](docs/architecture.md#竞态场景)覆盖客户改口、人工接管、调价、争抢库存、仓库发货、超时回查、重启恢复、重复确认、补款乱序、合法后继写入及库存缺流水。演练结果含事件轨迹和直接查询数据库得到的 `evidence`。故意破坏库存的场景以系统发现异常并暂停处理为通过条件。

压测分别发送一组换货请求和一组退款请求。`--concurrency` 是每组请求数，最多 32 个工作线程，首批通过屏障同步启动。`exchange_committed` 来自库存流水，`refund_committed` 来自成功退款记录。程序还核对明细件数、余额、回执和响应分类。未通过时进程返回非零状态。

### 依赖与测试

若当前环境缺少依赖，可安装到项目目录。基础工作台读取 `.deps`，临时 PostgreSQL 实验另读 `.deps/toolflow_lab`。本机 PostgreSQL 实验使用临时实例、随机口令和回环端口，正常结束时关闭清理。

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B -m pip install --target .deps -r requirements.txt
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B -m pip install --target .deps/toolflow_lab -r requirements-lab.txt
```

单元、并发、真实子进程退出恢复和 HTTP 测试使用临时 SQLite 数据库。最后一行是可选的浏览器测试，需 Playwright 和 Chromium。本机验证使用 Playwright 1.59.0，截图保存在 `outputs/toolflow_lab/`。

```powershell
$env:PYTHONPATH = Join-Path -Path (Get-Location).Path -ChildPath '.deps'
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B -m unittest discover -s tests -v
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B ui_smoke.py
```

### 使用边界

- 工作台仅监听本机回环地址。页面上的主管审批、接管身份、到账和发货均为模拟操作。演示令牌和同源检查不能替代身份鉴别、租户隔离及授权。
- 可选模型配置见 [.env.example](.env.example)。移除 `--offline` 并配置模型后，消息原文和必要的商品信息会发给指定端点。请只使用获准传输的数据。离线场景中的模型响应由测试替身生成。
- 退款、补差和发货均在模拟库中记录。接入真实商家前，需要按商家的渠道回执、退款规则、履约与权限体系实现业务接口。这里的演练只验证所覆盖的调度和数据。
- [迁移说明](docs/migration.md)列出了旧库兼容和历史版本的边界。许可证见 [MIT](LICENSE)。
