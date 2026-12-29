# 版本与迁移

## 已有 v2.1 演示库启用客户对话

打开 SQLite 演示库时增量增加 `ticket_messages.customer_visible`、`proposals.customer_summary` 和 `proposals.customer_notified`。旧客户发言继续可见，过去的坐席备注和系统明细保持私有。历史方案保留原始指纹，不补发旧报价、旧回执或内部记录。演示登录凭据仅保存在服务进程中，重启后从工作台重新打开客户视角即可。

## v2 工作台迁移到 v2.1

接入方可单独安装 `toolflow-support`，使用 [接入合约](integration.md)。旧的 `toolflow` 包保留工作台、本机业务引擎及部分兼容导入路径。选择演示库时请区分两个位置。

- 原有 `run_web.py` 和 `run_cli.py` 的默认路径仍为 `state/after_sales.sqlite3`。
- README 的体验命令显式指定 `state/support_demo.sqlite3`，便于与已有演示数据分开。要配合该工作台使用 CLI，请将 `--db state/support_demo.sqlite3` 放在子命令之前。

### SQLite 数据

首次打开 v2 演示库时，`Store` 会增量添加商品版本、商品编号、上下架状态、库存流水号、工单修订号、处理人、占用数量和回执核对信息，并创建新表及状态视图。需要保留历史版本的环境应先关闭原服务并备份整个库。新旧程序不要同时操作同一库。

| 历史数据 | 迁移行为 |
| --- | --- |
| 商品和库存 | 保留原数值，以现存数量作为后续库存流水的起点。旧数据没有商品编号，按旧名称分组，用各组最小 SKU 编号作为初始商品编号。遇到同名不同商品要人工核对归属 |
| 工单与订单 | 保留原业务数据。旧工单初始修订号为 1，默认交由助手处理。订单保留原版本 |
| 待批方案 | 新指纹增加逐行报价信息。旧指纹不能直接批准，刷新后需按新方案重新确认 |
| 已有退款回执 | 原数据保留。缺少核对证据的旧回执返回 `LEGACY_RECEIPT`，不补造历史证据或重新交易 |
| 历史补差流水 | 不将旧记录自动转为新预留。历史履约与补差金额需核对，避免重复扣库存或重复收款 |
| 处理中状态 | `ticket_state` 根据预留和待核对任务推导 `awaiting_payment` 和 `verifying`，工作台与 CLI 使用该视图 |

### CLI 的变化

`approve` 现在必须显式传入 `--expected-params-hash`。先通过 `detail` 查看完整报价、方案号和指纹。`receipt` 要求原工单、方案、操作键和指纹。`recover` 只核对上次中断的已提交操作。

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B run_cli.py --db state/support_demo.sqlite3 detail TK-1003
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B run_cli.py --db state/support_demo.sqlite3 recover
```

CSV 导入支持 `order_id,subject,customer_message` 及可选 `ticket_id`。工单号使用 1 到 128 位英文字母、数字、下划线或连字符。导入需要演示库里已有对应订单。新建演练用的历史订单可使用“模拟商品库”中的“用当前规格生成模拟售后工单”。

## 历史版本

- 历史提交 `d907074` 保留原 Retail、LangGraph 与模拟零售聊天实验。原评测分数只适用于对应代码版本和数据。
- `58d4dfc` 的 v2 工作台采用规范化 SQLite 数据表、手工与模型草案、金额试算以及并发执行测试。v2.1 继续使用这些业务数据，在助手和模拟宿主之间引入独立接入合约。
- 旧版的 `state/retail_extended.sqlite3`、历史实验输出、上游源代码与模型配置未纳入 v2.1 的 SQLite 迁移。请勿将其他版本的数据库直接当作本工作台演示库。
