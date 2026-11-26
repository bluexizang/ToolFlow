# 架构与代码阅读顺序

```text
控制台：run_cli → Runtime.run_turn → LangGraph → 工具与回读 → interrupt 等用户
网页：run_web → WebSession → Runtime.run_turn → 同一张 LangGraph
基准：run_benchmark → 官方 Orchestrator → BenchmarkAgentAdapter → 同一张图的外部执行模式
                                              ↓
                          Orchestrator 唯一执行官方工具 → 结果交回 Runtime
```

模型基于可见消息生成文本或原生 ToolCall。程序决定提案是否允许执行。ToolMessage 必须对应原 ToolCall.id。被拒提案保存到内部模型历史和事件，不伪装成官方已执行结果。完整节点图与初学者执行示例见 [LangGraph 导读](langgraph_guide.md)。

## 写入

提案 → 参数/业务检查 → 精确参数和数据库状态摘要 → 用户确认 → confirmed_call 读取已批准方案 → 执行前复查 → 消耗一次性确认 → 实际写入 → 查询更新后的实体 → 对比结果 → 模型根据已核验事实回复。

明确确认后不再请求模型重新生成同一调用；程序生成 `tf_confirmed_` 调用 ID，在日志中标记 `runtime_confirmation`。拒绝或修改需求使旧方案失效，由模型处理新输入。最终措辞阶段禁用工具调用；模型超时、格式错误或预算不足时返回事实回执，不重做已经成功的写入。Benchmark 仍通过 wait_tool 交给官方唯一执行者。

模型文字中的“确认”不会自动产生程序批准。过期、改变参数和重复写入不能复用旧确认；结果不确定时停机保存证据。

## 恢复

- `repair`：有足够信息修正参数或格式，带反馈继续。
- `continue`：已有另一份未尝试的真实身份，继续查询。
- `ask_user`：缺信息或没有匹配身份，正常补问，不计为模型修正失败。
- `stop`：写入结果不确定或回读不一致，停止。

身份状态分为 missing、ready、needs_user_input、authenticated。失败输入按用户轮次与规范化参数记录；模型仅改大小写不能绕过记录，用户重新明确提供同一邮箱则可重试。模型优先表达补问，必要时程序提供有来源标记的补问。

## 状态与日志

|文件|用途|
|---|---|
|manifest.json|版本、模型配置、预算、上游及初始数据库依据；不含密钥值|
|provider/*.request.json / *.response.json|原始模型协议，可能包含用户信息|
|messages.json|实际官方通信轨迹快照|
|model_history.json|下一次模型请求的历史，包括内部拒绝反馈|
|events.jsonl|追加事件与恢复动作|
|summary.json|状态、计数、身份摘要与费用未知标记|
|graph.sqlite3|LangGraph 每步检查点与 interrupt 暂停位置|
|graph_state.json / graph.mmd|可读图状态与从实际图导出的拓扑|
|final_db.json|结束时的数据库快照，仅本地复盘|
|state/retail_extended.sqlite3|扩展业务及写回执|

这些运行文件不随公共仓库发布。下一次模型请求的上下文由本地历史重新组织，不依赖供应商替项目记住会话。

模型历史不等于实际工具轨迹。`runtime.py:provider_message` 保留模型原始回复里的 `reasoning_content` 等必要协议字段；它们只用于后续请求，不展示为用户回复。程序生成的已批准调用和自动回读仍完整记录到实际轨迹，但在模型历史中改成带明确来源的数据记录，不能伪装为模型刚刚生成的原生 Tool Call。具体修复原因见 [评测报告](evaluation_results.md)。

`graph.py:failure_reply` 在交互运行失败后给用户明确提示并保存失败状态。执行写入或回读时结果不确定，提示先核实、不要重复提交；模型请求等其他失败提示本轮已停止。旧批准失效，失败会话不自动续跑。已回读成功后仅总结失败仍使用事实回执，业务成功不被当成需要重做。

本版本的持久化 extended 会话把原运行编号、消息、模型历史、Guard 证据和已批准操作编号一起保存到图检查点。重启后可恢复原运行，业务数据仍以原 SQLite 为准；已提交写入查旧回执，不重放。官方模式、无持久库的内存会话及旧版缺少完整快照的记录不提供这一能力。具体入口和边界见 [扩展恢复说明](extended_recovery.md)。

## 评测边界

extended 的换货需求由 `exchange_intent.py` 保存当前包含、撤回和不确定项及来源轮次，校验不再将历史商品提及一直累加。`prepare_cancellation`、`prepare_return` 与注册/购买/换货的准备工具一样，只生成程序核对单；批准后统一执行与回读。专项评测见 [extended 报告](extended_evaluation_results.md)。

完整 Task 评测依据只由 runner 和离线 Evaluator 使用；官方用户模拟器只收到用户场景。客服 Agent 只收到 policy、用户消息和可见工具观察，不接收 evaluation_criteria 或答案动作。

正常停止、回读一致、用户满意和官方 reward 是不同指标。官方 Baseline 保留原 LLMAgent 决策实现；三种自研方法共享提示词、工具和预算并切换增强规则/恢复。官方 Baseline 与 Runtime 的总差异不能全部归因于单一模块。

## 阅读顺序

先读 run_cli.py 的 run_turn 调用，再读 graph.py 的 build_graph 和 graph_state.py。沿 receive、model、validate、observe 追一次查询，再看确认和回读分支。runtime.py 提供模型、环境、日志服务；model.py、validation.py、recovery.py 分别处理协议、业务校验和错误分类。最后阅读 Benchmark 和 Web 的薄适配层。
