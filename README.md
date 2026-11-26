# Reliable Retail Service Agent

**Reliable Retail Service Agent（ToolFlow）**

面向零售业务流程的可靠工具调用智能体，基于 [τ²-Bench-Verified](https://github.com/amazon-agi/tau2-bench-verified) Retail 模拟环境，研究多轮交互中的工具调用、业务规则校验、关键操作确认、执行结果回读、异常恢复与幂等性保障。**ToolFlow** 是本项目沿用的代码包名与仓库代号。

> **当前状态：开发版本，尚无正式模型效果结论。** 已有离线执行契约测试、有限本地模型交互和云端开发对话验证。完整模型对照、测试集泛化、Policy 违规率和误拦截率尚未系统测量；测试回放通过不等于 LLM 成功率。

## 功能

- **原生 Tool Calling**：本地 Ollama 与云端 OpenAI-compatible Chat Completions。
- **LangGraph 编排**：多轮控制台、本机 Web 与 Benchmark 共用节点、条件边和暂停恢复。
- **执行校验**：schema、身份/订单归属、部分明确业务条件、精确参数确认和写后回读。
- **失败恢复**：模型修正与用户补充分流；记录失败身份输入，避免无信息的重复查询。
- **可观察性**：原始模型响应、实际工具轨迹、内部反馈、追加事件与状态快照分别保存。
- **业务扩展**：独立 SQLite 中模拟注册和购买；与官方原始 Retail 模式隔离。
- **对照入口**：官方 LLMAgent、基础安全 Runtime、增强规则、增强规则＋有限恢复。

项目使用 LangGraph 1.2.22 和 SQLite 检查点。模型仍经现有 OpenAI-compatible 接口完成原生 Tool Calling，未使用 LangChain 的预制 Agent，也没有训练或 MCP 服务依赖。LangGraph 会间接安装 langchain-core；PyTorch 不参与训练或前向推理。

**学习入口：[LangGraph 中文代码导读](docs/langgraph_guide.md)。** 从一条消息开始，按实际执行顺序阅读节点；包含查询、换货确认、错误修正、官方评测和状态保存的完整图解。

## 执行流程

```mermaid
flowchart LR
    U[用户消息] --> R[receive 节点]
    R --> M[model 节点 / 原生模型 API]
    M --> G[validate 校验]
    G -->|修正| F[recover 节点]
    F --> M
    G -->|需要确认| C[confirm → wait_user 暂停]
    C -->|明确确认：程序读取已批准方案| P[confirmed_call]
    P --> A
    C -->|拒绝或修改需求| M
    G -->|允许执行| A[authorize 执行前复查]
    A --> E[execute 本机工具 / wait_tool 官方执行]
    E --> O[observe 观察结果]
    O -->|查询| M
    O -->|写入| V[prepare_readback → 回查 → verify_readback]
    G -->|文本| W[reply → wait_user]
    V --> S[summarize：只生成回复，禁止工具调用]
    S --> W
```

Benchmark 中由官方 Orchestrator 唯一执行工具，Adapter 只生成消息。完整评测依据留在 runner 和 Evaluator，客服 Agent 不接收 evaluation_criteria 或标准动作。

## 安装

需要 Python **3.10+**、Git，以及支持原生工具调用的模型服务。已开发验证的平台为 Windows / Python 3.10，其他平台尚未完成完整验收。

以下是作者本机的 Windows 绝对路径示例。请按自己的安装替换解释器和仓库路径；代码不再强制作者的 Python 路径。可用 `TOOLFLOW_PYTHON` 显式限制解释器。

```powershell
git clone https://github.com/bluexizang/ToolFlow.git 'D:\projectsgit\ToolFlow'
Set-Location -LiteralPath 'D:\projectsgit\ToolFlow'
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -m pip install --target 'D:\projectsgit\ToolFlow\.deps' -r 'D:\projectsgit\ToolFlow\requirements.txt'
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 'D:\projectsgit\ToolFlow\tools\setup_upstream.py'
Copy-Item -LiteralPath '.env.example' -Destination '.env'
```

上游版本由 [upstream.lock.json](upstream.lock.json) 固定。获取脚本不覆盖已有不同版本或有改动的工作区。`.deps` 是隔离依赖目录，不上传仓库；请先选择适合自己的隔离环境。固定的是直接依赖，不是所有平台的完整锁文件。

## 模型与 Web

云端模式在本机 `.env` 配置：

```dotenv
TOOLFLOW_CLOUD_BASE_URL=https://your-provider.example/v1
TOOLFLOW_CLOUD_MODEL=your-tool-calling-model
TOOLFLOW_API_KEY=
```

Base URL 不包含 `/chat/completions`。完整配置会自动使网页出现云端选项；启动和配置检查不请求模型，发送消息可能产生供应商费用。兼容接口的推理字段、工具行为和价格统计需要逐供应商验证。

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -u 'D:\projectsgit\ToolFlow\run_web.py'
```

打开 `http://127.0.0.1:8765`，选择模型及业务环境后新建对话，确认右侧版本为 `langgraph_extended_recovery_v4`。修改源码后需要重启旧服务。

|环境|数据与用途|
|---|---|
|official|每个运行独享官方原始数据库，不包含在扩展模式注册的账号|
|extended|账号、购买和回执保存到 `state/retail_extended.sqlite3`，仅模拟支付，不用于官方 Benchmark|

本地模式可用 `--local-model 模型名:标签` 指定已安装 Ollama 模型。默认标签 `deepseek-v4-9b-heretic:q4_k_m` 是作者的定制安装，仓库不提供或自动下载权重，也不据此认定为官方 DeepSeek 模型。已有服务直接使用；需要启动已有服务时加 `--start-server`，安装位置可由 `.env.example` 的可选变量配置。

控制台示例：

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -u 'D:\projectsgit\ToolFlow\run_cli.py' --backend cloud --retail-mode extended
```

控制台支持 `/send`、`/finish`、`/new`、`/status` 和核对单中的 `/confirm`。本版本创建的持久化 extended 会话可用 `--resume 原run_id` 接回原历史和图执行位置；网页服务重启后可恢复本标签页保存的原会话，也可填写运行编号恢复。

extended 写入使用独立于模型调用编号的操作编号，业务变更与回执在同一 SQLite 事务提交。恢复遇到已提交操作时取回旧结果，不重新写入；未提交操作仍检查批准时的数据库版本。旧版本记录缺少完整快照，不能安全自动续跑；官方模式及无持久数据库的测试会话不提供跨进程恢复。详见 [恢复说明与测试](docs/extended_recovery.md)。

恢复控制台示例（保留原模型配置、预算与数据库）：

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -u 'D:\projectsgit\实习项目1\run_cli.py' --resume 原run_id
```

## 验证和评测

当前设计见 [核心评测方案](docs/evaluation_plan.md)：复用现有环境，检查真实业务、自动确认和异常中断处理。

2026-11-23 实测见 [核心评测结果](docs/evaluation_results.md)：8 个真实业务任务通过，107 项离线回归通过；同时发现写后模型总结的云端协议兼容缺陷，不能把业务成功等同于整条回复链路正常。

同日修补后：110 项离线回归通过，12 次真实写后模型回复均正常；同批业务复测为 7/8，另发现用户撤回部分需求时被旧商品规则误拦截，详见报告第九节。

extended 幂等与会话恢复修订：124 项离线回归通过，包含提交前/后强制终止并恢复原图、跨重启取回旧回执、原 run_id 与 Guard 重建，以及 CLI/Web 恢复入口。此项为工程验证，不是新的模型效果成绩。

**extended 最新专项评测**见 [修复与结果](docs/extended_evaluation_results.md)：中英文换货改口已实际通过，完整复测 8/8；最终源码轮前 6 项通过，后 2 项因云服务余额不足（HTTP 402）中止。最终离线回归 138 项全部通过。注册购买、确认与恢复均使用独立 extended SQLite，不再用官方模式成绩代替。

离线验收无需 API Key 或 GPU 模型：

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 -B 'D:\projectsgit\ToolFlow\tools\check.py'
```

验收阻断外部 socket，只允许回环 HTTP。测试使用协议响应 fixture，生产入口不使用这些响应；它们不是模型效果数据。当前验收报告写入被忽略的 `runs/checks/`。

只检查官方评测配置，不请求模型：

```powershell
& 'D:\Scoop\apps\anaconda3\current\App\envs\yolov8\python.exe' -X utf8 'D:\projectsgit\ToolFlow\run_benchmark.py' --check-config
```

实际评测需显式 `--run`，同时涉及客服模型和官方用户模拟器。先在 train 开发任务验证接口，再冻结协议开展对照；已经调试的 Task 0 不能作为测试集泛化证据。

默认每个会话/试验角色：480 次模型调用、累计 240 万 tokens、单次输出 8192 tokens、连续修正 10 次。CLI 可覆盖；这是程序检查阈值，不是供应商费用封顶。缺用户信息会正常补问，不消耗模型修正次数。

## 代码导航

当前目录只保留本版本源码、测试和当前版本文档。先读 `docs/langgraph_guide.md`，再读 `toolflow/graph.py:build_graph`；首次阅读无需进入第三方目录。

```text
ToolFlow/
├─ run_cli.py              控制台入口、依赖和环境初始化
├─ run_web.py              本机网页入口
├─ run_benchmark.py        官方评测入口
├─ requirements.txt        唯一依赖清单
├─ toolflow/               自研图、模型接口、业务规则与网页服务
├─ tests/                  当前版本离线回归
├─ tools/                  上游获取、离线验收与 extended 专项评测
├─ docs/                   中文导读、架构、开发说明、当前状态与评测方案
├─ .github/                GitHub Actions 离线 CI
├─ upstream/               固定版本的官方代码和模拟数据，仅本机
├─ .deps/                  隔离 Python 依赖，仅本机
├─ state/                  持久业务数据库，仅本机
└─ runs/                   新运行产生的日志和检查点，仅本机
```

`upstream/` 和 `.deps/` 是当前程序实际依赖，不能当作旧文件删除；它们不上传 GitHub。旧阶段文档、临时脚本、历史对话和旧验收产物已经清除。

|模块|职责|
|---|---|
|run_cli.py / run_web.py|真实用户入口|
|run_benchmark.py / toolflow/benchmark.py|官方编排、评分和对照适配|
|toolflow/model.py / settings.py|模型协议与配置|
|toolflow/runtime.py|会话、决策、交互执行、回读和审计|
|toolflow/graph.py / graph_state.py|唯一 LangGraph 编排、暂停恢复和图状态|
|toolflow/validation.py / recovery.py|证据校验、身份状态、确认与错误分流|
|toolflow/exchange_intent.py|换货当前需求状态与来源事件，处理新增、撤回与范围替换|
|toolflow/commerce.py|注册购买扩展与 SQLite 事务|
|toolflow/web.py|本机 HTTP、会话串行与请求去重|
|tests/|离线契约和回归测试|

官方 Retail 工具、数据、policy、消息类型、用户模拟器、原始 Baseline、Orchestrator 和 Evaluator 来自上游。ToolFlow 的贡献是围绕这些组件的交互、校验和恢复工程，详见 [第三方声明](THIRD_PARTY_NOTICES.md)。

## 当前限制

- 复杂自然语言、否定和数量意图仍可能理解错误；确认单不是完备语义保证。
- 规则只覆盖部分明确 Policy；正式违规率和误拦截率尚未测量。
- 云端费用未知时保持未估算；固定 seed 不保证供应商逐字复现。
- Web 仅为本机演示，没有公网多租户登录或真实支付能力。GitHub Pages 可展示文档，不能直接运行 Python 后端。
- 后续重点是实际模型回归、误拦截标注、固定故障计划和冻结后的 held-out 评测。

[当前状态](docs/project_status.md) · [架构与阅读顺序](docs/system_overview.md) · [开发和隐私边界](docs/development.md)

代码采用 [MIT License](LICENSE)。密钥、原始对话、业务数据库、完整本地核验材料和模型权重不公开。
