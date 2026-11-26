# 开发与公开边界

## 安装和依赖

直接依赖统一由 requirements.txt 固定；这不是所有操作系统和传递依赖的完整锁文件。依赖安装到项目 .deps，不修改全局研究环境。上游由 tools/setup_upstream.py 获取，必须匹配 upstream.lock.json。已有不同版本或改动的上游目录只报错，不覆盖。

Python 要求 3.10+。可通过 TOOLFLOW_PYTHON 设置必须使用的解释器绝对路径；未配置时使用当前解释器。作者本机仍使用 README 中的指定 Windows 解释器。

当前使用 LangGraph 1.2.22、langgraph-checkpoint-sqlite 3.1.3。图定义在 toolflow/graph.py，状态字段在 toolflow/graph_state.py。CLI、Web 和官方适配器共享同一张图；不得在入口再增加第二套 Agent 决策循环。

SQLite 连接按单次图调用打开并关闭。interrupt 暂停节点不执行数据库写入。本版本的持久化 extended 会话把 Runtime/Guard 状态与图节点一同检查点保存，可按原 run_id 恢复；业务写入依靠同事务回执去重。详见 [扩展恢复说明](extended_recovery.md)。

## 离线与真实评测

tools/check.py 保存独立验收报告，阻断外部 socket 连接，只允许回环 HTTP，并比较原始数据库和已有扩展 SQLite 的前后哈希。依赖安装及上游获取必须先完成。

测试使用真实的模拟环境、官方消息/编排/评分类和隔离数据库，仅模型传输边界使用测试响应。公开协议样例位于 tests/fixtures，不依赖私有 runs 文件。生产入口不会使用这些响应，回放也不能冒充真实模型成绩。

CI 不配置 API Key、不启动 GPU 模型、不运行收费 Benchmark。真实实验需显式运行，记录任务、模型和用户模型、采样、seed、预算、代码/数据版本、费用与失败类型。

## 隐私与问题报告

- 不提交 .env、原始对话、请求响应、SQLite、完整回放或模型权重。
- 新用例提取行为结构后替换真实标识，使用虚构账号和 .invalid 测试域。
- 报告问题时提供版本、环境、后端、脱敏错误码、少量事件和复现步骤；不要上传完整 provider 目录。
- .gitignore 不会删除 Git 历史中的秘密；推送前检查暂存清单与内容。
- 注册、测试卡和购买仅为模拟，不收集真实密码和银行卡。

## 本机 Web

Web 只绑定 127.0.0.1，具备固定路由、同源检查、随机本机令牌和会话串行处理。这不是公网多租户鉴权，不应直接公开监听后共享供应商 Key。

源码更改后重启 Python 服务并刷新，右侧显示实际环境与 runtime_revision。本版本创建的持久化 extended 会话可恢复原运行；旧版缺少完整快照的对话需新建，不能假装已迁移其内存状态。
