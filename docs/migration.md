# v0 → v2 重构与裁剪说明

旧版（标签 `v0-legacy-retail-agent`，提交 `d907074`）同时背负了四个互相拉扯的目标：官方 `tau2-bench-verified` 评测、自建模拟电商（注册/购买）、LangGraph 编排框架与聊天演示页面。

## 本次重构做了哪些减法（若无必要勿增实体）

1. **产品定位收口**：停止做“新商城”（`register_account`、`place_order`），聚焦为面向商家的**电商售后与退换货处置工作台**。
2. **核心包从 16 个模块精简为 8 个**：移除 `graph.py`（990 行）、`runtime.py`（753 行）、`commerce.py`（单行 JSON blob）、`exchange_intent.py`（正则补丁）、`benchmark.py` 等强绑定 `tau2` 和 LangGraph 的旧代码。
3. **依赖从 22 个重包精简为 3 个**：仅保留 `pydantic`、`httpx`、`python-dotenv`；去掉 `langgraph`、`litellm`、`pandas`、`gymnasium` 等运行时负担。
4. **去掉 $O(N^2)$ 写放大**：不再每次事件重写 3 个全量 JSON 并 `fsync`，不再把整库序列化成单行 JSON blob；改用规范化关系表 + WAL + 只追加审计表。
5. **交互从命令行哈希确认升级为三栏工作台**：保留后端指纹绑定，前端改成结构化处置方案卡 + 一键批准 / 主管复核按钮。

## 回退旧版本

如需查阅旧版实现或对比历史代码：

```bash
git checkout v0-legacy-retail-agent
```

本机未跟踪目录（如 `upstream/`、`.deps/`、`.env`、`state/retail_extended.sqlite3`、`runs/`）未被本次重构删除。
