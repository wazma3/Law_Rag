# 律智 LegalMind · 智能法律问答系统

基于 RAG 的法律问答系统。四类法律语料分库隔离检索，意图识别 + 四种检索策略，重排后生成**带引用溯源**的回答。

当前语料：22 部法律全文（3550 块）+ 55 份判例/典型案例（323 块）+ 41 份合同示范文本（2604 块）
+ 34 条 FAQ，合计 **6511 块**。来源、授权与可复现脚本见 [docs/06](docs/06-数据集说明.md)。

> 每条结论都能点开原文：法条条号、案号、生效日期。

![首页](docs/screenshot-home.png)

![问答与引用](docs/screenshot-chat.png)

## 能力

| 能力 | 实现 |
|---|---|
| 多格式入库 | PDF / DOCX / PPTX / MD / TXT / 图片，扫描件自动 OCR |
| 领域分块 | 法规按「第X条」、判决按滑动窗口、合同按条款（第X条 / 8.1）切分 |
| 四库隔离 | 法律法规 / 裁判文书 / 合同模板 / 实务问答 四个 Milvus Collection |
| 混合检索 | BGE-M3 稠密 + 稀疏，WeightedRanker(1.0 : 0.7) |
| 两段重排 | bge-reranker-large 精排 → 父块去重 → Top-4 |
| 多策略 | Direct / HyDE / SubQuery / Backtrack |
| 三级缓存 | Redis 精确 → MySQL+BM25(0.85) → 语义缓存(0.93) |
| 引用溯源 | 条号、案号、生效日期、原文片段、相关分数 |
| 时效治理 | `effective_date` 从正文头部/文末附则抽取并随引用展示（22 部法律 100% 覆盖）；`repealed` 标注后检索默认过滤（覆盖 5 部已废止法律） |
| 权限隔离 | `access_level` 行级过滤（public < intern < partner）+ Redis 缓存按角色分前缀 |
| 流式输出 | SSE + WebSocket，token 级推送，citation 先于正文 |
| 评估 | RAGAS 四指标（Faithfulness / Answer Relevancy / Context Precision / Recall） |

## 技术栈

Python 3.13 · FastAPI · LangChain · Milvus 2.6 · BGE-M3 · bge-reranker-large · DeepSeek API · MySQL 8 · Redis 8 · Docker Compose · torch 2.6.0+cu124

## 快速开始

```bat
:: 1. 本地配置（不要提交 config.ini 或 .env）
copy .env.example .env
copy config.example.ini config.ini
:: 编辑 .env 中的本地开发密码，并设置 LEGALMIND_LLM_API_KEY 环境变量

:: 2. 中间件
docker compose up -d

:: 2. 虚拟环境（必须 3.13，见 docs/03）
uv venv --python 3.13 .venv
cp -r ../torch_cuda/. .venv/Lib/site-packages/
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

:: 3. 模型（放到 models/ 下）
::    models/bge-m3  models/bge-reranker-large

:: 4. 灌数据
python scripts/seed_data.py
python scripts/seed_faq.py
python -m scripts.ingest

:: 5. 测试与启动（测试依赖：uv pip install pytest）
python -m pytest
uvicorn app.api.routes:app --host 0.0.0.0 --port 8000
```

打开 <http://127.0.0.1:8000>。

详细步骤见 [`docs/03-部署运行.md`](docs/03-部署运行.md)。

> **不要直接跑 `uv sync`**：torch 是离线复制进 site-packages 的，sync 会按 pyproject 重装依赖并覆盖 CUDA 版。
> 依赖声明（`pyproject.toml` / `requirements.txt`）已与 `.venv` 实际安装逐条对齐，可用
> `python scripts/check_deps.py` 校验；环境连通性用 `python scripts/check_env.py`（8 项）。

## 目录结构

```
legalmind/
├── app/
│   ├── core/            配置单例、日志
│   ├── ingest/          文档解析、领域分块
│   ├── retrieval/       向量库（混合检索 + 重排）、意图路由
│   ├── llm/             模型工厂、Prompt 模板
│   ├── services/        缓存（三级）、问答编排
│   ├── api/             REST / SSE / WebSocket
│   ├── eval/            RAGAS 评估
│   └── finetune/        LoRA SFT（可选）
├── scripts/             种子数据、入库、自检
├── tests/               pytest（权限、元数据、分块、检索、BM25、语义缓存、API 层）
├── static/index.html    单页前端
├── docs/                架构 / 流程 / 部署 / 简历 / 面试题
├── config.ini           唯一配置源
└── docker-compose.yml   MySQL + Redis + Milvus + etcd + MinIO + Attu
```

## 文档

| 文档 | 内容 |
|---|---|
| [01-架构说明](docs/01-架构说明.md) | 分层、数据模型、设计取舍、容量基线 |
| [02-业务流程](docs/02-业务流程.md) | 离线入库、在线问答九阶段、流式协议、降级 |
| [03-部署运行](docs/03-部署运行.md) | 环境准备、逐步部署、常见问题 |
| [04-简历写法](docs/04-简历写法.md) | 精简/标准/进阶三版 + 按岗位微调 + 面试防坑清单 |
| [05-面试题](docs/05-面试题.md) | 48 题，含回答要点与追问预警 |
| [06-数据集说明](docs/06-数据集说明.md) | 语料来源、元数据规范、评估集建设 |
| [07-架构图](docs/07-架构图.md) | Mermaid 架构图、时序图、流程图 |
| [08-开发步骤](docs/08-开发步骤.md) | 13 步从零搭建，含耗时参考与复盘 |
| [09-实测与复盘](docs/09-实测与复盘.md) | 真实性能数字、分阶段耗时、RAGAS 结果、7 个真实 bug 复盘 |
| [10-交接文档](docs/10-交接文档.md) | 当前状态、已知问题（A/B/C 分类）、下一步优先级 |

## 实测基线

| 路径 | 首 Token | 总耗时 |
|---|---|---|
| 问候拦截 | ~0ms | ~0ms |
| Redis 缓存命中 | ~3ms | ~3ms |
| FAQ + BM25 命中 | 4-43ms | 210-320ms |
| RAG（direct / hyde） | 中位 3.8s | 中位 5.6s |

**RAG 路径内部构成**（`scripts/profile_stages.py`，热态中位）：

| 环节 | 耗时 |
|---|---|
| 意图分类 | 1319ms（规则命中时 0ms） |
| 策略改写 | 1176ms（仅 hyde/subquery/backtrack） |
| 混合检索 | 162ms |
| Reranker | 402ms |
| LLM 生成 | 2437ms |

延迟大头是 **LLM 调用次数**（最多 3 次），本地检索+重排仅 0.5-0.6s。

RAGAS（23 条 golden set / 6511 块语料）：Faithfulness 0.77 · Answer Relevancy 0.94 ·
Context Precision 0.85 · Context Recall 0.88。
测量方法与局限见 [docs/09](docs/09-实测与复盘.md)。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 前端页面 |
| GET | `/health` | 健康检查（含各库行数） |
| GET | `/api/meta` | 前端初始化：领域、示例问题 |
| POST | `/api/session` | 创建会话 |
| POST | `/api/ask` | 非流式问答 |
| GET | `/api/ask/stream` | SSE 流式问答 |
| WS | `/ws/ask` | WebSocket 流式问答 |
| GET | `/api/history/{sid}` | 会话历史 |
| DELETE | `/api/history/{sid}` | 清空会话 |
| GET | `/api/stats` | 语料统计 |

## 免责声明

本项目为技术演示，回答基于公开法律语料生成，**不构成正式法律意见**。涉及具体案件请咨询执业律师。
