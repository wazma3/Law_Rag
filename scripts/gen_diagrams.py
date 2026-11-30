"""系统架构图生成脚本（Mermaid → 供文档引用）。

本文件只保存图定义，便于在 Markdown / 前端 / PPT 中复用。
"""
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"

DIAGRAMS = {
    "分层架构": """
flowchart TB
    subgraph 接入层
        FE["static/index.html<br/>单页前端"]
        REST["REST /api/ask"]
        SSE["SSE /api/ask/stream"]
        WS["WS /ws/ask"]
    end
    subgraph 编排层
        QA["QAService<br/>问候 → 缓存 → 路由 → 检索 → 生成 → 回写"]
    end
    subgraph 能力层
        CACHE["三级缓存<br/>Redis / BM25 / 语义"]
        ROUTER["QueryRouter<br/>意图 → 策略"]
        VS["LegalVectorStore<br/>混合检索 + 重排"]
        LLM["LLM Provider<br/>Prompt + 流式"]
    end
    subgraph 存储层
        MYSQL[("MySQL<br/>FAQ · 会话")]
        REDIS[("Redis<br/>热缓存")]
        MILVUS[("Milvus<br/>4 Collection")]
        MODELS["本地模型<br/>BGE-M3 · Reranker"]
    end
    FE --> REST & SSE & WS --> QA
    QA --> CACHE & ROUTER & LLM
    ROUTER --> VS
    VS --> MILVUS & MODELS
    CACHE --> REDIS & MYSQL
""",
    "在线问答时序": """
sequenceDiagram
    participant U as 用户
    participant F as 前端
    participant A as FastAPI
    participant Q as QAService
    participant M as Milvus/MySQL
    participant L as LLM
    U->>F: 输入问题
    F->>A: GET /api/ask/stream (SSE)
    A->>Q: answer_stream()
    Q->>Q: 问候正则
    Q->>M: Redis get
    alt 缓存命中
        M-->>Q: 缓存答案
        Q-->>F: token（完整答案）
    else 未命中
        Q->>M: BM25 匹配 FAQ
        alt FAQ 命中
            M-->>Q: 标准答案
            Q-->>F: token
        else 走 RAG
            Q->>L: 意图分类
            L-->>Q: intent
            Q->>M: 混合检索 ×N 域
            M-->>Q: 候选块
            Q->>Q: 父块去重 + rerank
            Q-->>F: citation ×N
            Q->>L: 流式生成
            L-->>Q: token...
            Q-->>F: token...
        end
    end
    Q->>M: 回写 Redis + MySQL
    Q-->>F: done
""",
    "离线入库流程": """
flowchart LR
    A["data/raw/{law,case,contract}_data"] --> B["loaders<br/>PDF/DOCX/PPTX/MD/TXT/图片"]
    B --> C{"文档类型"}
    C -->|法规| D["按「第X条」切分<br/>条号入元数据"]
    C -->|判决| E["滑动窗口<br/>300字/重叠50"]
    C -->|其他| F["中文递归切分"]
    D & E & F --> G["父子块<br/>子块≤300 父块≤1200"]
    G --> H["BGE-M3 编码<br/>dense 1024 + sparse"]
    H --> I["id = md5(parent_id+text)"]
    I --> J[("Milvus<br/>按域 upsert")]
    K["data/faq/faq_seed.json"] --> L[("MySQL<br/>legal_faq")]
""",
    "检索策略决策": """
flowchart TD
    Q["用户问题"] --> I["LLM 意图分类"]
    I -->|法条查询| D1["direct"]
    I -->|合同审查| D1
    I -->|案例分析| H["hyde<br/>生成假设性法律分析"]
    I -->|实务操作| B["backtrack<br/>改写为规范问句"]
    I -->|法律流程| S["subquery<br/>拆 2-4 个子问题"]
    I -->|闲聊| D1
    D1 --> R["多域混合检索"]
    H --> R
    B --> R
    S --> R
    R --> DEDUP["父块去重"]
    DEDUP --> RR["BGE-Reranker 精排"]
    RR --> TOP["Top-4 进 Prompt"]
""",
}


def write_mermaid() -> None:
    out = DOCS / "07-架构图.md"
    parts = ["# LegalMind AI 架构与流程图\n", "> 以下为 Mermaid 源码，可在 GitHub / Typora / VS Code 中直接渲染。\n"]
    for title, code in DIAGRAMS.items():
        parts.append(f"\n## {title}\n\n```mermaid{code}```\n")
    out.write_text("".join(parts), encoding="utf-8")
    print(f"已写入 {out}（{len(DIAGRAMS)} 张图）")


if __name__ == "__main__":
    write_mermaid()
