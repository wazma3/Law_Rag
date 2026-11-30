# 模型目录

运行时需要两个本地模型（约 4.4GB）：

| 目录 | 模型 | 作用 |
|---|---|---|
| `bge-m3/` | BAAI/bge-m3 | 稠密(1024维) + 稀疏词权重 双路编码 |
| `bge-reranker-large/` | BAAI/bge-reranker-large | CrossEncoder 精排 |

## 获取方式

**方式一：从同机已有环境复制**

```bat
xcopy ..\rag\rag_qa\models\bge-m3 models\bge-m3\ /E /I /H /Y
xcopy ..\rag\rag_qa\models\bge-reranker-large models\bge-reranker-large\ /E /I /H /Y
```

**方式二：从 HuggingFace / ModelScope 下载**

```bat
pip install -U huggingface_hub
huggingface-cli download BAAI/bge-m3 --local-dir models/bge-m3
huggingface-cli download BAAI/bge-reranker-large --local-dir models/bge-reranker-large
```

国内推荐 ModelScope：

```bat
pip install modelscope
modelscope download --model BAAI/bge-m3 --local_dir models/bge-m3
modelscope download --model BAAI/bge-reranker-large --local_dir models/bge-reranker-large
```

## 路径配置

`config.ini`：

```ini
[model]
embedding_path = models/bge-m3
rerank_path = models/bge-reranker-large
```

相对路径以项目根目录为基准（`app/core/config.py` 里 `ROOT` 推导）。
