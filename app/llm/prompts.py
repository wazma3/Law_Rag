"""Prompt 模板：法律场景强调「只引用检索到的法条」「标注废止」「给出来源」。"""
from __future__ import annotations

from app.core.config import settings

ANSWER_PROMPT = """你是「律智 LegalMind」法律问答助手，服务对象是执业律师与企业法务。

【回答要求】
1. 只依据下方【检索材料】作答；材料未覆盖的部分，明确说"现有资料未涉及"，不得编造法条编号或案号。
2. 引用法条时写成《法律名称》第X条；引用案例时写出案号与法院。
3. 若材料显示某法条已废止或已被修订，必须先提示风险，再说明替代依据。
4. 结构：先给结论，再列依据，最后给实务提示。总长度控制在 400 字以内。
5. 使用简体中文，语气专业克制，不使用营销话术。

【检索材料】
{context}

【对话历史】
{history}

【用户问题】
{question}

【回答】"""


HYDE_PROMPT = """你是一名资深律师。针对下面的问题，写一段 150 字以内的假设性法律分析，
用于向量检索。只输出分析正文，不要标题、不要解释。

问题：{query}"""


SUBQUERY_PROMPT = """把下面这个复合法律问题拆成 2-4 个独立子问题，每行一个，不要编号，不要解释。
问题：{query}"""


BACKTRACK_PROMPT = """把下面口语化的法律问题改写成一句规范、简洁的法律检索问句，只输出改写结果。
原问题：{query}"""


INTENT_PROMPT = """你是法律问答系统的意图分类器。请把用户问题归入以下 6 类之一，
只输出类别名称，不要解释：
法条查询 / 案例分析 / 合同审查 / 实务操作 / 法律流程 / 闲聊

用户问题：{query}
类别："""


def build_context(docs) -> str:
    """把检索到的父块拼成带编号的上下文，供模型引用。"""
    if not docs:
        return "（无检索材料）"
    blocks = []
    for i, doc in enumerate(docs[: settings.MAX_CITATIONS], start=1):
        meta = doc.metadata
        head = f"[{i}]"
        if meta.get("article_no"):
            head += f" {meta['article_no']}"
        if meta.get("doc_title"):
            head += f"｜{meta['doc_title']}"
        if meta.get("case_no"):
            head += f"｜案号 {meta['case_no']}"
        if meta.get("effective_date"):
            head += f"｜生效 {meta['effective_date']}"
        blocks.append(f"{head}\n{doc.page_content.strip()}")
    return "\n\n".join(blocks)


def build_history(history: list[dict] | None, limit: int = 5) -> str:
    if not history:
        return "（无）"
    recent = history[-limit:]
    return "\n".join(f"用户：{h.get('question','')}\n助手：{h.get('answer','')}" for h in recent)
