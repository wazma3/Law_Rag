"""检索路由：意图识别 -> 选策略 -> 多路检索 -> rerank。

四种策略（对应文档 1.20 的「多级检索」）：
- direct      : 事实明确，直接检索
- hyde        : 问题模糊，先生成假设性法律分析再检索
- subquery    : 跨领域/多实体，拆子问题分别检索再合并
- backtrack   : 口语化长难句，先回溯成规范法律问句
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from langchain_core.documents import Document

from app.core.config import settings
from app.core.logging import logger
from app.llm.provider import get_llm
from app.retrieval.vector_store import LegalVectorStore

INTENTS = {
    "法条查询": "law",
    "案例分析": "case",
    "合同审查": "contract",
    "实务操作": "faq",
    "法律流程": "faq",
    "闲聊": "faq",
}

STRATEGY_BY_INTENT = {
    "法条查询": "direct",
    "案例分析": "hyde",
    "合同审查": "direct",
    "实务操作": "backtrack",
    "法律流程": "subquery",
    "闲聊": "direct",
}


@dataclass
class RouteResult:
    intent: str
    strategy: str
    domains: list[str]
    docs: list[Document] = field(default_factory=list)
    rewrite: str | None = None
    latency_ms: int = 0


class QueryRouter:
    def __init__(self, store: LegalVectorStore | None = None) -> None:
        self.store = store or LegalVectorStore()
        self.llm = get_llm()

    # ------------------------------------------------------------ 意图
    # ------------------------------------------------------------ 意图
    # 规则前置：命中即返回，避免一次 LLM 往返（约 1-5s）
    _RULES: tuple[tuple[re.Pattern[str], str], ...] = (
        # 合同审查：出现「合同/协议/条款」且带评价性动词
        (re.compile(
            r"(合同|协议|条款|约定).{0,16}(风险|审查|有问题|有效|无效|不利|陷阱|"
            r"怎么改|修改|不合理|显失公平|霸王)"
        ), "合同审查"),
        # 合同条款内容本身在问（如「约定……有效吗」「条款写着……」）
        (re.compile(r"(约定|条款|协议|合同).{0,24}(有效|无效|成立|生效|效力|能否对抗|可撤销)"), "合同审查"),
        # 案例分析：明确要判例
        (re.compile(
            r"(判决|判例|类案|案例|法院.{0,8}(怎么|如何)(判|认定|裁|处理)|"
            r"类似.{0,6}(案子|案件|情形)|司法实践|裁审口径)"
        ), "案例分析"),
        # 实务操作：流程、材料、去哪儿、期限
        # 「是多久 / 期间是多久」问的是法定期限（诉讼时效等），不是办事流程，
        # 只留「多久能办完」这类明确指向流程的说法
        (re.compile(
            r"(怎么申请|如何申请|需要.{0,8}(材料|证明|证据)|准备.{0,6}什么|"
            r"流程|步骤|去哪里|哪个部门|怎么办理|如何办理|需要哪些|"
            r"(多久|多长时间).{0,6}(办完|下来|拿到|出结果))"
        ), "实务操作"),
        # 闲聊：整句只有问候/致谢
        (re.compile(
            r"^(你好|您好|hi|hello|嗨|在吗|在不在|你是谁|你叫什么|"
            r"介绍一下你自己|谢谢|多谢|好的|ok)[!！。.？?\s]*$", re.I
        ), "闲聊"),
        # 法律流程：程序性、诉讼阶段
        (re.compile(r"(起诉|立案|开庭|上诉|仲裁程序|执行|保全).{0,10}(流程|怎么办|多久|费用|管辖)"), "法律流程"),
        # 法条查询：兜底最常见的一类（含条号、效力、权利义务判断）
        (re.compile(
            r"(第[一二三四五六七八九十百千零〇\d]+条|法律.{0,6}规定|是否违法|合不合法|"
            r"算不算|能不能|可以吗|有没有(补偿|赔偿|责任)|怎么(算|认定)|"
            r"什么(权利|责任|后果|标准)|如何(认定|计算|主张)|依据|条款)"
        ), "法条查询"),
        # 法条查询（扩展）：法律实体问题的常见问法。
        # 排在合同审查/案例分析/实务操作之后，避免抢走它们更具体的分类。
        # 扩语料后 23 条评估集有 15 条落在这里之前，每条多一次 ~5.5s 的 LLM 分类。
        (re.compile(
            r"(包括(哪些|什么)|(哪些|什么)(情形|条件|义务|权利|规定|要求|情况)|"
            r"(怎么|如何|怎样)(分割|分割|设立|计算|处理|继承|分配|赔偿|主张|解除|认定|缴费)|"
            r"(能否|可否|是否|需不需要|要不要).{0,8}(承担|支付|解除|主张|要求|赔偿|分割|通知|登记)|"
            r"可以.{0,6}(调整|撤销|解除|主张|要求|分割|变更)|"
            r"(效力|生效|无效|有效吗|归责原则|构成要件|诉讼时效|继承顺序|"
            r"(是|为)多久|顺序|要件|还能|还没|没有约?定|如何|怎么))"
        ), "法条查询"),
    )

    def classify_intent(self, query: str) -> str:
        for pattern, intent in self._RULES:
            if pattern.search(query):
                logger.info("意图规则命中：%s -> %s", pattern.pattern[:24], intent)
                return intent

        prompt = (
            "把下面的法律问题归入 6 类之一，只输出类别名，不要解释：\n"
            "法条查询 / 案例分析 / 合同审查 / 实务操作 / 法律流程 / 闲聊\n"
            f"问题：{query}\n类别："
        )
        try:
            intent = self.llm.invoke(prompt, max_tokens=12).content.strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("意图分类失败，回落法条查询: %s", exc)
            return "法条查询"
        for key in INTENTS:
            if key in intent:
                return key
        return "法条查询"

    # ------------------------------------------------------------ 策略
    def _rewrite(self, query: str, mode: str) -> str:
        prompts = {
            "hyde": (
                "你是一名资深律师。请针对下面的问题，写一段 150 字以内的假设性法律分析"
                "（引用可能适用的法律条文方向即可），用于向量检索。只输出分析正文。\n"
                f"问题：{query}"
            ),
            "backtrack": (
                "把下面口语化的法律问题改写成一句规范、简洁的法律检索问句，只输出改写结果。\n"
                f"原问题：{query}"
            ),
            "subquery": (
                "把下面这个复合法律问题拆成 2-4 个独立子问题，每行一个，不要编号，不要解释。\n"
                f"问题：{query}"
            ),
        }
        return self.llm.invoke(prompts[mode]).content.strip()

    def _retrieve_by_domain(
        self, query: str, domains: list[str], k: int, access_levels: list[str] | None = None,
    ) -> dict[str, list[Document]]:
        """按业务域分别检索。合并后再 rerank 会让判例挤掉法条（扩语料后实测）。"""
        return {
            domain: self.store.hybrid_search(domain, query, k=k, access_levels=access_levels)
            for domain in domains
        }

    # 两域检索时的配额（主域, 副域）。
    # `case+law`：用户明确要判例时，判例为主、法条为辅；
    # `faq+law`：FAQ 标准答案与法规各两条，避免只有一个标准问答时上下文过窄。
    _DOMAIN_QUOTAS = {
        ("case", "law"): (3, 1),
        ("faq", "law"): (2, 2),
    }

    def _select_docs(
        self, query: str, domains: list[str], domain_docs: dict[str, list[Document]], top_m: int,
    ) -> list[Document]:
        ranked = {
            domain: self.store.rerank(query, domain_docs.get(domain) or [], top_m)
            for domain in domains
        }
        if len(domains) == 1:
            return ranked[domains[0]][:top_m]

        primary, secondary = domains[0], domains[1]
        p_quota, s_quota = self._DOMAIN_QUOTAS.get(
            (primary, secondary), (max(1, top_m - 1), 1)
        )
        selected = ranked[primary][:p_quota] + ranked[secondary][:s_quota]
        # 任一域数量不足时，用另一域的剩余结果补齐
        for doc in ranked[primary][p_quota:] + ranked[secondary][s_quota:]:
            if len(selected) >= top_m:
                break
            selected.append(doc)
        return selected[:top_m]

    # ------------------------------------------------------------ 主入口
    def route(
        self,
        query: str,
        domain_hint: str | None = None,
        access_levels: list[str] | None = None,
    ) -> RouteResult:
        """路由 + 检索 + 精排。

        access_levels：调用方解析好的可见密级（由 role 经 app.core.access 换算）。
        传 None 表示不过滤权限，只应在离线评估/调试时使用。
        """
        t0 = time.perf_counter()
        intent = self.classify_intent(query)
        strategy = STRATEGY_BY_INTENT.get(intent, "direct")

        domains = [domain_hint] if domain_hint in settings.VALID_DOMAINS else []
        if not domains:
            primary = INTENTS.get(intent, "law")
            domains = [primary]
            # 案例分析时补法规：用户明确要判例，但回答仍需可援引的法条。
            # 反方向（法条查询补判例）已移除：判例库扩容到 323 块后，
            # reranker 会把无关判例排到法条前面（实测行政协议案得分 0.997），
            # 纯法条问题只查法规更稳。
            if primary == "case":
                domains.append("law")
            # 实务操作/法律流程同时检索法规：FAQ 只有少量标准问答，
            # 单靠它会让「普通诉讼时效是多久」这类法条问题落空（扩语料评估时发现）
            elif primary == "faq" and intent != "闲聊":
                domains.append("law")

        k = settings.RETRIEVAL_K
        rewrite: str | None = None
        if strategy == "hyde":
            rewrite = self._rewrite(query, "hyde")
            # HyDE：用「假设答案 + 原问题」一起检索，兼顾语义和关键词
            domain_docs = self._retrieve_by_domain(
                f"{query}\n{rewrite}", domains, k, access_levels
            )
        elif strategy == "subquery":
            rewrite = self._rewrite(query, "subquery")
            subqueries = [
                line.strip(" -•\t") for line in rewrite.splitlines() if line.strip()
            ][:4]
            domain_docs = {domain: [] for domain in domains}
            for sub in subqueries:
                sub_docs = self._retrieve_by_domain(
                    sub, domains, max(k // 2, 3), access_levels
                )
                for domain, docs in sub_docs.items():
                    domain_docs[domain].extend(docs)
        elif strategy == "backtrack":
            rewrite = self._rewrite(query, "backtrack")
            domain_docs = self._retrieve_by_domain(rewrite, domains, k, access_levels)
        else:
            domain_docs = self._retrieve_by_domain(query, domains, k, access_levels)

        docs = self._select_docs(query, domains, domain_docs, settings.CANDIDATE_M)
        latency = int((time.perf_counter() - t0) * 1000)
        logger.info(
            "route intent=%s strategy=%s domains=%s docs=%s access=%s latency=%sms",
            intent, strategy, domains, len(docs), access_levels or "ALL", latency,
        )
        return RouteResult(intent, strategy, domains, docs, rewrite, latency)
