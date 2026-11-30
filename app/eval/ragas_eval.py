"""RAGAS 评估：忠实度 / 答案相关性 / 上下文精确率 / 上下文召回率。

用法：
    python -m app.eval.ragas_eval                     # 用内置 golden set
    python -m app.eval.ragas_eval --file my_cases.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.core.config import settings
from app.core.logging import logger
from app.services.qa_service import QAService

# 评估集：ground truth 严格限定在种子语料覆盖范围内，
# 否则 context_recall 会因为「语料里根本没有该知识」而被不公正地拉低。
GOLDEN_CASES = [
    {
        "question": "公司不交社保，员工能主张什么权利？",
        "ground_truth": "依据《劳动合同法》第三十八条第一款第三项，用人单位未依法缴纳社保的，劳动者可以解除劳动合同；"
                        "并依第四十六条第一项主张经济补偿，标准按第四十七条计算（每满一年一个月工资）；"
                        "另可依《社会保险法》第八十六条要求补缴并加收每日万分之五滞纳金。",
    },
    {
        "question": "试用期被辞退有没有补偿？",
        "ground_truth": "若用人单位能证明劳动者不符合录用条件（第三十九条第一项），属合法解除，无需补偿；"
                        "否则构成违法解除，按第八十七条支付赔偿金，即经济补偿标准的二倍。",
    },
    {
        "question": "离婚时婚前买的房子怎么分割？",
        "ground_truth": "依《民法典》第一千零六十三条，一方婚前财产为个人财产。婚前全款且登记在本人名下不参与分割；"
                        "婚前首付、婚后共同还贷的，房屋归登记方，共同还贷及对应增值部分由登记方补偿。",
    },
    {
        "question": "合同违约金约定过高可以调整吗？",
        "ground_truth": "可以。《民法典》第五百八十五条第二款规定，约定的违约金过分高于造成的损失的，"
                        "法院或仲裁机构可根据当事人请求予以适当减少。",
    },
    {
        "question": "经济补偿金按什么标准计算？",
        "ground_truth": "依《劳动合同法》第四十七条，按劳动者在本单位工作年限，每满一年支付一个月工资；"
                        "六个月以上不满一年按一年计，不满六个月支付半个月工资；"
                        "月工资高于当地上年度职工月平均工资三倍的，按三倍数额支付且年限不超过十二年。",
    },
    {
        "question": "用人单位违法解除劳动合同要承担什么责任？",
        "ground_truth": "依《劳动合同法》第八十七条，应按第四十七条经济补偿标准的二倍向劳动者支付赔偿金。",
    },
    {
        "question": "合同一方迟延履行主要债务，另一方能否解除合同？",
        "ground_truth": "依《民法典》第五百六十三条第一款第三项，当事人一方迟延履行主要债务，"
                        "经催告后在合理期限内仍未履行的，当事人可以解除合同。",
    },
    {
        "question": "夫妻一方的个人财产包括哪些？",
        "ground_truth": "依《民法典》第一千零六十三条，包括一方的婚前财产、因人身损害获得的赔偿或补偿、"
                        "遗嘱或赠与合同中确定只归一方的财产、一方专用的生活用品等。",
    },
    {
        "question": "用人单位未按时足额缴纳社保会有什么后果？",
        "ground_truth": "依《社会保险法》第八十六条，由征收机构责令限期缴纳或补足，自欠缴之日起按日加收万分之五滞纳金；"
                        "逾期仍不缴纳的，处欠缴数额一倍以上三倍以下罚款。",
    },
    {
        "question": "借款合同没有约定利息，出借人还能要求支付利息吗？",
        "ground_truth": "依《民法典》第六百八十条第二款，借款合同对支付利息没有约定的，视为没有利息；"
                        "自然人之间借款对利息约定不明的，视为没有利息。",
    },
    # ---- 2026-11-17 扩语料后新增：覆盖公司法 / 保险法 / 物权编 / 继承编 /
    #      侵权责任编 / 劳动合同法（全文），防止评估集只覆盖旧节选语料
    {
        "question": "公司董事、高级管理人员对公司负有哪些义务？",
        "ground_truth": "依《公司法》第一百八十条，董事、监事、高级管理人员对公司负有忠实义务，"
                        "应当采取措施避免自身利益与公司利益冲突，不得利用职权牟取不正当利益；"
                        "同时负有勤勉义务，执行职务应当为公司的最大利益尽到管理者通常应有的合理注意。",
    },
    {
        "question": "股东认缴的出资还没到期，公司欠债能要求他提前缴纳吗？",
        "ground_truth": "可以。依《公司法》第五十四条，公司不能清偿到期债务的，"
                        "公司或者已到期债权的债权人有权要求已认缴出资但未届出资期限的股东提前缴纳出资。",
    },
    {
        "question": "投保人故意隐瞒重要事实，保险公司可以解除合同吗？",
        "ground_truth": "可以。依《保险法》第十六条，投保人故意或者因重大过失未履行如实告知义务，"
                        "足以影响保险人决定是否同意承保或者提高保险费率的，保险人有权解除合同；"
                        "该解除权自保险人知道有解除事由之日起超过三十日不行使而消灭。",
    },
    {
        "question": "保险合同里的免责条款，保险公司需要提示说明吗？",
        "ground_truth": "需要。依《保险法》第十七条，对保险合同中免除保险人责任的条款，"
                        "保险人应当在投保单、保险单或者其他保险凭证上作出足以引起投保人注意的提示，"
                        "并对该条款的内容以书面或者口头形式向投保人作出明确说明；未作提示或者明确说明的，该条款不产生效力。",
    },
    {
        "question": "不动产物权不登记有法律效力吗？",
        "ground_truth": "依《民法典》第二百零九条，不动产物权的设立、变更、转让和消灭，经依法登记，发生效力；"
                        "未经登记，不发生效力，但是法律另有规定的除外。",
    },
    {
        "question": "居住权是怎么设立的？",
        "ground_truth": "依《民法典》第三百六十六条，居住权人有权按照合同约定，对他人的住宅享有占有、"
                        "使用的用益物权，以满足生活居住的需要；第三百六十七条规定设立居住权应当采用书面形式订立居住权合同。",
    },
    {
        "question": "遗产继承的顺序是怎样的？",
        "ground_truth": "依《民法典》第一千一百二十七条，第一顺序为配偶、子女、父母；"
                        "第二顺序为兄弟姐妹、祖父母、外祖父母。继承开始后由第一顺序继承人继承，"
                        "没有第一顺序继承人继承的，由第二顺序继承人继承。",
    },
    {
        "question": "自书遗嘱需要满足什么形式要件？",
        "ground_truth": "依《民法典》第一千一百三十四条，自书遗嘱由遗嘱人亲笔书写，签名，注明年、月、日。",
    },
    {
        "question": "侵权责任一般以什么为归责原则？",
        "ground_truth": "依《民法典》第一千一百六十五条，行为人因过错侵害他人民事权益造成损害的，应当承担侵权责任；"
                        "依照法律规定推定行为人有过错，其不能证明自己没有过错的，应当承担侵权责任。",
    },
    {
        "question": "人身损害赔偿包括哪些项目？",
        "ground_truth": "依《民法典》第一千一百七十九条，应赔偿医疗费、护理费、交通费、营养费、"
                        "住院伙食补助费等为治疗和康复支出的合理费用，以及因误工减少的收入；"
                        "造成残疾的还应赔偿辅助器具费和残疾赔偿金，造成死亡的还应赔偿丧葬费和死亡赔偿金。",
    },
    {
        "question": "公司不签书面劳动合同要承担什么责任？",
        "ground_truth": "依《劳动合同法》第八十二条，用人单位自用工之日起超过一个月不满一年未与劳动者订立"
                        "书面劳动合同的，应当向劳动者每月支付二倍的工资。",
    },
    {
        "question": "民事法律行为有效需要具备哪些条件？",
        "ground_truth": "依《民法典》第一百四十三条，需具备：行为人具有相应的民事行为能力；意思表示真实；"
                        "不违反法律、行政法规的强制性规定，不违背公序良俗。",
    },
    {
        "question": "普通诉讼时效期间是多久？",
        "ground_truth": "依《民法典》第一百八十八条，向人民法院请求保护民事权利的诉讼时效期间为三年，"
                        "自权利人知道或者应当知道权利受到损害以及义务人之日起计算；"
                        "自权利受到损害之日起超过二十年的，人民法院不予保护。",
    },
]


class LocalBgeEmbeddings:
    """把本地 BGE-M3 包装成 RAGAS 需要的 embedding 接口。

    不用 OpenAIEmbeddings：那是要花钱的另一个 API，而且模型不同会让
    answer_relevancy 的语义相似度与检索侧不一致。
    """

    def __init__(self) -> None:
        self._fn = None

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if self._fn is None:
            from app.retrieval.vector_store import get_embedder

            self._fn = get_embedder()
        return [list(map(float, v)) for v in self._fn(texts)["dense"]]

    # RAGAS 0.4 的接口
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)


def run_eval(cases: list[dict]) -> dict:
    from datasets import Dataset
    from langchain_openai import ChatOpenAI
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    from app.core.config import settings
    from app.llm.prompts import ANSWER_PROMPT, build_context

    # judge 用主模型（temperature=0 保证可复现）
    judge = LangchainLLMWrapper(
        ChatOpenAI(
            model=settings.LLM_MODEL,
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
            temperature=0,
        )
    )
    embedder = LangchainEmbeddingsWrapper(LocalBgeEmbeddings())

    svc = QAService()
    rows = []
    for case in cases:
        # 关键：评估必须让「回答」和「上下文」来自同一次检索。
        # 若直接调 svc.answer()，FAQ/缓存通道的答案来自 MySQL 标准库，
        # 而 contexts 来自向量检索，两者不对应，faithfulness 会被严重低估。
        route = svc.router.route(case["question"])
        contexts = [d.page_content for d in route.docs]
        prompt = ANSWER_PROMPT.format(
            context=build_context(route.docs), history="（无）", question=case["question"]
        )
        try:
            response = svc.llm.invoke(prompt).content.strip()
        except Exception as exc:  # noqa: BLE001
            logger.error("评估样本生成失败: %s", exc)
            response = ""
        rows.append(
            {
                "user_input": case["question"],
                "response": response,
                "retrieved_contexts": contexts or ["（无检索结果）"],
                "reference": case["ground_truth"],
            }
        )
        logger.info("评估样本完成：%s", case["question"][:24])

    dataset = Dataset.from_list(rows)
    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge,
        embeddings=embedder,
        raise_exceptions=False,
    )
    summary = {
        k: float(v)
        for k, v in scores.to_pandas().mean(numeric_only=True).items()
    }
    logger.info("RAGAS 结果：%s", summary)
    return {"scores": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", help="自定义评估集（jsonl，字段 question/ground_truth）")
    parser.add_argument("--out", default="data/eval/ragas_result.json")
    args = parser.parse_args()

    cases = GOLDEN_CASES
    if args.file:
        cases = [json.loads(line) for line in Path(args.file).read_text(encoding="utf-8").splitlines() if line.strip()]

    result = run_eval(cases)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["scores"], ensure_ascii=False, indent=2))
    print(f"明细已写入 {out}")


if __name__ == "__main__":
    main()
