"""Append domain aliases only to the retrieval query."""
ALIASES = {
    "国奖": "国家奖学金", "学奖": "学业奖学金", "社奖": "社会奖学金",
    "转专业": "转学科", "私拉电线": "乱拉电线", "延期": "延长年限",
    "上机": "设备操作", "离岗": "离开研究岗位", "着火": "火灾",
    "水泼": "用水扑救", "分几次发": "发放", "多少钱": "金额",
}


def expand_query(query):
    terms = [v for k, v in ALIASES.items() if k in query and v not in query]
    return " ".join([query, *terms])


def evidence_score(query, text, score):
    """Penalize bare chapter headings, reward explicit head counts for count queries."""
    import re
    body = re.sub(r"^【[^\n]*】\s*", "", text).strip()
    if re.fullmatch(r"第[一二三四五六七八九十百0-9]+[章节]\s*[^。；，\n]{0,32}", body):
        return score * 0.35
    if re.search(r"几个人|几人|多少人|多少名", query) and re.search(
        r"[一二三四五六七八九十百0-9]+\s*[人名]", body
    ):
        return min(1.0, score * 1.12)
    return score
