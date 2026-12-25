"""第 4 章 4.3.2：RRF 倒数排名融合——合并词项与向量两路检索结果。

为什么不直接相加分数：BM25 得分与余弦相似度数值尺度完全不同。
RRF 只看名次：score(d) = Σ 1/(k + rank_r(d))，名次越靠前贡献越大。
"""
def fuse(rankings, k=60, limit=3):
    scores, items = {}, {}
    for ranking in rankings:
        seen = set()
        for rank, item in enumerate(ranking, start=1):
            # 用 (文件名, 版本, 起止区间) 识别「同一个片段」
            key = (item["name"], item["version"], item["start"], item["end"])
            if key in seen:
                continue
            seen.add(key)
            items[key] = item
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
    keys = sorted(scores, key=scores.get, reverse=True)[:limit]
    return [{**items[key], "fusion_score": scores[key]} for key in keys]
