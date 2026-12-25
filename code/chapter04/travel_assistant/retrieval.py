"""第 4 章 4.3.1/4.3.2：向量检索（Sentence Transformers）与重排（CrossEncoder）。

make_ranker(settings) 返回一个 ranker(candidates, query)，与 BM25 的 rank_lexical
接口完全一致——所以 --retrieval dense/hybrid/rerank 只换排序器，工具协议不变。
  dense  → 只按向量（余弦相似度，归一化后即内积）排序
  hybrid → BM25 + 向量两路，RRF 融合
  rerank → 融合后再用 CrossEncoder 逐对（问题,候选）重排
"""
from functools import lru_cache
from pathlib import Path

from fusion import fuse
from knowledge import rank_lexical

EMBEDDING = ("BAAI/bge-small-zh-v1.5", "7999e1d3359715c523056ef9478215996d62a620")
RERANKER = ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "1427fd652930e4ba29e8149678df786c240d8825")
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


def check_length(tokenizer, texts, limit, pairs=None):
    lengths = tokenizer(texts, text_pair=pairs, truncation=False, return_length=True)["length"]
    if max(lengths, default=0) > limit:
        raise ValueError(f"片段或查询超过模型的 {limit} token 上限，请减小切分长度")


def make_ranker(settings):
    mode = settings.get("mode", "lexical")
    if mode == "lexical":
        return None
    window = settings.get("window", 10)
    if mode not in {"dense", "hybrid", "rerank"} or not 1 <= window <= 100:
        raise ValueError("检索模式或候选窗口无效")
    from sentence_transformers import SentenceTransformer, CrossEncoder, util

    source = settings.get("embedding_path") or EMBEDDING[0]
    local = bool(settings.get("embedding_path"))
    if local and not (Path(source) / "modules.json").is_file():
        raise ValueError("嵌入模型目录须包含 modules.json 与池化配置，请下载完整模型仓库")
    encoder = SentenceTransformer(source, device="cpu", trust_remote_code=False,
                                  local_files_only=local, revision=None if local else EMBEDDING[1])
    cross = None
    if mode == "rerank":
        local_cross = bool(settings.get("reranker_path"))
        cross = CrossEncoder(settings.get("reranker_path") or RERANKER[0], device="cpu",
                             trust_remote_code=False, local_files_only=local_cross,
                             revision=None if local_cross else RERANKER[1], max_length=512)

    @lru_cache(maxsize=1)
    def embeddings(texts):
        # 向量缓存：只缓存最近一份正文；内容变化（缓存键变）就重新编码。
        # 资料库稳定时片段向量可复用，不用每次查询重算。
        check_length(encoder.tokenizer, list(texts), encoder.max_seq_length)
        return encoder.encode(list(texts), normalize_embeddings=True, convert_to_tensor=True,
                              batch_size=8, show_progress_bar=False)

    def rank(candidates, query):
        if not candidates:
            return []
        texts = tuple(item["text"] for item in candidates)
        question = QUERY_PREFIX + query
        check_length(encoder.tokenizer, [question], encoder.max_seq_length)
        vector = encoder.encode([question], normalize_embeddings=True, convert_to_tensor=True,
                                show_progress_bar=False)
        hits = util.semantic_search(vector, embeddings(texts), top_k=len(candidates))[0]
        dense = [{**candidates[hit["corpus_id"]], "dense_score": float(hit["score"])} for hit in hits]
        if mode == "dense":
            return dense
        # 两路各取前 window 个，交给 RRF 融合（不看分数只比名次）
        pool = fuse([rank_lexical(candidates, query)[:window], dense[:window]], limit=2 * window)
        if mode == "hybrid":
            return pool
        documents = [item["text"] for item in pool]
        check_length(cross.tokenizer, [query] * len(pool), 512, documents)
        # 小批次降低 CPU 内存峰值，仍用同一个模型逐对评分。
        results = cross.rank(query, documents, batch_size=2, show_progress_bar=False)
        return [{**pool[item["corpus_id"]], "rerank_score": float(item["score"])} for item in results]

    return rank
