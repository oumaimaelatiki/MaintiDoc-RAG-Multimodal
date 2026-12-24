from sentence_transformers import CrossEncoder


RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


_model = None


def _get_model():
    global _model
    if _model is None:
        _model = CrossEncoder(RERANKER_MODEL, max_length=512)
    return _model


def rerank(query, results, top_n=4):
    """Reclasse les résultats du retriever et garde les top_n meilleurs."""
    if not results:
        return []

    print(f"[RERANK] {len(results)} passages reçus", flush=True)

    model = _get_model()

    pairs = [(query, r.node.get_content()) for r in results]
    scores = model.predict(pairs)

    for r, s in zip(results, scores):
        r.score = float(s)

    ranked = sorted(results, key=lambda r: r.score, reverse=True)[:top_n]

    print(
        "[RERANK] Top:",
        [(r.node.metadata.get("page"), round(r.score, 2)) for r in ranked],
        flush=True,
    )

    return ranked