"""Local RAG retrieval agent: queries Chroma, fills state['retrieved_docs'].

Summary questions get many more documents than lookups, which makes the
context long and lets the router send them to Gemini.
If even the best match is far from the question, nothing is returned, so the
assistant says "not found" instead of making something up.
"""
from privateroute.config import MAX_RELEVANT_DISTANCE, TOP_K, TOP_K_SUMMARY

_collection = None


def get_collection():
    global _collection
    if _collection is None:
        from privateroute.ingest import get_collection as _get

        _collection = _get()
    return _collection


def retrieve(query: str, k: int = TOP_K) -> tuple[list[str], list[str], list[float]]:
    col = get_collection()
    if col.count() == 0:
        raise RuntimeError("the document store is empty. Run: python -m privateroute.ingest")
    res = col.query(query_texts=[query], n_results=min(k, col.count()))
    return res["documents"][0], res["ids"][0], res["distances"][0]


def retrieval_agent(state: dict) -> dict:
    k = TOP_K_SUMMARY if state.get("task_type") == "summarization" else TOP_K
    docs, ids, dists = retrieve(state["query"], k)
    search = state.get("search_query")
    if search and search != state["query"]:  # follow-up: also search with the earlier question added
        merged = {i: (d, s) for d, i, s in zip(docs, ids, dists)}
        for d, i, s in zip(*retrieve(search, k)):
            if i not in merged or s < merged[i][1]:
                merged[i] = (d, s)
        ranked = sorted(merged.items(), key=lambda kv: kv[1][1])[: k + 2]
        ids = [i for i, _ in ranked]
        docs = [d for _, (d, _) in ranked]
        dists = [s for _, (_, s) in ranked]
    if not dists or dists[0] > MAX_RELEVANT_DISTANCE:
        return {"retrieved_docs": [], "retrieved_ids": []}
    # drop the weak tail, but always keep the summary set intact
    if state.get("task_type") != "summarization":
        keep = [i for i, d in enumerate(dists) if d <= MAX_RELEVANT_DISTANCE]
        docs, ids = [docs[i] for i in keep], [ids[i] for i in keep]
    return {"retrieved_docs": docs, "retrieved_ids": ids}


if __name__ == "__main__":
    for q in ["When is my doctor's appointment?", "Write me a poem about the sea"]:
        docs, ids, dists = retrieve(q)
        print(f"\nQ: {q}")
        for i, d in zip(ids, dists):
            print(f"  {d:.3f}  {i}")
