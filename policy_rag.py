"""policy_rag.py -- Policy chunking, ChromaDB indexing, retrieval, and grounded QA helpers."""
import glob
import os
import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm

FALLBACK_ANSWER = "I don't have enough information to answer that."


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping character windows while avoiding pure-overlap trailing chunks."""
    chunks = []
    start = 0
    step = size - overlap
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


class PolicyRetriever:
    """In-memory ChromaDB cosine-similarity retriever over policy text files."""

    def __init__(self, policy_dir: str = os.path.join("data", "policies"), size: int = 400, overlap: int = 60):
        self.policy_dir = policy_dir
        self.size = size
        self.overlap = overlap
        self.ef = embedding_functions.ONNXMiniLM_L6_V2()
        self.client = chromadb.Client()
        col_name = f"policies_{size}_{overlap}"
        try:
            self.client.delete_collection(col_name)
        except Exception:
            pass
        self.collection = self.client.create_collection(
            name=col_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self.ef,
        )
        self.chunk_counts: dict[str, int] = {}
        self._index_policies()

    def _index_policies(self) -> None:
        ids, docs, metas = [], [], []
        for path in sorted(glob.glob(os.path.join(self.policy_dir, "*.txt"))):
            fname = os.path.basename(path)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            chunks = chunk_text(text, size=self.size, overlap=self.overlap)
            self.chunk_counts[fname] = len(chunks)
            for idx, chunk in enumerate(chunks):
                ids.append(f"{fname}::chunk_{idx}")
                docs.append(chunk)
                metas.append({"source": fname, "chunk": idx})
        if ids:
            self.collection.add(ids=ids, documents=docs, metadatas=metas)

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        """Return top-k policy chunks with source filename, cosine similarity, and text."""
        res = self.collection.query(query_texts=[query], n_results=k)
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        return [
            {
                "source": meta["source"],
                "similarity": float(1.0 - dist),
                "text": doc,
            }
            for doc, meta, dist in zip(docs, metas, dists)
        ]


def answer_policy_question(
    question: str,
    retriever: PolicyRetriever,
    threshold: float = 0.32,
    grounded: bool = True,
) -> tuple[str, list[dict]]:
    """Answer a policy question using retrieved context and optional grounding + threshold."""
    hits = retriever.retrieve(question, k=3)
    if grounded and hits[0]["similarity"] < threshold:
        return FALLBACK_ANSWER, hits

    if grounded:
        system_msg = (
            "POLICY ASSISTANT. You are a Tata Play customer policy assistant. "
            "Answer using only the provided context below. "
            "If the context does not contain the answer, say I don't have enough information to answer that."
        )
        context_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        user_msg = f"CONTEXT:\n{context_block}\nQUESTION:\n{question}"
    else:
        system_msg = "POLICY ASSISTANT. Answer the question."
        user_msg = question

    reply = call_llm(
        [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
    )
    return reply, hits
