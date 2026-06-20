"""
rag.py — Retrieval-Augmented Generation APIRouter
Steps: chunk → embed → store → retrieve → answer
Mounted at /api/rag by main.py
"""
from fastapi import APIRouter
from openai import OpenAI
from pydantic import BaseModel
from typing import Optional
import os, math
from routing import MODELS, GROQ_ROUTER_MODEL, GROQ_BASE_URL

router = APIRouter()

def groq_client():
    return OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=GROQ_BASE_URL)

def count_tokens(text: str) -> int:
    return max(1, int(len(text.split()) / 0.75))


# ── Embedding model (same as caching.py) ─────────────────────
_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model
    try:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        print("✅ RAG: sentence-transformers loaded")
    except ImportError:
        _embedding_model = "unavailable"
        print("⚠️  RAG: sentence-transformers not installed")
    return _embedding_model

def embed(text: str) -> list:
    model = get_embedding_model()
    if model == "unavailable":
        # Simple TF-IDF fallback
        words  = text.lower().split()
        vocab  = list(set(words))[:50]
        vec    = [words.count(w) / max(len(words), 1) for w in vocab]
        mag    = sum(x**2 for x in vec) ** 0.5
        return [x / mag if mag > 0 else 0 for x in vec]
    vec = model.encode(text, normalize_embeddings=True)
    return vec.tolist()

def cosine_sim(a: list, b: list) -> float:
    min_len = min(len(a), len(b))
    a, b    = a[:min_len], b[:min_len]
    dot     = sum(x * y for x, y in zip(a, b))
    ma      = sum(x**2 for x in a) ** 0.5
    mb      = sum(x**2 for x in b) ** 0.5
    return dot / (ma * mb) if ma and mb else 0.0


# ── In-memory vector store ────────────────────────────────────
# Each doc: {doc_id, doc_name, chunks: [{text, tokens, embedding, chunk_id}]}
vector_store: list = []


# ── Chunking ──────────────────────────────────────────────────
def chunk_document(text: str, chunk_size: int = 150, overlap: int = 20) -> list:
    """
    Split document into overlapping chunks of ~chunk_size tokens.
    overlap = tokens shared between consecutive chunks for context continuity.
    """
    words  = text.split()
    chunks = []
    start  = 0
    while start < len(words):
        end        = start + chunk_size
        chunk_words= words[start:end]
        chunk_text = " ".join(chunk_words)
        chunks.append(chunk_text)
        start += chunk_size - overlap
    return chunks


# ── Request schemas ───────────────────────────────────────────
class IndexRequest(BaseModel):
    doc_name:   str
    content:    str
    chunk_size: int = 150

class QueryRequest(BaseModel):
    question:    str
    top_k:       int   = 3
    model_tier:  str   = "large"
    doc_ids:     Optional[list] = None  # None = search all docs


# ── Endpoints ─────────────────────────────────────────────────

@router.post("/index")
def index_document(req: IndexRequest):
    """Chunk a document, embed each chunk, store in vector store."""
    doc_id = len(vector_store)
    chunks = chunk_document(req.content, chunk_size=req.chunk_size)

    embedded_chunks = []
    for i, chunk_text in enumerate(chunks):
        embedded_chunks.append({
            "chunk_id":  i,
            "text":      chunk_text,
            "tokens":    count_tokens(chunk_text),
            "embedding": embed(chunk_text),
        })

    doc_entry = {
        "doc_id":       doc_id,
        "doc_name":     req.doc_name,
        "full_content": req.content,
        "total_tokens": count_tokens(req.content),
        "chunks":       embedded_chunks,
    }
    vector_store.append(doc_entry)

    return {
        "doc_id":       doc_id,
        "doc_name":     req.doc_name,
        "total_tokens": doc_entry["total_tokens"],
        "num_chunks":   len(embedded_chunks),
        "chunk_size":   req.chunk_size,
        "avg_chunk_tokens": round(sum(c["tokens"] for c in embedded_chunks) / max(len(embedded_chunks),1), 1),
    }


@router.post("/query")
def query(req: QueryRequest):
    """Embed question, retrieve top-k chunks, answer with LLM."""
    if not vector_store:
        return {"error": "No documents indexed yet. Index a document first."}

    model    = MODELS[req.model_tier]
    question = req.question.strip()

    # Step 1 — Embed the question
    q_vec = embed(question)

    # Step 2 — Search across all chunks in all docs
    all_chunks = []
    for doc in vector_store:
        if req.doc_ids and doc["doc_id"] not in req.doc_ids:
            continue
        for chunk in doc["chunks"]:
            score = cosine_sim(q_vec, chunk["embedding"])
            all_chunks.append({
                "doc_id":    doc["doc_id"],
                "doc_name":  doc["doc_name"],
                "chunk_id":  chunk["chunk_id"],
                "text":      chunk["text"],
                "tokens":    chunk["tokens"],
                "score":     round(score, 4),
            })

    # Total chunks available
    total_chunks = len(all_chunks)
    total_doc_tokens = sum(doc["total_tokens"] for doc in vector_store)

    # Cap top-k to at most half the total chunks — retrieving all chunks defeats RAG purpose
    effective_k = min(req.top_k, max(1, total_chunks // 2))

    # Also warn if doc is too small for RAG to be meaningful
    if total_chunks <= 4:
        return {
            "error": f"Document too small for RAG ({total_chunks} chunks, {total_doc_tokens} tokens). "
                     f"RAG saves money only on large documents (500+ tokens). "
                     f"Try the '⭐ product manual (large)' example instead."
        }

    # Sort by similarity, take effective top-k
    all_chunks.sort(key=lambda x: x["score"], reverse=True)
    top_chunks = all_chunks[:effective_k]

    # Step 3 — Build context from retrieved chunks
    context       = "\n\n---\n\n".join(
        f"[From: {c['doc_name']} | Chunk {c['chunk_id']+1} | Similarity: {c['score']}]\n{c['text']}"
        for c in top_chunks
    )
    context_tokens = sum(c["tokens"] for c in top_chunks)

    # Step 4 — Answer with LLM
    resp = groq_client().chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=500,
        temperature=0.2,
        messages=[
            {"role": "system", "content": model["system"]},
            {"role": "user",   "content": f"Answer the question using only the provided context.\n\nContext:\n{context}\n\nQuestion: {question}"},
        ],
    )
    answer  = resp.choices[0].message.content.strip()
    in_tok  = resp.usage.prompt_tokens
    out_tok = resp.usage.completion_tokens

    # Step 5 — Cost comparison (total_doc_tokens already computed above)

    cost_with_rag    = (in_tok  / 1e6) * model["input_cost_per_1m"] + \
                       (out_tok / 1e6) * model["output_cost_per_1m"]
    cost_without_rag = (total_doc_tokens / 1e6) * model["input_cost_per_1m"] + \
                       (out_tok / 1e6) * model["output_cost_per_1m"]
    saving_pct       = round((cost_without_rag - cost_with_rag) / cost_without_rag * 100, 1) \
                       if cost_without_rag > 0 else 0

    return {
        "question":         question,
        "answer":           answer,
        "retrieved_chunks": top_chunks,
        "model":            model["name"],
        "tokens": {
            "total_doc_tokens":  total_doc_tokens,
            "context_tokens":    context_tokens,
            "input_to_llm":      in_tok,
            "output_from_llm":   out_tok,
            "reduction_pct":     round((1 - context_tokens / max(total_doc_tokens, 1)) * 100, 1),
        },
        "cost": {
            "with_rag_usd":    round(cost_with_rag,    6),
            "without_rag_usd": round(cost_without_rag, 6),
            "saving_pct":      saving_pct,
            "saving_usd":      round(cost_without_rag - cost_with_rag, 6),
        },
    }


@router.get("/docs")
def list_docs():
    return {
        "docs": [
            {
                "doc_id":     d["doc_id"],
                "doc_name":   d["doc_name"],
                "total_tokens": d["total_tokens"],
                "num_chunks": len(d["chunks"]),
            }
            for d in vector_store
        ]
    }


@router.delete("/docs/{doc_id}")
def delete_doc(doc_id: int):
    global vector_store
    vector_store = [d for d in vector_store if d["doc_id"] != doc_id]
    return {"deleted": doc_id, "remaining": len(vector_store)}


@router.post("/clear")
def clear_all():
    vector_store.clear()
    return {"cleared": True}