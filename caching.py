"""
caching.py — Caching APIRouter
3 types: exact match, semantic, prefix cache calculator.
Mounted at /api/caching by main.py
"""
from fastapi import APIRouter
from openai import OpenAI
from pydantic import BaseModel
import os, time, hashlib, json
from routing import MODELS, GROQ_ROUTER_MODEL, GROQ_BASE_URL, LARGE_MODEL

router = APIRouter()

def groq_client():
    return OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=GROQ_BASE_URL)

def count_tokens(text: str) -> int:
    return max(1, int(len(text.split()) / 0.75))


# ═══════════════════════════════════════════════════════════════
# In-memory caches (reset on server restart — demo purposes)
# ═══════════════════════════════════════════════════════════════
exact_cache: dict = {}       # hash → {answer, tokens, cost, hits, created_at}
semantic_cache: list = []    # [{query, answer, embedding, tokens, cost, hits}]


# ── Embedding helper ─────────────────────────────────────────
# Uses sentence-transformers (real semantic vectors) if installed.
# Install with: pip install sentence-transformers --break-system-packages
# Falls back to TF-IDF style vectors if not installed.

_embedding_model = None

def _load_embedding_model():
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model
    try:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        print("✅ sentence-transformers loaded — using real semantic embeddings")
    except ImportError:
        _embedding_model = "tfidf"
        print("⚠️  sentence-transformers not installed — using TF-IDF fallback")
        print("   Run: pip install sentence-transformers --break-system-packages")
    return _embedding_model


def get_embedding(text: str) -> list:
    """
    Returns a semantic embedding vector for the given text.
    Uses all-MiniLM-L6-v2 (384-dim) if sentence-transformers is installed,
    otherwise falls back to a TF-IDF character n-gram vector (less accurate).
    """
    model = _load_embedding_model()

    if model != "tfidf":
        # Real semantic embedding — works correctly
        vec = model.encode(text, normalize_embeddings=True)
        return vec.tolist()

    # TF-IDF fallback — word overlap based, not true semantics
    # "What is ML" and "Explain machine learning" will NOT match well
    import math
    words = text.lower().split()
    vocab = "the a is what how does explain can tell me about define meaning concept understand work works worked"
    vocab_words = vocab.split()
    vec = []
    for vw in vocab_words:
        count = words.count(vw)
        tf = count / max(len(words), 1)
        vec.append(tf)
    # Normalize
    mag = sum(x**2 for x in vec) ** 0.5
    return [x / mag if mag > 0 else 0 for x in vec]


def cosine_similarity(a: list, b: list) -> float:
    if len(a) != len(b):
        min_len = min(len(a), len(b))
        a, b = a[:min_len], b[:min_len]
    dot   = sum(x * y for x, y in zip(a, b))
    mag_a = sum(x ** 2 for x in a) ** 0.5
    mag_b = sum(x ** 2 for x in b) ** 0.5
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


# ═══════════════════════════════════════════════════════════════
# TYPE 1 — Exact Match Cache
# ═══════════════════════════════════════════════════════════════
class ExactRequest(BaseModel):
    query: str
    model_tier: str = "medium"

@router.post("/exact")
def exact_cache_query(req: ExactRequest):
    query     = req.query.strip()
    cache_key = hashlib.md5((query + req.model_tier).encode()).hexdigest()
    model     = MODELS[req.model_tier]

    # Cache HIT
    if cache_key in exact_cache:
        entry = exact_cache[cache_key]
        entry["hits"] += 1
        return {
            "cache_result": "hit",
            "answer":       entry["answer"],
            "latency_ms":   2,          # near-instant from memory
            "tokens_used":  0,
            "cost_usd":     0.0,
            "saved_usd":    round(entry["original_cost"], 6),
            "hit_count":    entry["hits"],
            "cache_key":    cache_key[:12] + "...",
            "model":        model["name"],
            "cache_size":   len(exact_cache),
        }

    # Cache MISS — call the model
    start = time.time()
    resp  = groq_client().chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=400,
        temperature=0.3,
        messages=[
            {"role": "system", "content": model["system"]},
            {"role": "user",   "content": query},
        ],
    )
    latency = int((time.time() - start) * 1000)
    answer  = resp.choices[0].message.content.strip()
    in_tok  = resp.usage.prompt_tokens
    out_tok = resp.usage.completion_tokens
    cost    = (in_tok / 1e6) * model["input_cost_per_1m"] + \
              (out_tok / 1e6) * model["output_cost_per_1m"]

    # Store in cache
    exact_cache[cache_key] = {
        "answer":        answer,
        "hits":          0,
        "original_cost": round(cost, 6),
        "created_at":    time.time(),
        "tokens":        in_tok + out_tok,
    }

    return {
        "cache_result": "miss",
        "answer":       answer,
        "latency_ms":   latency,
        "tokens_used":  in_tok + out_tok,
        "cost_usd":     round(cost, 6),
        "saved_usd":    0.0,
        "hit_count":    0,
        "cache_key":    cache_key[:12] + "...",
        "model":        model["name"],
        "cache_size":   len(exact_cache),
    }


@router.post("/exact/clear")
def clear_exact_cache():
    exact_cache.clear()
    return {"cleared": True, "cache_size": 0}


@router.get("/exact/stats")
def exact_cache_stats():
    total_hits  = sum(e["hits"] for e in exact_cache.values())
    total_saved = sum(e["hits"] * e["original_cost"] for e in exact_cache.values())
    return {
        "entries":     len(exact_cache),
        "total_hits":  total_hits,
        "total_saved": round(total_saved, 6),
        "entries_detail": [
            {
                "key":   k[:12] + "...",
                "hits":  v["hits"],
                "cost":  v["original_cost"],
                "saved": round(v["hits"] * v["original_cost"], 6),
            }
            for k, v in exact_cache.items()
        ],
    }


# ═══════════════════════════════════════════════════════════════
# TYPE 2 — Semantic Cache
# ═══════════════════════════════════════════════════════════════
class SemanticRequest(BaseModel):
    query:      str
    threshold:  float = 0.88   # similarity threshold 0-1
    model_tier: str   = "medium"

@router.post("/semantic")
def semantic_cache_query(req: SemanticRequest):
    query     = req.query.strip()
    model     = MODELS[req.model_tier]
    threshold = req.threshold

    # Get embedding for incoming query
    query_vec = get_embedding(query)

    # Check semantic cache
    best_score = 0.0
    best_entry = None
    for entry in semantic_cache:
        score = cosine_similarity(query_vec, entry["embedding"])
        if score > best_score:
            best_score = score
            best_entry = entry

    best_score_rounded = round(best_score, 4)

    # Cache HIT
    if best_entry and best_score >= threshold:
        best_entry["hits"] += 1
        return {
            "cache_result":     "hit",
            "answer":           best_entry["answer"],
            "matched_query":    best_entry["query"],
            "similarity_score": best_score_rounded,
            "threshold":        threshold,
            "latency_ms":       5,
            "tokens_used":      0,
            "cost_usd":         0.0,
            "saved_usd":        round(best_entry["original_cost"], 6),
            "hit_count":        best_entry["hits"],
            "model":            model["name"],
            "cache_size":       len(semantic_cache),
        }

    # Cache MISS
    start = time.time()
    resp  = groq_client().chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=400,
        temperature=0.3,
        messages=[
            {"role": "system", "content": model["system"]},
            {"role": "user",   "content": query},
        ],
    )
    latency = int((time.time() - start) * 1000)
    answer  = resp.choices[0].message.content.strip()
    in_tok  = resp.usage.prompt_tokens
    out_tok = resp.usage.completion_tokens
    cost    = (in_tok / 1e6) * model["input_cost_per_1m"] + \
              (out_tok / 1e6) * model["output_cost_per_1m"]

    # Store in semantic cache
    semantic_cache.append({
        "query":         query,
        "answer":        answer,
        "embedding":     query_vec,
        "hits":          0,
        "original_cost": round(cost, 6),
        "tokens":        in_tok + out_tok,
    })

    return {
        "cache_result":     "miss",
        "answer":           answer,
        "matched_query":    None,
        "similarity_score": best_score_rounded,
        "threshold":        threshold,
        "latency_ms":       latency,
        "tokens_used":      in_tok + out_tok,
        "cost_usd":         round(cost, 6),
        "saved_usd":        0.0,
        "hit_count":        0,
        "model":            model["name"],
        "cache_size":       len(semantic_cache),
    }


@router.post("/semantic/clear")
def clear_semantic_cache():
    semantic_cache.clear()
    return {"cleared": True, "cache_size": 0}


@router.get("/semantic/entries")
def semantic_cache_entries():
    return {
        "entries": [
            {
                "query": e["query"],
                "hits":  e["hits"],
                "cost":  e["original_cost"],
                "saved": round(e["hits"] * e["original_cost"], 6),
            }
            for e in semantic_cache
        ]
    }


# ═══════════════════════════════════════════════════════════════
# TYPE 3 — Prefix Cache Calculator (honest math)
# ═══════════════════════════════════════════════════════════════
class PrefixRequest(BaseModel):
    system_prompt:      str
    avg_user_msg_tokens: int = 50
    requests_per_day:   int = 1000
    num_distinct_prompts: int = 1   # key param — 1 = shared, 1000 = per-user
    model_tier:         str = "large"

@router.post("/prefix")
def prefix_cache_calc(req: PrefixRequest):
    model          = MODELS[req.model_tier]
    sys_tokens     = count_tokens(req.system_prompt)
    user_tokens    = req.avg_user_msg_tokens
    rpd            = req.requests_per_day
    n_prompts      = req.num_distinct_prompts

    # Anthropic prefix cache pricing (as % of normal)
    CACHE_WRITE_MULTIPLIER = 1.25   # 25% MORE expensive to write
    CACHE_READ_MULTIPLIER  = 0.10   # 90% cheaper to read

    input_price = model["input_cost_per_1m"] / 1e6  # per token

    # ── Without prefix caching ──
    cost_per_req_no_cache  = (sys_tokens + user_tokens) * input_price
    cost_per_day_no_cache  = cost_per_req_no_cache * rpd
    cost_per_month_no_cache= cost_per_day_no_cache * 30

    # ── With prefix caching ──
    # Each distinct prompt is written once per day (TTL ~5 min to 1 hour typically)
    # Conservative: assume cache written once per hour = 24 writes/day per distinct prompt
    writes_per_day = 24 * n_prompts
    reads_per_day  = max(0, rpd - writes_per_day)

    cost_write_per_day = writes_per_day * sys_tokens * input_price * CACHE_WRITE_MULTIPLIER
    cost_read_per_day  = reads_per_day  * sys_tokens * input_price * CACHE_READ_MULTIPLIER
    cost_user_per_day  = rpd * user_tokens * input_price  # user tokens always full price

    cost_per_day_with_cache   = cost_write_per_day + cost_read_per_day + cost_user_per_day
    cost_per_month_with_cache = cost_per_day_with_cache * 30

    saving_per_day   = cost_per_day_no_cache - cost_per_day_with_cache
    saving_pct       = round(saving_per_day / cost_per_day_no_cache * 100, 1) if cost_per_day_no_cache > 0 else 0
    saving_per_month = saving_per_day * 30

    # Break-even: how many requests until cache savings exceed write overhead
    # Each cache write costs MORE than normal. Break-even per distinct prompt:
    extra_write_cost_per_prompt = sys_tokens * input_price * (CACHE_WRITE_MULTIPLIER - 1)
    saving_per_read             = sys_tokens * input_price * (1 - CACHE_READ_MULTIPLIER)
    breakeven_requests          = (extra_write_cost_per_prompt / saving_per_read) if saving_per_read > 0 else 999

    # Is caching worth it?
    worthwhile = saving_per_day > 0

    return {
        "system_prompt_tokens":      sys_tokens,
        "user_message_tokens":       user_tokens,
        "requests_per_day":          rpd,
        "num_distinct_prompts":      n_prompts,
        "model":                     model["name"],
        "pricing": {
            "normal_input_per_1m":   model["input_cost_per_1m"],
            "cache_write_per_1m":    round(model["input_cost_per_1m"] * CACHE_WRITE_MULTIPLIER, 2),
            "cache_read_per_1m":     round(model["input_cost_per_1m"] * CACHE_READ_MULTIPLIER, 2),
        },
        "without_cache": {
            "cost_per_request": round(cost_per_req_no_cache, 6),
            "cost_per_day":     round(cost_per_day_no_cache, 4),
            "cost_per_month":   round(cost_per_month_no_cache, 2),
        },
        "with_cache": {
            "writes_per_day":   writes_per_day,
            "reads_per_day":    reads_per_day,
            "cost_write_day":   round(cost_write_per_day, 4),
            "cost_read_day":    round(cost_read_per_day, 4),
            "cost_user_day":    round(cost_user_per_day, 4),
            "cost_per_day":     round(cost_per_day_with_cache, 4),
            "cost_per_month":   round(cost_per_month_with_cache, 2),
        },
        "savings": {
            "per_day":          round(saving_per_day, 4),
            "per_month":        round(saving_per_month, 2),
            "saving_pct":       saving_pct,
            "worthwhile":       worthwhile,
            "breakeven_reqs":   round(breakeven_requests, 1),
        },
        "verdict": _verdict(n_prompts, saving_pct, breakeven_requests, rpd),
    }

def _verdict(n_prompts, saving_pct, breakeven, rpd) -> str:
    if n_prompts == 1:
        return f"✅ Excellent candidate for prefix caching. Single shared prompt with {saving_pct}% savings — break-even after just {breakeven:.1f} requests."
    elif n_prompts <= 5:
        return f"✅ Good candidate. {n_prompts} distinct prompts is manageable — each gets reused enough to justify caching. {saving_pct}% savings."
    elif n_prompts <= 20:
        return f"⚠️ Moderate benefit. {n_prompts} distinct prompts reduces hit rate per entry. Monitor whether actual hit rate justifies the write overhead."
    else:
        if saving_pct <= 0:
            return f"❌ Not recommended. {n_prompts} distinct prompts means each entry is rarely reused. Cache write overhead exceeds read savings — caching increases cost."
        else:
            return f"⚠️ Marginal benefit with {n_prompts} distinct prompts. Consider consolidating prompts into fewer templates to improve hit rate."