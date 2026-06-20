"""
compression.py — Prompt Compression APIRouter
3 techniques: linguistic, semantic, conversation history.
Mounted at /api/compression by main.py
"""
from fastapi import APIRouter
from openai import OpenAI
from pydantic import BaseModel
import os

router = APIRouter()

# Shared model config (mirrors routing.py — single source of truth in main.py)
from routing import MODELS, GROQ_ROUTER_MODEL, GROQ_BASE_URL, LARGE_MODEL

# ═══════════════════════════════════════════════════════════════
# PROMPT COMPRESSION — 3 techniques
# ═══════════════════════════════════════════════════════════════

def count_tokens(text: str) -> int:
    """Rough token estimator: ~0.75 words per token (GPT rule of thumb)."""
    return max(1, int(len(text.split()) / 0.75))

def token_cost(tokens: int, model_tier: str, direction: str = "input") -> float:
    key = "input_cost_per_1m" if direction == "input" else "output_cost_per_1m"
    return (tokens / 1_000_000) * MODELS[model_tier][key]


# ── Technique 1: Linguistic Compression ─────────────────────────
class LinguisticRequest(BaseModel):
    system_prompt: str
    target_model: str = "large"   # which tier will use this prompt
    requests_per_day: int = 1000  # for monthly savings projection

@router.post("/compress/linguistic")
def compress_linguistic(req: LinguisticRequest):
    client = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=GROQ_BASE_URL)

    original_tokens = count_tokens(req.system_prompt)

    compress_resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=800,
        temperature=0.1,
        messages=[
            {"role": "system", "content": """You are an expert prompt engineer specialising in token reduction.

Your job: rewrite the system prompt to be shorter while keeping EVERY instruction intact.

WHAT TO REMOVE:
- Filler openers: "please", "always remember to", "make sure you", "it is important that", "you should always"
- Redundant repetition: if the same rule appears twice in different words, keep it once
- Obvious politeness: "be friendly", "be warm", "be empathetic" → implied, remove
- Verbose phrasing: "you must make sure to always" → just state the rule directly

WHAT YOU MUST KEEP (never remove):
- Role/identity definition ("You are a medical assistant", "You are a support agent for X")
- Hard constraints ("never share passwords", "do not diagnose", "escalate to finance team")
- Safety instructions ("recommend 911 for chest pain", "do not suggest medications")
- Disclaimers ("remind users you are not a doctor")
- Specific thresholds or values ("disputes above $500", "within 14 days")
- Any instruction that changes the behaviour of the model

FORMAT RULES:
- Output the compressed prompt directly — no preamble, no explanation
- Keep it as flowing prose or short directives, not bullet points unless original used them
- Preserve the original structure (role first, then constraints, then behaviours)
- Target 40-60% of original length — aggressive but not destructive"""},
            {"role": "user", "content": f"Compress this system prompt, keeping all functional instructions:\n\n{req.system_prompt}"},
        ],
    )
    compressed = compress_resp.choices[0].message.content.strip()
    compressed_tokens = count_tokens(compressed)

    reduction_pct = round((1 - compressed_tokens / original_tokens) * 100, 1)

    # Cost per request (input only — system prompt is input)
    cost_before = token_cost(original_tokens,   req.target_model, "input")
    cost_after  = token_cost(compressed_tokens, req.target_model, "input")
    saving_per_req = cost_before - cost_after

    # Monthly projection
    monthly_saving = saving_per_req * req.requests_per_day * 30

    return {
        "original":          req.system_prompt,
        "compressed":        compressed,
        "original_tokens":   original_tokens,
        "compressed_tokens": compressed_tokens,
        "reduction_pct":     reduction_pct,
        "cost_per_request": {
            "before_usd": round(cost_before, 7),
            "after_usd":  round(cost_after, 7),
            "saving_usd": round(saving_per_req, 7),
        },
        "monthly_projection": {
            "requests_per_day": req.requests_per_day,
            "saving_usd":       round(monthly_saving, 2),
        },
        "target_model": MODELS[req.target_model]["name"],
    }


# ── Technique 2: Semantic / Document Compression ────────────────
class SemanticRequest(BaseModel):
    document: str
    question: str
    answer_model: str = "large"   # expensive model that will answer

@router.post("/compress/semantic")
def compress_semantic(req: SemanticRequest):
    client = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=GROQ_BASE_URL)

    doc_tokens = count_tokens(req.document)
    q_tokens   = count_tokens(req.question)

    # Step 1: cheap model extracts only relevant parts
    extract_resp = client.chat.completions.create(
        model=GROQ_ROUTER_MODEL,   # cheapest — just extracting
        max_tokens=600,
        temperature=0.1,
        messages=[
            {"role": "system", "content": "Extract only the sentences and facts from the document that are directly relevant to answering the question. Output extracted text only — no intro, no explanation. If a section is irrelevant, skip it entirely."},
            {"role": "user",   "content": f"Question: {req.question}\n\nDocument:\n{req.document}"},
        ],
    )
    extracted = extract_resp.choices[0].message.content.strip()
    extracted_tokens = count_tokens(extracted)

    # Step 2: expensive model answers from compressed context
    answer_resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=500,
        temperature=0.3,
        messages=[
            {"role": "system", "content": MODELS[req.answer_model]["system"]},
            {"role": "user",   "content": f"Context:\n{extracted}\n\nQuestion: {req.question}"},
        ],
    )
    answer = answer_resp.choices[0].message.content.strip()

    # Also get answer from full doc for quality comparison
    full_answer_resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=500,
        temperature=0.3,
        messages=[
            {"role": "system", "content": MODELS[req.answer_model]["system"]},
            {"role": "user",   "content": f"Context:\n{req.document}\n\nQuestion: {req.question}"},
        ],
    )
    full_answer = full_answer_resp.choices[0].message.content.strip()

    # Cost math — the expensive model only sees extracted tokens
    answer_model = MODELS[req.answer_model]
    GROQ_IN = 0.05 / 1_000_000

    cost_without = (doc_tokens + q_tokens) / 1_000_000 * answer_model["input_cost_per_1m"]
    cost_with    = (extracted_tokens + q_tokens) / 1_000_000 * answer_model["input_cost_per_1m"] + \
                   (doc_tokens + q_tokens) * GROQ_IN   # extractor cost

    reduction_pct = round((1 - extracted_tokens / doc_tokens) * 100, 1)
    saving_pct    = round((cost_without - cost_with) / cost_without * 100, 1) if cost_without > 0 else 0

    return {
        "question":          req.question,
        "document_tokens":   doc_tokens,
        "extracted_tokens":  extracted_tokens,
        "reduction_pct":     reduction_pct,
        "extracted_context": extracted,
        "answer_compressed": answer,
        "answer_full_doc":   full_answer,
        "cost": {
            "without_compression_usd": round(cost_without, 6),
            "with_compression_usd":    round(cost_with, 6),
            "saving_pct":              saving_pct,
        },
        "answer_model": answer_model["name"],
        "extractor_model": "Llama 3.1 8B (Groq free)",
    }


# ── Technique 3: Conversation History Compression ───────────────
class ConversationRequest(BaseModel):
    history: list   # [{"role": "user"/"assistant", "content": "..."}]
    keep_recent: int = 3   # how many recent turns to keep verbatim
    answer_model: str = "medium"

@router.post("/compress/conversation")
def compress_conversation(req: ConversationRequest):
    client = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=GROQ_BASE_URL)

    history = req.history

    # Defensive: flatten if frontend accidentally sent [[...]] instead of [...]
    if history and isinstance(history[0], list):
        history = history[0]

    # Ensure all items are dicts with role/content
    history = [m for m in history if isinstance(m, dict) and "role" in m and "content" in m]
    if not history:
        return {"error": "Invalid history format — expected list of {role, content} objects"}

    keep    = req.keep_recent * 2   # each "turn" = user + assistant message

    # Split: old turns to compress, recent turns to keep
    old_turns    = history[:-keep] if len(history) > keep else []
    recent_turns = history[-keep:] if len(history) > keep else history

    # Count tokens in full history
    full_text   = " ".join(m["content"] for m in history)
    old_text    = " ".join(m["content"] for m in old_turns)
    recent_text = " ".join(m["content"] for m in recent_turns)

    full_tokens   = count_tokens(full_text)
    old_tokens    = count_tokens(old_text)
    recent_tokens = count_tokens(recent_text)

    summary = ""
    summary_tokens = 0

    if old_turns:
        # Compress old turns into a summary using cheap model
        old_formatted = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in old_turns)
        summary_resp = client.chat.completions.create(
            model=GROQ_ROUTER_MODEL,
            max_tokens=200,
            temperature=0.1,
            messages=[
                {"role": "system", "content": "Summarise this conversation history into 3-5 bullet points of key facts, decisions, and context established. Be concise. Output only the bullets."},
                {"role": "user",   "content": old_formatted},
            ],
        )
        summary        = summary_resp.choices[0].message.content.strip()
        summary_tokens = count_tokens(summary)

    # What the next API call would look like with and without compression
    compressed_context_tokens = summary_tokens + recent_tokens
    reduction_pct = round((1 - compressed_context_tokens / full_tokens) * 100, 1) if full_tokens > 0 else 0

    answer_model = MODELS[req.answer_model]
    cost_full       = token_cost(full_tokens,               req.answer_model, "input")
    cost_compressed = token_cost(compressed_context_tokens, req.answer_model, "input")
    saving_pct      = round((cost_full - cost_compressed) / cost_full * 100, 1) if cost_full > 0 else 0

    return {
        "total_turns":      len(history),
        "old_turns":        len(old_turns),
        "kept_turns":       len(recent_turns),
        "full_tokens":      full_tokens,
        "old_tokens":       old_tokens,
        "summary_tokens":   summary_tokens,
        "recent_tokens":    recent_tokens,
        "compressed_tokens":compressed_context_tokens,
        "reduction_pct":    reduction_pct,
        "summary":          summary,
        "recent_turns":     recent_turns,
        "cost": {
            "full_history_usd":       round(cost_full, 6),
            "compressed_history_usd": round(cost_compressed, 6),
            "saving_pct":             saving_pct,
        },
        "answer_model": answer_model["name"],
    }