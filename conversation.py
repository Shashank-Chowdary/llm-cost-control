"""
conversation.py — Conversation Summarisation APIRouter
Live chat with automatic summarisation after every N turns.
Mounted at /api/conversation by main.py
"""
from fastapi import APIRouter
from openai import OpenAI
from pydantic import BaseModel
from typing import Optional
import os
from routing import MODELS, GROQ_ROUTER_MODEL, GROQ_BASE_URL

router = APIRouter()

def groq_client():
    return OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=GROQ_BASE_URL)

def count_tokens(text: str) -> int:
    return max(1, int(len(text.split()) / 0.75))


# ── Request / Response schemas ────────────────────────────────
class ChatRequest(BaseModel):
    message:        str
    history:        list         # [{role, content, tokens}]
    summary:        Optional[str] = None  # existing summary if any
    model_tier:     str = "medium"
    summarise_every: int = 4     # auto-summarise after every N turns


# ── Main chat endpoint ────────────────────────────────────────
@router.post("/chat")
def chat(req: ChatRequest):
    client     = groq_client()
    model      = MODELS[req.model_tier]
    history    = req.history
    summary    = req.summary or ""
    new_msg    = req.message.strip()

    # ── Build messages for the API call ──────────────────────
    messages = []

    # If we have a summary, prepend it as a system context block
    if summary:
        messages.append({
            "role":    "system",
            "content": f"Summary of earlier conversation:\n{summary}\n\nContinue naturally from this context."
        })

    # Add recent history verbatim
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})

    # Add new user message
    messages.append({"role": "user", "content": new_msg})

    # ── Call the model ────────────────────────────────────────
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=400,
        temperature=0.7,
        messages=messages,
    )
    answer  = resp.choices[0].message.content.strip()
    in_tok  = resp.usage.prompt_tokens
    out_tok = resp.usage.completion_tokens

    # ── Cost calculation ──────────────────────────────────────
    cost = (in_tok / 1e6) * model["input_cost_per_1m"] + \
           (out_tok / 1e6) * model["output_cost_per_1m"]

    # What this same call would cost WITHOUT summarisation
    # (i.e. if full raw history was sent instead of summary)
    full_history_tokens = sum(t.get("tokens", 0) for t in history)
    summary_tokens      = count_tokens(summary) if summary else 0
    tokens_saved        = max(0, full_history_tokens - summary_tokens)
    cost_saved          = (tokens_saved / 1e6) * model["input_cost_per_1m"]

    # ── Update history ────────────────────────────────────────
    new_history = history + [
        {"role": "user",      "content": new_msg, "tokens": count_tokens(new_msg)},
        {"role": "assistant", "content": answer,  "tokens": out_tok},
    ]

    # ── Auto-summarise check ──────────────────────────────────
    # Count full turns (user+assistant pairs) in history
    full_turns    = len(new_history) // 2
    should_summarise = (full_turns > 0 and full_turns % req.summarise_every == 0)

    new_summary    = summary
    summarised_now = False
    turns_compressed = 0

    if should_summarise:
        # Keep last 2 turns verbatim, summarise everything before
        keep         = 4   # 2 turns = 4 messages
        old_turns    = new_history[:-keep] if len(new_history) > keep else []
        recent_turns = new_history[-keep:] if len(new_history) > keep else new_history

        if old_turns:
            # Build text of old turns to summarise
            old_text = "\n".join(
                f"{t['role'].upper()}: {t['content']}" for t in old_turns
            )
            if summary:
                old_text = f"Previous summary:\n{summary}\n\nNew turns:\n{old_text}"

            sum_resp = client.chat.completions.create(
                model=GROQ_ROUTER_MODEL,   # free, fast
                max_tokens=200,
                temperature=0.1,
                messages=[
                    {"role": "system", "content": "Summarise this conversation into 4-5 concise bullet points capturing key facts, decisions, and context. Output only the bullets."},
                    {"role": "user",   "content": old_text},
                ],
            )
            new_summary      = sum_resp.choices[0].message.content.strip()
            new_history      = recent_turns
            summarised_now   = True
            turns_compressed = len(old_turns) // 2

    # ── Token counts for display ──────────────────────────────
    context_tokens_sent = in_tok   # actual tokens sent this call
    total_raw_tokens    = full_history_tokens + count_tokens(new_msg)

    return {
        "answer":           answer,
        "history":          new_history,
        "summary":          new_summary,
        "summarised_now":   summarised_now,
        "turns_compressed": turns_compressed,
        "model":            model["name"],
        "tokens": {
            "sent_this_call":    in_tok,
            "output_this_call":  out_tok,
            "full_raw_would_be": total_raw_tokens,
            "tokens_saved":      tokens_saved,
            "summary_tokens":    count_tokens(new_summary) if new_summary else 0,
        },
        "cost": {
            "this_call_usd":  round(cost, 6),
            "saved_usd":      round(cost_saved, 6),
        },
    }