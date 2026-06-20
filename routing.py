"""
routing.py — Model Routing APIRouter
Single-query routing + hierarchical subtask routing endpoints.
Mounted at /api/routing by main.py
"""
from fastapi import APIRouter
from openai import OpenAI
from pydantic import BaseModel
import json, os

router = APIRouter()

# ── Groq config ───────────────────────────────────────────────
GROQ_ROUTER_MODEL = "llama-3.1-8b-instant"
GROQ_BASE_URL     = "https://api.groq.com/openai/v1"

# ── Model tiers (real pricing) ────────────────────────────────
MODELS = {
    "small": {
        "name":              "GPT-4o Mini",
        "provider":          "OpenAI",
        "input_cost_per_1m":  0.15,
        "output_cost_per_1m": 0.60,
        "system": "You are a fast, concise assistant. Answer in 2–3 sentences max. Be direct.",
        "typical_use":       "Simple facts, classification, extraction, short lookups",
    },
    "medium": {
        "name":              "Gemini 1.5 Pro",
        "provider":          "Google",
        "input_cost_per_1m":  1.25,
        "output_cost_per_1m": 5.00,
        "system": "You are a helpful assistant. Give clear, well-structured answers.",
        "typical_use":       "Summaries, code, explanations, moderate reasoning",
    },
    "large": {
        "name":              "Claude Opus 4.6",
        "provider":          "Anthropic",
        "input_cost_per_1m":  15.00,
        "output_cost_per_1m": 75.00,
        "system": "You are an expert analyst. Give thorough, nuanced responses with multiple perspectives.",
        "typical_use":       "Deep analysis, strategy, legal/medical/geopolitical reasoning",
    },
}

LARGE_MODEL       = MODELS["large"]
GROQ_IN_COST      = 0.05   # $ per 1M tokens
GROQ_OUT_COST     = 0.08

# ── Router system prompt ──────────────────────────────────────
ROUTER_SYSTEM = """You are a query complexity router for an LLM cost-optimization system.

Your job: read a user query and decide which model tier should handle it.

Tiers:
- small  → simple facts, math, yes/no, classification, extraction, short lookups
- medium → summaries, code generation, explanations, moderate reasoning
- large  → deep analysis, multi-step reasoning, geopolitical/legal/medical strategy, long-form expert writing

Return ONLY valid JSON, no preamble, no markdown fences. Schema:
{
  "tier": "small" | "medium" | "large",
  "reason": "<one sentence explaining the routing decision>",
  "signals": {
    "query_length":   <0-100>,
    "complexity":     <0-100>,
    "domain_risk":    <0-100>,
    "task_depth":     <0-100>,
    "code_technical": <0-100>
  },
  "confidence": <0-100>
}"""

# ── Decomposer system prompt ──────────────────────────────────
DECOMPOSER_SYSTEM = """You are a task decomposition engine for an LLM cost-optimization system.

You have three model tiers available. Here is their REAL pricing:

  small  → GPT-4o Mini      → $0.15 input / $0.60 output  per 1M tokens
  medium → Gemini 1.5 Pro   → $1.25 input / $5.00 output  per 1M tokens
  large  → Claude Opus 4.6  → $15.00 input / $75.00 output per 1M tokens

A typical subtask response is 100-400 tokens output and 200-600 tokens input.
Cost example for a 300-token output subtask:
  small  → ~$0.00018
  medium → ~$0.0015
  large  → ~$0.023   ← 15x more than medium, 128x more than small

YOUR JOB: For each subtask, ask yourself two questions:
  1. What is the MINIMUM model capability needed to do this correctly?
  2. Is the quality difference worth the price difference?

Use this reasoning framework for tier selection:

  small when: The task is mechanical — classify, extract, label, count, sort, format.
              No judgment needed. Example: "classify each email as billing/technical/service"

  medium when: The task needs language understanding, writing, or moderate reasoning.
               Example: "write a resolution response", "summarize patterns", "explain a concept",
               "identify trends", "write code", "draft an email"

  large when: The task genuinely requires expert-level judgment a mid-tier model would fail at.
              Ask: "Would a competent human generalist fail at this?" If no → use medium.
              Example: Novel legal strategy, medical diagnosis from ambiguous symptoms.
              NOT: "analyze patterns", "summarize risks", "recommend strategy" — these are medium.

  !! HARD LIMIT: Use large for AT MOST 1 subtask per decomposition.
     Each large subtask costs ~$0.046. Two = $0.092 which EXCEEDS a single Opus call.

DECOMPOSITION DECISION:
  - Decompose only if subtasks are at genuinely DIFFERENT tiers (mixing small with medium/large)
  - If all subtasks would be the same tier → return needs_decomposition: false
  - Single unified reasoning tasks → return needs_decomposition: false
  - Aggregator never needs large tier

Return ONLY valid JSON, no preamble, no markdown fences.

If no decomposition needed:
{
  "needs_decomposition": false,
  "reason": "<why>",
  "suggested_tier": "small" | "medium" | "large"
}

If decomposition needed:
{
  "needs_decomposition": true,
  "subtasks": [
    {
      "id": 1,
      "title": "<short title, max 6 words>",
      "description": "<what this subtask does>",
      "prompt": "<full self-contained prompt — include ALL relevant data from the original task inline>",
      "tier": "small" | "medium" | "large",
      "reason": "<cost-quality reasoning: why is this the cheapest tier that does the job correctly?>"
    }
  ],
  "aggregator_tier": "small" | "medium",
  "decomposition_reason": "<what cost saving this decomposition achieves>"
}"""


# ── Helper functions ──────────────────────────────────────────
def groq_client():
    return OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=GROQ_BASE_URL)


def llm_route(query: str) -> dict:
    """Ask Llama on Groq to classify query complexity and pick a tier."""
    resp = groq_client().chat.completions.create(
        model=GROQ_ROUTER_MODEL,
        max_tokens=300,
        temperature=0.1,
        messages=[
            {"role": "system", "content": ROUTER_SYSTEM},
            {"role": "user",   "content": f"Route this query: {query}"},
        ],
    )
    raw = resp.choices[0].message.content.strip()
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    routing = json.loads(raw.strip())
    if routing.get("tier") not in MODELS:
        routing["tier"] = "medium"
    routing["router_tokens"] = {
        "input":  resp.usage.prompt_tokens,
        "output": resp.usage.completion_tokens,
    }
    return routing


def simulate_response(query: str, tier: str) -> dict:
    """Generate a response using Groq Llama 70B, priced at the tier model's rates."""
    model = MODELS[tier]
    resp  = groq_client().chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=800 if tier == "large" else 400 if tier == "medium" else 150,
        temperature=0.7,
        messages=[
            {"role": "system", "content": model["system"]},
            {"role": "user",   "content": query},
        ],
    )
    return {
        "answer":       resp.choices[0].message.content.strip(),
        "input_tokens": resp.usage.prompt_tokens,
        "output_tokens":resp.usage.completion_tokens,
    }


def estimate_single_call_cost(task: str, tier: str) -> dict:
    """Run a single call and return real token counts + cost at that tier's pricing."""
    model = MODELS[tier]
    resp  = groq_client().chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=800,
        temperature=0.7,
        messages=[
            {"role": "system", "content": model["system"]},
            {"role": "user",   "content": task},
        ],
    )
    in_tok  = resp.usage.prompt_tokens
    out_tok = resp.usage.completion_tokens
    cost    = (in_tok / 1e6) * model["input_cost_per_1m"] + \
              (out_tok / 1e6) * model["output_cost_per_1m"]
    return {
        "answer":       resp.choices[0].message.content.strip(),
        "input_tokens": in_tok,
        "output_tokens":out_tok,
        "cost_usd":     round(cost, 6),
    }


def decompose_task(task: str) -> dict:
    """Ask Llama 70B on Groq to decide if decomposition is needed and plan subtasks."""
    resp = groq_client().chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=2000,
        temperature=0.1,
        messages=[
            {"role": "system", "content": DECOMPOSER_SYSTEM},
            {"role": "user",   "content": f"Analyze this task: {task}"},
        ],
    )
    raw = resp.choices[0].message.content.strip()
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        decomposition = json.loads(raw)
    except json.JSONDecodeError:
        try:
            opens     = raw.count('{') - raw.count('}')
            arr_opens = raw.count('[') - raw.count(']')
            if raw[-1] not in ('}', ']', '"'):
                raw += '"'
            raw += '}' * opens + ']' * arr_opens
            decomposition = json.loads(raw)
        except Exception:
            decomposition = {
                "needs_decomposition": False,
                "reason": "Decomposer response truncated — routing as single medium call.",
                "suggested_tier": "medium",
            }

    decomposition["decomposer_tokens"] = {
        "input":  resp.usage.prompt_tokens,
        "output": resp.usage.completion_tokens,
    }
    return decomposition


def execute_subtask(prompt: str, tier: str) -> dict:
    """Execute one subtask via Groq, priced at tier model rates."""
    model = MODELS[tier]
    resp  = groq_client().chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=600 if tier == "large" else 300 if tier == "medium" else 120,
        temperature=0.7,
        messages=[
            {"role": "system", "content": model["system"]},
            {"role": "user",   "content": prompt},
        ],
    )
    return {
        "answer":       resp.choices[0].message.content.strip(),
        "input_tokens": resp.usage.prompt_tokens,
        "output_tokens":resp.usage.completion_tokens,
    }


def compress_subtask(title: str, answer: str) -> str:
    """Compress a subtask answer to bullet points using free Llama 8B."""
    resp = groq_client().chat.completions.create(
        model=GROQ_ROUTER_MODEL,
        max_tokens=120,
        temperature=0.1,
        messages=[
            {"role": "system", "content": "Compress the following into 2-3 bullet points of key facts only. No intro, no fluff."},
            {"role": "user",   "content": f"Section: {title}\n\n{answer}"},
        ],
    )
    return resp.choices[0].message.content.strip()


def aggregate_results(task: str, subtask_results: list, agg_tier: str) -> dict:
    """Compress each subtask then aggregate into a final coherent answer."""
    model = MODELS[agg_tier]

    compressed_parts = []
    for r in subtask_results:
        compressed = compress_subtask(r["title"], r["answer"])
        compressed_parts.append(f"[{r['title']}]\n{compressed}")

    parts  = "\n\n".join(compressed_parts)
    prompt = f"Original task: {task}\n\nKey findings:\n{parts}\n\nWrite a single coherent, well-structured final response."

    resp = groq_client().chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=600,
        temperature=0.5,
        messages=[
            {"role": "system", "content": model["system"]},
            {"role": "user",   "content": prompt},
        ],
    )
    return {
        "answer":       resp.choices[0].message.content.strip(),
        "input_tokens": resp.usage.prompt_tokens,
        "output_tokens":resp.usage.completion_tokens,
    }


# ── Request schemas ───────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str

class SubtaskRequest(BaseModel):
    task: str


# ── Endpoint: single query routing ───────────────────────────
@router.post("/route")
def route_query(req: QueryRequest):
    query = req.query.strip()
    if not query:
        return {"error": "Empty query"}

    # Step 1 — Router picks tier
    routing = llm_route(query)
    tier    = routing["tier"]
    model   = MODELS[tier]

    # Step 2 — Generate response
    result  = simulate_response(query, tier)
    answer  = result["answer"]
    in_tok  = result["input_tokens"]
    out_tok = result["output_tokens"]

    # Step 3 — Cost math
    r_in  = routing["router_tokens"]["input"]
    r_out = routing["router_tokens"]["output"]
    router_cost    = (r_in  / 1e6) * GROQ_IN_COST + (r_out / 1e6) * GROQ_OUT_COST
    responder_cost = (in_tok / 1e6) * model["input_cost_per_1m"] + \
                     (out_tok / 1e6) * model["output_cost_per_1m"]
    actual_cost    = router_cost + responder_cost

    # Real Opus baseline
    if tier == "large":
        large_cost = responder_cost
    else:
        opus_baseline = estimate_single_call_cost(query, "large")
        large_cost    = (opus_baseline["input_tokens"] / 1e6) * LARGE_MODEL["input_cost_per_1m"] + \
                        (opus_baseline["output_tokens"] / 1e6) * LARGE_MODEL["output_cost_per_1m"]

    saving_pct = 0 if tier == "large" else round((large_cost - actual_cost) / large_cost * 100, 1)
    signals    = routing.get("signals", {})

    return {
        "tier":           tier,
        "model_name":     model["name"],
        "model_provider": model["provider"],
        "typical_use":    model["typical_use"],
        "answer":         answer,
        "reason":         routing.get("reason", ""),
        "confidence":     routing.get("confidence", 0),
        "signals": [
            {"label": "Query length",          "score": signals.get("query_length",   0)},
            {"label": "Linguistic complexity", "score": signals.get("complexity",     0)},
            {"label": "Domain sensitivity",    "score": signals.get("domain_risk",    0)},
            {"label": "Task depth required",   "score": signals.get("task_depth",     0)},
            {"label": "Code / technical",      "score": signals.get("code_technical", 0)},
        ],
        "tokens": {
            "router_input":    r_in,
            "router_output":   r_out,
            "responder_input": in_tok,
            "responder_output":out_tok,
            "total":           r_in + r_out + in_tok + out_tok,
        },
        "cost": {
            "router_usd":    round(router_cost, 6),
            "responder_usd": round(responder_cost, 6),
            "actual_usd":    round(actual_cost, 6),
            "large_usd":     round(large_cost, 6),
            "saving_pct":    saving_pct,
        },
        "all_tiers": [
            {
                "tier":        t,
                "name":        m["name"],
                "provider":    m["provider"],
                "typical_use": m["typical_use"],
                "chosen":      t == tier,
                "cost_usd":    round(
                    (in_tok  / 1e6) * m["input_cost_per_1m"] +
                    (out_tok / 1e6) * m["output_cost_per_1m"], 6
                ),
            }
            for t, m in MODELS.items()
        ],
    }


# ── Endpoint: hierarchical subtask routing ────────────────────
@router.post("/route-subtasks")
def route_subtasks(req: SubtaskRequest):
    task = req.task.strip()
    if not task:
        return {"error": "Empty task"}

    # Step 1 — Decompose
    decomposition   = decompose_task(task)
    d_in            = decomposition["decomposer_tokens"]["input"]
    d_out           = decomposition["decomposer_tokens"]["output"]
    decomposer_cost = (d_in / 1e6) * GROQ_IN_COST + (d_out / 1e6) * GROQ_OUT_COST

    # ── Case A: no decomposition needed ──
    if not decomposition.get("needs_decomposition", True):
        suggested_tier = decomposition.get("suggested_tier", "medium")
        single         = estimate_single_call_cost(task, suggested_tier)
        model          = MODELS[suggested_tier]
        single_cost    = single["cost_usd"]
        opus_cost      = (single["input_tokens"]  / 1e6) * LARGE_MODEL["input_cost_per_1m"] + \
                         (single["output_tokens"] / 1e6) * LARGE_MODEL["output_cost_per_1m"]
        return {
            "task":               task,
            "needs_decomposition":False,
            "no_decomp_reason":   decomposition.get("reason", ""),
            "suggested_tier":     suggested_tier,
            "single_call_answer": single["answer"],
            "single_call_model":  model["name"],
            "subtasks":           [],
            "aggregator":         None,
            "cost_summary": {
                "decomposer_usd":   round(decomposer_cost, 6),
                "subtasks_usd":     0.0,
                "aggregator_usd":   0.0,
                "total_actual_usd": round(decomposer_cost + single_cost, 6),
                "single_call_usd":  round(single_cost, 6),
                "opus_single_usd":  round(opus_cost, 6),
                "saving_pct":       round((opus_cost - single_cost) / opus_cost * 100, 1) if opus_cost > 0 else 0,
                "saving_usd":       round(opus_cost - single_cost, 6),
            },
            "total_tokens": d_in + d_out + single["input_tokens"] + single["output_tokens"],
        }

    # ── Case B: execute subtasks ──
    subtasks = decomposition.get("subtasks", [])
    agg_tier = decomposition.get("aggregator_tier", "small")

    # Validate subtasks
    if not subtasks or not isinstance(subtasks, list):
        single      = estimate_single_call_cost(task, "medium")
        model       = MODELS["medium"]
        single_cost = single["cost_usd"]
        opus_cost   = (single["input_tokens"]  / 1e6) * LARGE_MODEL["input_cost_per_1m"] + \
                      (single["output_tokens"] / 1e6) * LARGE_MODEL["output_cost_per_1m"]
        return {
            "task": task, "needs_decomposition": False,
            "no_decomp_reason": "Decomposer returned invalid subtasks — falling back to single medium call.",
            "suggested_tier": "medium", "single_call_answer": single["answer"],
            "single_call_model": model["name"], "subtasks": [], "aggregator": None,
            "cost_summary": {
                "decomposer_usd": round(decomposer_cost, 6), "subtasks_usd": 0.0,
                "aggregator_usd": 0.0, "total_actual_usd": round(decomposer_cost + single_cost, 6),
                "single_call_usd": round(single_cost, 6), "opus_single_usd": round(opus_cost, 6),
                "saving_pct": round((opus_cost - single_cost) / opus_cost * 100, 1) if opus_cost > 0 else 0,
                "saving_usd": round(opus_cost - single_cost, 6),
            },
            "total_tokens": single["input_tokens"] + single["output_tokens"],
        }

    # Validate each subtask fields
    for i, st in enumerate(subtasks):
        if "tier"   not in st or st["tier"] not in MODELS: st["tier"]   = "medium"
        if "reason" not in st:                              st["reason"] = ""
        if "prompt" not in st or not st["prompt"]:         st["prompt"] = task
        if "title"  not in st:                             st["title"]  = f"Subtask {i+1}"
        if "id"     not in st:                             st["id"]     = i + 1

    # Real Opus single-call baseline
    opus_baseline    = estimate_single_call_cost(task, "large")
    honest_opus_cost = (opus_baseline["input_tokens"]  / 1e6) * LARGE_MODEL["input_cost_per_1m"] + \
                       (opus_baseline["output_tokens"] / 1e6) * LARGE_MODEL["output_cost_per_1m"]

    # Cap large tier — max 1 large subtask
    large_count = sum(1 for st in subtasks if st.get("tier") == "large")
    if large_count > 1:
        downgraded = 0
        for st in subtasks:
            if st.get("tier") == "large" and downgraded < large_count - 1:
                st["tier"]   = "medium"
                st["reason"] = st.get("reason", "") + " [auto-downgraded: only 1 large subtask allowed]"
                downgraded  += 1

    subtask_results   = []
    total_actual_cost = decomposer_cost

    for st in subtasks:
        tier   = st.get("tier", "medium")
        if tier not in MODELS: tier = "medium"
        model  = MODELS[tier]
        result = execute_subtask(st.get("prompt", task), tier)

        in_tok  = result["input_tokens"]
        out_tok = result["output_tokens"]
        actual  = (in_tok  / 1e6) * model["input_cost_per_1m"] + \
                  (out_tok / 1e6) * model["output_cost_per_1m"]
        total_actual_cost += actual

        subtask_results.append({
            "id":          st["id"],
            "title":       st["title"],
            "description": st.get("description", ""),
            "tier":        tier,
            "reason":      st.get("reason", ""),
            "model_name":  model["name"],
            "provider":    model["provider"],
            "answer":      result["answer"],
            "tokens":      {"input": in_tok, "output": out_tok, "total": in_tok + out_tok},
            "cost":        {"actual_usd": round(actual, 6)},
        })

    # Aggregate
    agg_model  = MODELS[agg_tier]
    agg_result = aggregate_results(task, subtask_results, agg_tier)
    agg_in     = agg_result["input_tokens"]
    agg_out    = agg_result["output_tokens"]
    agg_cost   = (agg_in  / 1e6) * agg_model["input_cost_per_1m"] + \
                 (agg_out / 1e6) * agg_model["output_cost_per_1m"]
    total_actual_cost += agg_cost

    saving_usd = honest_opus_cost - total_actual_cost
    saving_pct = round(saving_usd / honest_opus_cost * 100, 1) if honest_opus_cost > 0 else 0

    return {
        "task":                 task,
        "needs_decomposition":  True,
        "decomposition_reason": decomposition.get("decomposition_reason", ""),
        "subtasks":             subtask_results,
        "aggregator": {
            "tier":       agg_tier,
            "model_name": agg_model["name"],
            "answer":     agg_result["answer"],
            "cost_usd":   round(agg_cost, 6),
        },
        "cost_summary": {
            "decomposer_usd":   round(decomposer_cost, 6),
            "subtasks_usd":     round(total_actual_cost - decomposer_cost - agg_cost, 6),
            "aggregator_usd":   round(agg_cost, 6),
            "total_actual_usd": round(total_actual_cost, 6),
            "opus_single_usd":  round(honest_opus_cost, 6),
            "saving_pct":       saving_pct,
            "saving_usd":       round(saving_usd, 6),
        },
        "total_tokens": sum(s["tokens"]["total"] for s in subtask_results) + agg_in + agg_out + d_in + d_out,
    }