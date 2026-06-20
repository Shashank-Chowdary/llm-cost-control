"""
budget.py — Agentic Budget Limits APIRouter
Simulates an agentic pipeline with and without token budget constraints.
Mounted at /api/budget by main.py
"""
from fastapi import APIRouter
from openai import OpenAI
from pydantic import BaseModel
from typing import Optional
import os, time
from routing import MODELS, GROQ_ROUTER_MODEL, GROQ_BASE_URL

router = APIRouter()

def groq_client():
    return OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url=GROQ_BASE_URL)

def count_tokens(text: str) -> int:
    return max(1, int(len(text.split()) / 0.75))


# ── Request schema ────────────────────────────────────────────
class AgentRequest(BaseModel):
    task:             str
    model_tier:       str   = "medium"
    budget_tokens:    Optional[int] = None   # None = no budget (unconstrained)
    budget_strategy:  str   = "graceful"     # graceful | warn | strict
    max_steps:        int   = 8


# ── Agent step executor ───────────────────────────────────────
def run_agent_step(
    task: str,
    step_name: str,
    step_prompt: str,
    model_tier: str,
    tokens_used_so_far: int,
    budget_tokens: Optional[int],
    strategy: str,
) -> dict:
    """Run one agent step, respecting budget if set."""

    model = MODELS[model_tier]

    # Build budget context for the agent
    budget_context = ""
    if budget_tokens:
        remaining = budget_tokens - tokens_used_so_far
        pct_used  = round(tokens_used_so_far / budget_tokens * 100, 1)

        if strategy == "graceful":
            budget_context = f"\n\n[BUDGET: {remaining} tokens remaining of {budget_tokens} total ({pct_used}% used). Plan your response accordingly — be concise if budget is low.]"
        elif strategy == "warn" and pct_used >= 80:
            budget_context = f"\n\n[⚠️ BUDGET WARNING: Only {remaining} tokens remaining ({pct_used}% used). Keep response very brief.]"
        elif strategy == "strict":
            budget_context = f"\n\n[STRICT BUDGET: {remaining} tokens remaining. Exceed this and the task stops immediately.]"

    # Check strict budget — hard stop
    if budget_tokens and strategy == "strict":
        remaining = budget_tokens - tokens_used_so_far
        if remaining <= 50:
            return {
                "step_name":   step_name,
                "output":      "[BUDGET EXHAUSTED — task stopped by strict limit]",
                "input_tokens":  0,
                "output_tokens": 0,
                "total_tokens":  0,
                "cost_usd":      0.0,
                "status":        "stopped",
                "budget_remaining": 0,
            }

    full_prompt = step_prompt + budget_context

    resp = groq_client().chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=300 if budget_tokens else 500,   # constrained agents get fewer output tokens
        temperature=0.5,
        messages=[
            {"role": "system", "content": model["system"]},
            {"role": "user",   "content": full_prompt},
        ],
    )
    output   = resp.choices[0].message.content.strip()
    in_tok   = resp.usage.prompt_tokens
    out_tok  = resp.usage.completion_tokens
    total    = in_tok + out_tok
    cost     = (in_tok  / 1e6) * model["input_cost_per_1m"] + \
               (out_tok / 1e6) * model["output_cost_per_1m"]

    # Check if agent decided to wrap up early (graceful strategy)
    wrap_keywords = ["wrap up", "final answer", "in summary", "to conclude", "based on the above"]
    agent_wrapping = budget_tokens and any(k in output.lower() for k in wrap_keywords)

    new_used   = tokens_used_so_far + total
    remaining  = (budget_tokens - new_used) if budget_tokens else None

    return {
        "step_name":       step_name,
        "output":          output,
        "input_tokens":    in_tok,
        "output_tokens":   out_tok,
        "total_tokens":    total,
        "cost_usd":        round(cost, 6),
        "status":          "wrap_up" if agent_wrapping else "ok",
        "budget_remaining": remaining,
    }


# ── Agent pipeline definition ─────────────────────────────────
def build_pipeline(task: str, budget_tokens: Optional[int], strategy: str) -> list:
    """
    Returns a list of agent steps for the given task.
    Unconstrained agent plans more steps; budget-aware agent plans fewer.
    """
    if budget_tokens and strategy == "graceful":
        # Budget-aware: told upfront, plans efficiently
        return [
            {
                "name":   "Plan",
                "prompt": f"You are an AI agent. Your task: {task}\nYou have a token budget. Create a brief 3-step plan to complete this task efficiently. Be concise.",
            },
            {
                "name":   "Research",
                "prompt": f"Task: {task}\nResearch and gather the key facts needed. Focus on the most important points only. Be concise.",
            },
            {
                "name":   "Analyse",
                "prompt": f"Task: {task}\nAnalyse the key findings. What are the 3 most important insights? Be direct.",
            },
            {
                "name":   "Draft output",
                "prompt": f"Task: {task}\nWrite the final output based on your research and analysis. Be thorough but efficient.",
            },
        ]
    elif budget_tokens and strategy == "warn":
        # Warn strategy: same steps but agent gets warned at 80%
        return [
            {"name": "Plan",       "prompt": f"You are an AI agent. Task: {task}\nCreate a concise plan."},
            {"name": "Research",   "prompt": f"Task: {task}\nResearch key facts. Be concise."},
            {"name": "Analyse",    "prompt": f"Task: {task}\nAnalyse findings. Key insights only."},
            {"name": "Synthesise", "prompt": f"Task: {task}\nSynthesise research into key points."},
            {"name": "Draft",      "prompt": f"Task: {task}\nWrite the final output."},
            {"name": "Refine",     "prompt": f"Task: {task}\nReview and refine the output. Keep improvements minimal."},
        ]
    elif budget_tokens and strategy == "strict":
        # Strict: hard stop when exhausted
        return [
            {"name": "Plan",         "prompt": f"You are an AI agent. Task: {task}\nPlan your approach."},
            {"name": "Research A",   "prompt": f"Task: {task}\nResearch first aspect thoroughly."},
            {"name": "Research B",   "prompt": f"Task: {task}\nResearch second aspect thoroughly."},
            {"name": "Research C",   "prompt": f"Task: {task}\nResearch third aspect."},
            {"name": "Analyse",      "prompt": f"Task: {task}\nDeep analysis of all findings."},
            {"name": "Draft",        "prompt": f"Task: {task}\nWrite comprehensive draft output."},
            {"name": "Critique",     "prompt": f"Task: {task}\nCritique the draft. What is missing?"},
            {"name": "Final output", "prompt": f"Task: {task}\nWrite the final polished output."},
        ]
    else:
        # Unconstrained: agent over-plans and over-researches
        return [
            {"name": "Plan",           "prompt": f"You are an AI agent. Task: {task}\nCreate a detailed step-by-step plan."},
            {"name": "Research A",     "prompt": f"Task: {task}\nResearch the first major aspect in detail."},
            {"name": "Research B",     "prompt": f"Task: {task}\nResearch the second major aspect in detail."},
            {"name": "Research C",     "prompt": f"Task: {task}\nResearch the third major aspect in detail."},
            {"name": "Research D",     "prompt": f"Task: {task}\nResearch additional context and background."},
            {"name": "Analyse",        "prompt": f"Task: {task}\nPerform a thorough analysis of all research findings."},
            {"name": "Synthesise",     "prompt": f"Task: {task}\nSynthesise findings into a coherent narrative."},
            {"name": "Draft output",   "prompt": f"Task: {task}\nWrite a comprehensive draft output."},
            {"name": "Self-critique",  "prompt": f"Task: {task}\nCritique your draft. What is missing or could be improved?"},
            {"name": "Refine",         "prompt": f"Task: {task}\nRefine the output based on your critique."},
            {"name": "Final polish",   "prompt": f"Task: {task}\nDo a final review and polish the output."},
        ]


# ── Main endpoint ─────────────────────────────────────────────
@router.post("/run")
def run_agent(req: AgentRequest):
    task = req.task.strip()
    if not task:
        return {"error": "Empty task"}

    # Enforce minimum budget so demo makes sense
    if req.budget_tokens and req.budget_tokens < 500:
        return {"error": "Minimum budget is 500 tokens. Try 2000–4000 for a meaningful demo."}

    model             = MODELS[req.model_tier]
    pipeline          = build_pipeline(task, req.budget_tokens, req.budget_strategy)
    steps_done        = []
    total_tokens_used = 0
    total_cost        = 0.0

    for step in pipeline:
        remaining = (req.budget_tokens - total_tokens_used) if req.budget_tokens else None

        # ── Python-enforced budget checks (not prompt-based) ──────────
        if req.budget_tokens:

            # STRICT: hard stop if no tokens left
            if req.budget_strategy == "strict" and remaining <= 100:
                steps_done.append({
                    "step_name":        step["name"],
                    "output":           f"[⛔ HARD STOP — budget of {req.budget_tokens} tokens exhausted. {total_tokens_used} tokens used across {len(steps_done)} steps.]",
                    "input_tokens":     0, "output_tokens": 0, "total_tokens": 0,
                    "cost_usd":         0.0, "status": "stopped",
                    "budget_remaining": remaining,
                })
                # Mark all remaining steps as stopped
                for rs in pipeline[len(steps_done):]:
                    steps_done.append({
                        "step_name": rs["name"], "output": "[Not reached — budget exhausted]",
                        "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                        "cost_usd": 0.0, "status": "stopped", "budget_remaining": 0,
                    })
                break

            # GRACEFUL: skip non-critical steps if < 20% budget left
            if req.budget_strategy == "graceful" and remaining < req.budget_tokens * 0.20:
                if step["name"] not in ["Draft output", "Final output", "Draft", "Final polish"]:
                    steps_done.append({
                        "step_name":        step["name"],
                        "output":           f"[⚡ Skipped — only {remaining} tokens remaining ({round(remaining/req.budget_tokens*100,1)}% of budget). Agent conserving tokens for final output.]",
                        "input_tokens":     0, "output_tokens": 0, "total_tokens": 0,
                        "cost_usd":         0.0, "status": "skipped",
                        "budget_remaining": remaining,
                    })
                    continue

            # WARN: add warning context if > 80% used
            warn_context = ""
            if req.budget_strategy == "warn" and total_tokens_used > req.budget_tokens * 0.80:
                warn_context = f"\n\n[⚠️ BUDGET WARNING: {remaining} tokens remaining out of {req.budget_tokens}. This may be your last step — provide a complete answer now.]"
                # After warning, hard stop remaining non-final steps
                if step["name"] not in ["Draft", "Refine", "Final output", "Draft output"]:
                    steps_done.append({
                        "step_name":        step["name"],
                        "output":           f"[⚠️ Skipped after budget warning — {remaining} tokens remaining. Only final output step will run.]",
                        "input_tokens":     0, "output_tokens": 0, "total_tokens": 0,
                        "cost_usd":         0.0, "status": "skipped",
                        "budget_remaining": remaining,
                    })
                    continue

        # ── Execute the step ──────────────────────────────────────────
        result = run_agent_step(
            task                = task,
            step_name           = step["name"],
            step_prompt         = step["prompt"],
            model_tier          = req.model_tier,
            tokens_used_so_far  = total_tokens_used,
            budget_tokens       = req.budget_tokens,
            strategy            = req.budget_strategy,
        )

        total_tokens_used += result["total_tokens"]
        total_cost        += result["cost_usd"]
        steps_done.append(result)

        # Wrap up triggered by agent itself
        if result["status"] == "wrap_up":
            for rs in pipeline[len(steps_done):]:
                steps_done.append({
                    "step_name": rs["name"], "output": "[Skipped — agent wrapped up early within budget]",
                    "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                    "cost_usd": 0.0, "status": "skipped",
                    "budget_remaining": (req.budget_tokens - total_tokens_used) if req.budget_tokens else None,
                })
            break

    # ── Cost summary ──────────────────────────────────────────────
    steps_executed    = sum(1 for s in steps_done if s["status"] == "ok" or s["status"] == "wrap_up")
    unconstrained_est = None

    if req.budget_tokens:
        # Honest estimate: unconstrained pipeline has 11 steps
        # Use actual avg tokens per step to estimate
        avg_tok = total_tokens_used / max(steps_executed, 1)
        unconstrained_est = round(
            avg_tok * 11 * model["input_cost_per_1m"]  / 1e6 +
            avg_tok * 0.4 * 11 * model["output_cost_per_1m"] / 1e6, 6
        )

    budget_used_pct = round(total_tokens_used / req.budget_tokens * 100, 1) if req.budget_tokens else None
    saving_usd = round(unconstrained_est - total_cost, 6) if unconstrained_est else None
    saving_pct = round((unconstrained_est - total_cost) / unconstrained_est * 100, 1) if unconstrained_est and unconstrained_est > 0 else None

    return {
        "task":            task,
        "model":           model["name"],
        "budget_tokens":   req.budget_tokens,
        "budget_strategy": req.budget_strategy,
        "steps":           steps_done,
        "summary": {
            "total_steps":           len(pipeline),
            "steps_executed":        steps_executed,
            "steps_skipped":         sum(1 for s in steps_done if s["status"] in ["skipped", "stopped"]),
            "total_tokens_used":     total_tokens_used,
            "budget_used_pct":       budget_used_pct,
            "total_cost_usd":        round(total_cost, 6),
            "unconstrained_est_usd": unconstrained_est,
            "saving_usd":            saving_usd,
            "saving_pct":            saving_pct,
        },
    }