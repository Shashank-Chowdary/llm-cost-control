# Model Routing Demo

Two-model flow: **Haiku** decides the tier → chosen model answers.

```
Your query → Haiku (router) → Haiku / Sonnet / Opus → Answer
```

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your API key
# Edit .env and replace: your_api_key_here

# 3. Run the server
uvicorn server:app --reload

# 4. Open browser
# http://localhost:8000
```

## How routing works

Haiku receives a system prompt that instructs it to return JSON:
```json
{
  "tier": "small | medium | large",
  "reason": "one sentence explanation",
  "signals": { "query_length": 0-100, "complexity": 0-100, ... },
  "confidence": 0-100
}
```

The chosen tier then answers with a role-appropriate system prompt:
- **small**  (Haiku)  — concise 2-3 sentence answers
- **medium** (Sonnet) — clear, structured answers  
- **large**  (Opus)   — thorough expert-level analysis

## Files
```
model-routing-demo/
  server.py          ← FastAPI backend (routing + API calls)
  static/index.html  ← Frontend UI
  requirements.txt
  .env               ← Put your API key here
```
