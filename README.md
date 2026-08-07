# Creator Idea Validator

An AI agent for creators that evaluates a proposed content idea against current social and
web evidence, identifies weaknesses and opportunities, and recommends stronger variants.

It produces a **Trend Potential Score (0-100)** — an evidence-based heuristic, not a
prediction or probability of going viral.

## What it does

1. You describe a rough content idea.
2. Qwen breaks it down into researchable concepts and YouTube search queries.
3. The app searches real YouTube evidence (via the YouTube Data API v3) for comparable
   recent videos, and asks Qwen's built-in web search for current related discussion.
4. Python calculates transparent, data-driven metrics (views/day, engagement, momentum)
   and combines them into five weighted sub-scores → the Trend Potential Score.
5. Qwen critiques the idea (strengths, weaknesses, saturation risks, opportunities) using
   that evidence, and generates 3 improved variants that preserve the original intent.
6. You can re-run the whole pipeline on an improved variant and see the score change.

## Architecture

```
Creator Idea
     |
     v
Qwen concept extraction (search queries, topics, format)
     |
     v
YouTube search  +  Qwen web search
     |
     v
Python metrics/scoring (scoring.py)
     |
     v
Qwen critique (strengths/weaknesses/opportunities, novelty score)
     |
     v
Qwen improved concepts (3 variants + recommendation)
     |
     v
Optional: re-analysis of a chosen variant (idea -> evidence -> critique -> improvement -> re-evaluation)
```

The five Trend Potential sub-scores and their weights:

| Sub-score | Weight | Computed by |
|---|---|---|
| Popularity | 30% | Python, from median views/day of comparable videos |
| Momentum | 25% | Python, recent 30d vs prior 31-60d views/day |
| Engagement | 20% | Python, median (likes+comments)/views |
| Novelty | 15% | Qwen, comparing the idea's angle to comparable videos |
| Competition Opportunity | 10% | Python, from the number/saturation of comparable videos |

`Trend Potential = 0.30*popularity + 0.25*momentum + 0.20*engagement + 0.15*novelty + 0.10*competition_opportunity`

All formulas live in `scoring.py` so the logic is easy to inspect and test. When evidence for
a component is missing, that component falls back to a neutral score of 50 and is clearly
flagged in the UI rather than being invented.

## Files

```
creator-idea-validator/
├── app.py            Streamlit UI
├── qwen_client.py    Alibaba/Qwen OpenAI-compatible client (only LLM used at runtime)
├── youtube_client.py YouTube Data API v3 client
├── scoring.py         Transparent scoring logic
├── analyzer.py        Orchestrates the full workflow
├── models.py           Shared dataclasses
├── requirements.txt
├── .env.example
└── tests/test_scoring.py
```

## Alibaba Cloud Model Studio (Qwen) setup

This project uses **Alibaba Cloud Model Studio / Qwen** as the only runtime LLM, via the
OpenAI-compatible API. It is never swapped for another provider, even if credentials are
missing during development — the app will instead show a clear setup message.

1. Activate **Alibaba Cloud Model Studio** in the Singapore / international region.
2. Obtain a Model Studio / DashScope **API key**.
3. Obtain your Singapore **workspace ID**.
4. Add both to a `.env` file (copy `.env.example`):
   ```
   DASHSCOPE_API_KEY=your-api-key
   ALIBABA_WORKSPACE_ID=your-singapore-workspace-id
   QWEN_MODEL=qwen3.7-plus
   ```
   By default the app constructs the base URL as:
   `https://{ALIBABA_WORKSPACE_ID}.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1`

   If your Model Studio account instead exposes the standard DashScope international
   compatible-mode endpoint, set `ALIBABA_BASE_URL` directly (it overrides the constructed
   URL) — for example:
   ```
   ALIBABA_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1
   ```
5. **Billing/coupons note:** the promotional-credit page
   (`https://billing-cost.console.alibabacloud.com/coupons/coupon?...`) is only for managing
   billing credits. It is **not** an API endpoint and is never used as one in this code.

The Qwen client uses the Chat Completions endpoint with `enable_search` for built-in web
search, since that is what Alibaba's OpenAI-compatible mode currently documents. If Alibaba
exposes a Responses API on the compatible-mode endpoint for your account, `qwen_client.py`
is the only file that would need to change.

## YouTube Data API v3 setup

1. In Google Cloud Console, create/select a project and enable the **YouTube Data API v3**.
2. Create an **API key** (restrict it to the YouTube Data API v3 for safety).
3. Add it to `.env`:
   ```
   YOUTUBE_API_KEY=your-youtube-api-key
   ```

If `YOUTUBE_API_KEY` is left blank, the app still runs — it uses Qwen's web search for
context and clearly marks quantitative YouTube metrics as unavailable.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tests

```bash
python3 -m pytest tests/ -v
```

## Product language

The app never claims to predict virality. It only ever shows:

> Trend Potential: 82/100
> This score reflects current evidence and is not a probability of going viral.
