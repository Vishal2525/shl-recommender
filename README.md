# SHL Assessment Recommender

A conversational agent that turns a vague hiring intent into a grounded shortlist of
SHL Individual Test Solutions, via clarify / recommend / refine / compare dialogue.

## Quickstart

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...     # paid, best quality -- OR use the free option below
uvicorn app.main:app --reload
```

**No budget for Anthropic?** Use Groq instead — free, no credit card, fast enough for
the 30s timeout. Sign up at [console.groq.com](https://console.groq.com), create a key, then:

```bash
export GROQ_API_KEY=gsk_...
uvicorn app.main:app --reload
```

`app/llm.py` checks for `ANTHROPIC_API_KEY` first, then `GROQ_API_KEY`, then falls back
to an offline stub. Only one is required.

- `GET /health` -> `{"status": "ok"}`
- `POST /chat` -> see `app/schemas.py` for the exact request/response contract
  (matches the assignment spec: stateless, full history each call).

Without `ANTHROPIC_API_KEY` set, the service still runs and both endpoints respond with
schema-valid JSON, but `/chat` returns a canned offline-stub message (see `app/llm.py`).
This is intentional: reviewers/CI can smoke-test the service without a key.

## Rebuilding the full catalog

`data/catalog.json` ships with ~38 real, hand-verified entries (enough to demo every
behavior) but the full "Individual Test Solutions" catalog has ~372 items across 32
paginated listing pages. To scrape the full catalog:

```bash
pip install requests beautifulsoup4 tenacity
python scraper/scrape_shl.py --with-descriptions --out data/catalog.json
```

`--with-descriptions` additionally visits each product's detail page to pull a
description paragraph, which meaningfully improves BM25 retrieval quality (roughly
doubles request count, so it's off by default). Without it you still get name +
test_type + URL for every item, which is enough for keyword-based retrieval, just
noisier on ambiguous single-word queries.

## Running tests

```bash
pip install pytest
pytest tests/test_api.py -v
```

These are deterministic (mocked LLM) and check the "hard eval" behaviors: schema
compliance, hallucination filtering, prompt-injection refusal, turn-cap enforcement.

To replay the assignment's public conversation traces against a live server:

```bash
uvicorn app.main:app &
python tests/eval_traces.py --traces-dir /path/to/downloaded/traces --base-url http://localhost:8000
```

(Adjust `load_trace`/`run_trace` in `tests/eval_traces.py` once you've inspected the
actual trace file schema after downloading -- the assignment doesn't specify it exactly
in the PDF I was given.)

## Deploying

```bash
docker build -t shl-recommender .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... shl-recommender
```

Works as-is on Render/Fly/Railway/Modal/HF Spaces (any Docker-based host); just set
`ANTHROPIC_API_KEY` as a secret/env var on the platform.

## Project layout

```
app/
  main.py         FastAPI app: /health, /chat
  schemas.py      Pydantic request/response models (the non-negotiable contract)
  catalog.py      Assessment dataclass + JSON loader
  retrieval.py    BM25 retrieval over the catalog, with test-type keyword boosting
  orchestrator.py Stateless turn handler: retrieval -> LLM -> validation -> response
  prompts.py      System prompt (behaviors, scope, output contract)
  llm.py          Anthropic client wrapper + offline stub fallback
scraper/
  scrape_shl.py   Full catalog scraper (Individual Test Solutions only, type=1)
data/
  catalog.json    Seed catalog (~38 real entries; run the scraper for all ~372)
tests/
  test_api.py     Deterministic hard-eval tests (no API key needed)
  eval_traces.py  Recall@10 harness against the public conversation traces
```

See `approach.md` for design rationale, trade-offs, and what didn't work.
