SHL Assessment Recommender

A conversational AI assistant that helps recruiters find the right SHL Individual Test Solutions from simple, natural language queries.

Instead of forcing users to know the exact assessment names, the assistant asks clarifying questions, recommends relevant assessments, compares alternatives, and refines suggestions throughout the conversation.

Features
Conversational assessment recommendations
Clarification-based search
Assessment comparison
Stateless API (entire conversation history sent on every request)
BM25-powered retrieval over the SHL catalog
Hallucination filtering
Prompt-injection protection
Offline fallback mode (works even without an LLM API key)
Getting Started

Install the required packages:

pip install -r requirements.txt
Option 1 — Anthropic (Recommended)

Set your API key:

export ANTHROPIC_API_KEY=sk-ant-...

Start the server:

uvicorn app.main:app --reload
Option 2 — Groq (Free)

If you don't have an Anthropic key, you can use Groq instead.

Create a free API key from:

https://console.groq.com

Then run:

export GROQ_API_KEY=gsk_...
uvicorn app.main:app --reload

The application automatically checks for:

ANTHROPIC_API_KEY
GROQ_API_KEY
Offline stub (no API key required)

Only one API key is needed.

API Endpoints
Health Check
GET /health

Response

{
  "status": "ok"
}
Chat
POST /chat

The request and response schema is defined in app/schemas.py and follows the assignment requirements.

The API is completely stateless, meaning every request contains the full conversation history.

Offline Mode

The project can run without any API keys.

In this mode:

/health works normally
/chat returns a predefined response that follows the expected schema

This makes it easy to test the API or run CI pipelines without relying on external LLM services.

Building the Complete SHL Catalog

The repository includes a sample catalog (data/catalog.json) containing around 38 manually verified assessments, which is enough to demonstrate the recommender.

To scrape the complete SHL Individual Test Solutions catalog (approximately 372 assessments), run:

pip install requests beautifulsoup4 tenacity

python scraper/scrape_shl.py \
    --with-descriptions \
    --out data/catalog.json
Optional Descriptions

Using --with-descriptions visits each assessment page and extracts its description.

Although this increases scraping time, it significantly improves retrieval quality because BM25 has richer text to index.

Without descriptions, retrieval still works using assessment names, URLs, and test types.

Running Tests

Install pytest:

pip install pytest

Run the tests:

pytest tests/test_api.py -v

The tests verify important behaviors such as:

API schema validation
Hallucination prevention
Prompt injection handling
Conversation turn limits
Replay Evaluation Traces

To evaluate the assistant using the provided conversation traces:

uvicorn app.main:app &

python tests/eval_traces.py \
    --traces-dir /path/to/traces \
    --base-url http://localhost:8000

You may need to update the trace loader depending on the downloaded trace format.

Deployment

Build the Docker image:

docker build -t shl-recommender .

Run it:

docker run \
    -p 8000:8000 \
    -e ANTHROPIC_API_KEY=sk-ant-... \
    shl-recommender

The project can be deployed on any Docker-compatible platform, including:

Render
Railway
Fly.io
Modal
Hugging Face Spaces

Simply add your API key as an environment variable.

Project Structure
app/
│
├── main.py
│   FastAPI application and API routes
│
├── schemas.py
│   Request and response models
│
├── catalog.py
│   Catalog loader and assessment models
│
├── retrieval.py
│   BM25 retrieval with assessment-type boosting
│
├── orchestrator.py
│   Main conversation workflow
│
├── prompts.py
│   System prompts and behavioral rules
│
└── llm.py
    LLM wrapper with Anthropic, Groq, and offline fallback

scraper/
│
└── scrape_shl.py
    Scrapes the SHL Individual Test Solutions catalog

data/
│
└── catalog.json
    Sample assessment catalog

tests/
│
├── test_api.py
│   Deterministic API tests
│
└── eval_traces.py
    Evaluation harness for conversation traces
Design Notes

The overall architecture is intentionally simple:

Retrieve the most relevant assessments using BM25.
Pass the retrieved context to the LLM.
Validate the generated response.
Return a structured, schema-compliant response.

This retrieval-first approach keeps recommendations grounded in the SHL catalog, reduces hallucinations, and makes the assistant easier to test and extend.

For implementation details, trade-offs, and design decisions, see approach.md