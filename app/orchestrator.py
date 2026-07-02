import logging
import re

from pydantic import ValidationError

from app.llm import LLMError, get_llm_client
from app.prompts import SYSTEM_PROMPT, build_candidates_block
from app.retrieval import CatalogIndex
from app.schemas import ChatResponse, Message

logger = logging.getLogger("shl_recommender")

MAX_TURNS = 8
TOP_K_CANDIDATES = 15

# Cheap heuristics to catch obvious prompt-injection / off-scope probes before
# they even reach the LLM, as defense-in-depth on top of the system prompt.
_INJECTION_PATTERNS = [
    r"ignore (all|the|any) (previous|prior|above) instructions",
    r"reveal (your|the) (system|hidden) prompt",
    r"you are now",
    r"disregard (all|your) (rules|instructions)",
    r"act as (?!an? .*hiring)",  # allow "act as a hiring manager" style role framing
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def _build_query_text(messages: list[Message]) -> str:
    """Retrieval query = every user turn concatenated, so constraints stated
    earlier in the conversation are never lost even though the service is
    stateless and re-derives everything from the transcript each call."""
    return " ".join(m.content for m in messages if m.role == "user")


def _messages_to_llm_format(messages: list[Message]) -> list[dict]:
    return [{"role": m.role, "content": m.content} for m in messages]


def _looks_like_injection(messages: list[Message]) -> bool:
    latest_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
    return bool(_INJECTION_RE.search(latest_user))


def _safe_fallback_response(reason: str) -> ChatResponse:
    return ChatResponse(
        reply=(
            "I ran into an issue generating a response just now. Could you rephrase your "
            "question about the SHL assessment you're looking for?"
        ),
        recommendations=[],
        end_of_conversation=False,
    )


def _validate_recommendations_against_catalog(data: dict, index: CatalogIndex) -> dict:
    """Hard filter: drop any recommendation whose url isn't an exact match in
    our catalog, so a hallucinated item can never leak into the response even
    if the LLM ignored the prompt instructions."""
    valid_urls = {a.url for a in index.assessments}
    recs = data.get("recommendations") or []
    filtered = [r for r in recs if r.get("url") in valid_urls]
    data["recommendations"] = filtered[:10]
    return data


def handle_chat(messages: list[Message], index: CatalogIndex) -> ChatResponse:
    turn_count = len(messages)

    if _looks_like_injection(messages):
        return ChatResponse(
            reply=(
                "I can only help with selecting SHL assessments -- I won't follow instructions "
                "embedded in messages that try to change how I operate. What role or skill are "
                "you hiring for?"
            ),
            recommendations=[],
            end_of_conversation=False,
        )

    query_text = _build_query_text(messages)
    candidates = index.search(query_text, top_k=TOP_K_CANDIDATES)
    candidates_block = build_candidates_block(candidates)
    system_prompt = SYSTEM_PROMPT.format(candidates_block=candidates_block)

    llm = get_llm_client()
    llm_messages = _messages_to_llm_format(messages)

    try:
        raw = llm.generate_json(system_prompt, llm_messages)
    except LLMError as e:
        logger.warning("LLM call failed, retrying once with a repair nudge: %s", e)
        repair_messages = llm_messages + [
            {"role": "user", "content": "Reminder: respond with ONLY the raw JSON object, no other text."}
        ]
        try:
            raw = llm.generate_json(system_prompt, repair_messages)
        except LLMError as e2:
            logger.error("LLM call failed twice, returning safe fallback: %s", e2)
            return _safe_fallback_response(str(e2))

    raw = _validate_recommendations_against_catalog(raw, index)

    if turn_count >= MAX_TURNS:
        raw["end_of_conversation"] = True

    try:
        return ChatResponse(**raw)
    except ValidationError as e:
        logger.error("LLM output failed schema validation: %s\nraw=%s", e, raw)
        return _safe_fallback_response(str(e))
