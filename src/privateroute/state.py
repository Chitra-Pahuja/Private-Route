"""Shared state passed between all agents. Agree on this before coding agents."""
from typing import TypedDict


class AgentState(TypedDict, total=False):
    query: str
    history: list[dict]           # earlier chat turns [{'role', 'content'}], stays on device
    history_text: str             # last turns as text (raw, local model only)
    history_questions: str        # earlier questions only (what cloud models may see, after redaction)
    redacted_history: str         # history_questions with PII replaced, for cloud models
    redacted_query: str           # the question with PII replaced, for cloud models
    search_query: str             # query used for retrieval (adds context for follow-ups)
    mode: str                     # "privateroute" | "always_cloud" | "always_local"
    task_type: str                # "lookup" | "reasoning" | "summarization"
    needs_raw_pii: bool           # question asks for a raw personal value (salary, ID...)
    retrieved_docs: list[str]
    retrieved_ids: list[str]
    pii_entities: list[dict]      # output of Presidio
    redacted_context: str
    placeholder_map: dict         # "<PERSON_1>" -> real value, never leaves device
    route: str                    # "local" | "gpt4o" | "gemini" | "none"
    route_reason: str             # shown in UI, logged for eval
    model_used: str               # model that actually answered (differs after a fallback)
    raw_answer: str               # model output (may contain placeholders)
    final_answer: str             # placeholders swapped back to real values
    sources: list[dict]           # documents the answer cites [{'id', 'title'}]
    input_tokens: int
    output_tokens: int
    llm_latency_ms: float
    latency_ms: float             # whole pipeline
    cost_usd: float
    outbound_payload: str         # exactly what was sent to a cloud API, for leakage eval
    notice: str                   # friendly message shown in the UI (fallbacks etc.)
    error: str
