"""Shared state passed between all agents. Agree on this before coding agents."""
from typing import TypedDict


class AgentState(TypedDict, total=False):
    query: str
    retrieved_docs: list[str]
    pii_entities: list[dict]      # output of Presidio
    redacted_context: str
    placeholder_map: dict         # "<PERSON_1>" -> real value, never leaves device
    route: str                    # "local" | "gpt4o" | "claude"
    route_reason: str             # shown in UI, logged for eval
    raw_answer: str               # model output (may contain placeholders)
    final_answer: str             # placeholders swapped back to real values
    latency_ms: float
    cost_usd: float
    outbound_payload: str         # exactly what was sent to a cloud API, for leakage eval
    error: str
