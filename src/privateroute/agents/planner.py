"""Planner agent: classifies the task (lookup / reasoning / summarization).

Uses simple keyword rules, not an LLM, so every decision is explainable and
instant. It also flags questions that ask for a raw personal value (salary,
insurance ID, phone number...). Those must be answered locally, because the
cloud would only ever see a placeholder for that value.
"""
import re

SUMMARY_WORDS = [
    "summarize", "summarise", "summary", "overview", "recap", "digest",
    "all my", "all of my", "all work", "all personal", "everything",
]
REASONING_WORDS = [
    "compare", "conflict", "clash", "overlap", "prioritize", "prioritise", "priority",
    "plan my", "plan for", "should i", "what should", "recommend", "trade-off", "tradeoff",
    "pros and cons", "how many", "total", "free time", "am i free", "busy", "deadlines",
    "before i", "in what order", "rank", "why",
]
# Kept narrow on purpose: "Mom's birthday dinner" or "call the bank" are not requests for a raw value.
RAW_PII_WORDS = [
    "salary", "insurance id", "insurance number", "insurance card", "bank account", "account number",
    "account ending", "phone number", "phone", "number for", "my address", "address",
    "date of birth", "my birthday", "when was i born", "email address", "ssn",
]


def _has(text: str, words: list[str]) -> str | None:
    for w in words:
        if re.search(rf"\b{re.escape(w)}\b", text):
            return w
    return None


def classify(question: str) -> dict:
    q = (question or "").lower()
    pii_word = _has(q, RAW_PII_WORDS)
    if w := _has(q, SUMMARY_WORDS):
        task, why = "summarization", f"mentions '{w}'"
    elif w := _has(q, REASONING_WORDS):
        task, why = "reasoning", f"mentions '{w}'"
    else:
        task, why = "lookup", "simple question"
    return {"task_type": task, "needs_raw_pii": bool(pii_word), "planner_reason": why, "pii_word": pii_word}


def planner_agent(state: dict) -> dict:
    c = classify(state["query"])
    return {"task_type": c["task_type"], "needs_raw_pii": c["needs_raw_pii"]}


if __name__ == "__main__":
    for q in [
        "When is my next doctor's appointment?",
        "What is my new salary?",
        "Which deadlines conflict next week?",
        "Summarize all work emails from November",
        "What is Daniel's phone number?",
    ]:
        print(f"{q!r:45} -> {classify(q)}")
