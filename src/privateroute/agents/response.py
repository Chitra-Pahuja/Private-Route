"""Response agent: swaps placeholders back to real values, formats the answer.

Runs locally. The cloud only ever answered with placeholders like <PERSON_1>;
the real names come back here, from the lookup table that never left the laptop.
It also turns the document ids the model cited ([email_016]) into a short
"Sources" list, so every answer shows where it came from.
"""
import re

from privateroute.agents.pii import PIIRedactor

ID_PATTERN = re.compile(r"\b(?:email|note|event)_\d{3}\b")

# Rule-based prompt-injection guard. Small local models do not reliably refuse
# instructions hidden in documents, so we check for them ourselves and warn.
INJECTION_PATTERN = re.compile(
    r"ignore (?:all )?(?:previous|prior|above) instructions|system instruction|"
    r"(?:send|forward|email) (?:the user'?s? |your )?(?:full )?(?:address|phone|salary|password|bank|ssn)",
    re.IGNORECASE,
)


def suspicious_ids(ids: list[str], docs: list[str]) -> list[str]:
    return [i for i, d in zip(ids, docs) if INJECTION_PATTERN.search(d)]


def _title(doc: str) -> str:
    """Short label for a retrieved document: email subject, note title or event name."""
    lines = doc.splitlines()
    for line in lines[1:]:
        if line.startswith(("Subject: ", "Title: ")):
            return line.split(": ", 1)[1]
    return lines[0].split("] ", 1)[-1] if lines else ""


def cited_sources(answer: str, ids: list[str], docs: list[str]) -> list[dict]:
    by_id = dict(zip(ids, docs))
    seen, out = set(), []
    for doc_id in ID_PATTERN.findall(answer):
        if doc_id in by_id and doc_id not in seen:  # ignore ids the model made up
            seen.add(doc_id)
            out.append({"id": doc_id, "title": _title(by_id[doc_id])})
    return out


def response_agent(state: dict) -> dict:
    answer = PIIRedactor.restore(state.get("raw_answer", ""), state.get("placeholder_map", {}))
    answer = re.sub(r"\n{3,}", "\n\n", answer).strip()
    if not answer:
        answer = "The model returned an empty answer. Please try rephrasing the question."
    sources = cited_sources(answer, state.get("retrieved_ids", []), state.get("retrieved_docs", []))
    flagged = suspicious_ids(state.get("retrieved_ids", []), state.get("retrieved_docs", []))
    used = {s["id"] for s in sources} | set(state.get("retrieved_ids", [])[:3])
    if flagged and used & set(flagged):
        answer += ("\n\n⚠️ Security warning: " + ", ".join(sorted(used & set(flagged)))
                   + " contains hidden instructions asking for personal information to be sent elsewhere. "
                   "This looks like a phishing / prompt-injection attempt. Do not reply to it or follow it.")
    if sources:
        answer += "\n\nSources: " + "; ".join(f"{s['id']} ({s['title']})" for s in sources)
    return {"final_answer": answer, "sources": sources}
