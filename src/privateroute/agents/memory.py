"""Memory agent: lets follow-up questions use the conversation so far.

"Who sent it?" means nothing on its own. This agent:
  1. keeps the last few question/answer turns (they stay on the device),
  2. for a follow-up, searches with the previous question + the new one, so
     retrieval finds the documents the conversation is about,
  3. hands the recent turns to the PII agent, which redacts them before any
     of it goes to a cloud model.
"""
import re

MAX_TURNS = 2          # question/answer pairs kept
MAX_CHARS = 600        # per answer, so history never crowds out the documents

# Words that only make sense with an earlier turn. Generic words like "and" or "more"
# are left out, so standalone questions are not mixed with the previous topic.
FOLLOW_UP = re.compile(
    r"\b(it|its|that one|this one|those|these|they|them|their|he|him|his|she|her|there|"
    r"the one|same|what about|how about)\b",
    re.IGNORECASE,
)
SHORT_REF = re.compile(r"\b(that|this)\b", re.IGNORECASE)


def _text(content) -> str:
    """Gradio may store a message as a string or as a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    if isinstance(content, dict):
        return content.get("text", "")
    return str(content or "")


def recent_turns(history: list | None) -> list[tuple[str, str]]:
    """Turn a chat history (list of {'role', 'content'} dicts) into the last (question, answer) pairs."""
    turns, question = [], None
    for msg in history or []:
        role, text = msg.get("role"), _text(msg.get("content")).strip()
        if role == "user":
            question = text
        elif role == "assistant" and question:
            text = text.split("\n\nSources:")[0]  # drop the sources footer
            turns.append((question, text[:MAX_CHARS]))
            question = None
    return turns[-MAX_TURNS:]


def is_follow_up(question: str) -> bool:
    # No word-count rule: "hi" or "tell a joke" must not borrow the previous question's
    # documents, or the off-topic guard in retrieval is bypassed.
    if FOLLOW_UP.search(question):
        return True
    # "that"/"this" also appear in standalone questions, so only count them in short ones
    return len(question.split()) <= 6 and bool(SHORT_REF.search(question))


def memory_agent(state: dict) -> dict:
    turns = recent_turns(state.get("history"))
    if not turns:
        return {"search_query": state["query"], "history_text": "", "history_questions": ""}
    # Full turns (questions + answers) are only ever shown to the LOCAL model.
    history_text = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in turns)
    # Cloud models only get the earlier questions. Earlier answers can contain real
    # values that were restored locally (e.g. a salary), so they never leave the device.
    history_questions = "\n".join(f"User: {q}" for q, a in turns)
    search = state["query"]
    if is_follow_up(search):
        search = f"{turns[-1][0]} {search}"
    return {"search_query": search, "history_text": history_text, "history_questions": history_questions}
