"""Rule-based router: sets state['route'] and state['route_reason'].

Rules, checked in order (plan Section 5):
  1. Needs a raw personal value     -> local   (privacy: the value never leaves the device)
  2. Long context or a summary       -> gemini  (long-context summarization, redacted text)
  3. Multi-step reasoning            -> gpt4o   (complex reasoning, redacted text)
  4. Simple lookup                   -> local   (free, fast enough, private)

Two baseline modes exist for the evaluation:
  always_cloud -> everything to GPT-4o with NO redaction
  always_local -> everything to the local model
"""
from privateroute.config import LONG_CONTEXT_TOKENS


def estimate_tokens(text: str) -> int:
    return len(text or "") // 4  # rough rule of thumb: ~4 characters per token


def choose_route(task_type: str, needs_raw_pii: bool, context_tokens: int, mode: str = "privateroute") -> tuple[str, str]:
    if mode == "always_cloud":
        return "gpt4o", "Baseline: always-cloud (GPT-4o, no redaction)"
    if mode == "always_local":
        return "local", "Baseline: always-local (Llama 3.2 3B)"

    if needs_raw_pii:
        return "local", "Rule 1: the question asks for a raw personal value, so it stays on the device"
    if context_tokens > LONG_CONTEXT_TOKENS or task_type == "summarization":
        why = f"long context (~{context_tokens} tokens)" if context_tokens > LONG_CONTEXT_TOKENS else "a summary was requested"
        return "gemini", f"Rule 2: {why}; Gemini handles long-context summaries well and only sees redacted text"
    if task_type == "reasoning":
        return "gpt4o", "Rule 3: multi-step reasoning; GPT-4o is strongest here and only sees redacted text"
    return "local", "Rule 4: simple lookup; the local model is free, fast enough and private"


def router_node(state: dict) -> dict:
    context = "\n\n".join(state.get("retrieved_docs", []))
    route, reason = choose_route(
        state.get("task_type", "lookup"),
        state.get("needs_raw_pii", False),
        estimate_tokens(context),
        state.get("mode", "privateroute"),
    )
    return {"route": route, "route_reason": reason}
