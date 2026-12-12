"""LangGraph supervisor wiring.

    check_input -> memory -> planner -> retrieval -> pii -> router -> llm -> response

The planner runs before retrieval because it only needs the question, and
knowing the task type lets retrieval fetch more documents for summaries.

Any step can finish the run early by setting final_answer (empty question,
nothing relevant found, or an error). Every step is wrapped so an exception
becomes a friendly message instead of a crash.

Use it from anywhere:
    from privateroute.graph import run_query
    result = run_query("When is my doctor's appointment?")
"""
import re
import time

from langgraph.graph import END, START, StateGraph

from privateroute.agents.memory import memory_agent
from privateroute.agents.pii import pii_agent
from privateroute.agents.planner import planner_agent
from privateroute.agents.response import response_agent
from privateroute.agents.retrieval import retrieval_agent
from privateroute.config import DEMO_TODAY
from privateroute.llms import SYSTEM_PROMPT, call_with_fallback
from privateroute.router import router_node
from privateroute.state import AgentState

SCOPE_MESSAGE = (
    "I couldn't find anything about that in Maya's emails, notes or calendar. "
    "I can answer questions about her appointments, deadlines, work projects, "
    "messages from friends and family, and personal notes."
)


# ===== nodes that live here =====
GREETING = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|ok|okay|good (morning|afternoon|evening))[\s!.?]*$",
                      re.IGNORECASE)


def check_input(state: dict) -> dict:
    query = (state.get("query") or "").strip()
    if not query:
        return {"final_answer": "Please type a question about Maya's emails, notes or calendar.", "route": "none",
                "route_reason": "Empty input: no model was called"}
    if GREETING.match(query):
        return {"final_answer": "Hi! " + SCOPE_MESSAGE.split(". ", 1)[1], "route": "none",
                "route_reason": "Greeting: no model was called"}
    return {}


def stop_if_nothing_found(state: dict) -> dict:
    if not state.get("retrieved_docs"):
        return {"final_answer": SCOPE_MESSAGE, "route": "none",
                "route_reason": "Nothing relevant retrieved: no model was called"}
    return {}


def _build_prompt(question: str, context: str, history: str = "") -> str:
    convo = f"<conversation_so_far>\n{history}\n</conversation_so_far>\n\n" if history else ""
    return (
        f"Today is {DEMO_TODAY}.\n\n"
        f"<documents>\n{context}\n</documents>\n\n"
        f"{convo}"
        f"Question: {question}"
    )


def llm_node(state: dict) -> dict:
    route, mode = state["route"], state.get("mode", "privateroute")
    raw_context = "\n\n".join(state["retrieved_docs"])
    # Cloud models get redacted text, except the always-cloud baseline (that is the point of the baseline).
    redact = route != "local" and mode != "always_cloud"
    context = state["redacted_context"] if redact else raw_context
    history = state.get("redacted_history", "") if redact else state.get("history_text", "")
    question = state.get("redacted_query") or state["query"] if redact else state["query"]
    prompt = _build_prompt(question, context, history)
    local_prompt = _build_prompt(state["query"], raw_context, state.get("history_text", ""))

    out = call_with_fallback(route, SYSTEM_PROMPT, prompt, local_user=local_prompt)
    return {
        "raw_answer": out["text"],
        "model_used": out["model_used"],
        "input_tokens": out["input_tokens"],
        "output_tokens": out["output_tokens"],
        "cost_usd": out["cost_usd"],
        "llm_latency_ms": out["llm_latency_ms"],
        "notice": out["notice"],
        # exactly what was sent to the cloud (a failed attempt counts too, for the leakage eval;
        # nothing is recorded when the cloud model was never called, e.g. a missing API key)
        "outbound_payload": f"SYSTEM:\n{SYSTEM_PROMPT}\nUSER:\n{prompt}" if out.get("sent_to_cloud") else "",
        # a local fallback answered from raw text, so nothing needs restoring
        "placeholder_map": {} if out.get("fell_back") else state.get("placeholder_map", {}),
    }


def retrieval_step(state: dict) -> dict:
    out = retrieval_agent(state)
    return {**out, **stop_if_nothing_found(out)}


STEPS = [
    ("check_input", check_input),
    ("memory", memory_agent),
    ("planner", planner_agent),
    ("retrieval", retrieval_step),
    ("pii", pii_agent),
    ("router", router_node),
    ("llm", llm_node),
    ("response", response_agent),
]


def _safe(name, fn):
    def wrapped(state):
        try:
            return fn(state)
        except Exception as exc:
            return {
                "error": f"{name}: {type(exc).__name__}: {exc}",
                "final_answer": f"Sorry, something went wrong in the {name} step: {exc}",
            }
    return wrapped


def build_graph():
    g = StateGraph(AgentState)
    for name, fn in STEPS:
        g.add_node(name, _safe(name, fn))
    g.add_edge(START, STEPS[0][0])
    for (a, _), (b, _) in zip(STEPS, STEPS[1:]):
        g.add_conditional_edges(a, lambda s, b=b: END if s.get("final_answer") else b, {END: END, b: b})
    g.add_edge(STEPS[-1][0], END)
    return g.compile()


_graph = None


def run_query(question: str, mode: str = "privateroute", history: list | None = None) -> dict:
    """Run one question end to end.

    mode: privateroute | always_cloud | always_local
    history: earlier chat turns as [{'role': 'user'|'assistant', 'content': str}], optional
    """
    global _graph
    if _graph is None:
        _graph = build_graph()
    start = time.perf_counter()
    result = _graph.invoke({"query": question or "", "mode": mode, "history": history or []})
    result["latency_ms"] = (time.perf_counter() - start) * 1000
    result.setdefault("cost_usd", 0.0)
    result.setdefault("outbound_payload", "")
    result.setdefault("route", "none")
    return result


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "When is my next doctor's appointment?"
    r = run_query(q)
    print(f"Q: {q}\nRoute: {r.get('route')} ({r.get('route_reason')})\nModel: {r.get('model_used')}")
    print(f"Latency: {r['latency_ms']:.0f} ms  Cost: ${r['cost_usd']:.5f}  PII redacted: {len(r.get('pii_entities', []))}")
    if r.get("notice"):
        print("Notice:", r["notice"])
    if r.get("error"):
        print("Error:", r["error"])
    print("\nAnswer:\n", r.get("final_answer"))
