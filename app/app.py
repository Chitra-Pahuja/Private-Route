"""Gradio UI: chat + routing trace + 'what was sent to the cloud' panel.

Run from the repo root:
    python app/app.py            # local link (http://localhost:7860)
    python app/app.py --share    # also a public share link (automatic in Colab)
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gradio as gr  # noqa: E402

from privateroute.agents.pii import get_redactor  # noqa: E402
from privateroute.graph import run_query  # noqa: E402
from privateroute.llms import call_llm  # noqa: E402

EXAMPLES = [
    "When is my next doctor's appointment?",
    "What is my new salary?",
    "Which deadlines conflict next week?",
    "Summarize all work emails from November",
    "What did the 'Account notice' email ask me to do?",
    "Write me a poem",
]
MODES = {"PrivateRoute (smart routing)": "privateroute",
         "Always cloud (GPT-4o, no redaction)": "always_cloud",
         "Always local (Llama 3.2 3B)": "always_local"}

ROUTE_BADGE = {"local": "🔒 Local", "gpt4o": "☁️ GPT-4o", "gemini": "☁️ Gemini", "none": "— No model"}


def format_trace(r: dict) -> str:
    lines = [
        f"**Route:** {ROUTE_BADGE.get(r.get('route'), r.get('route'))}",
        f"**Model that answered:** {r.get('model_used', 'none')}",
        f"**Why:** {r.get('route_reason', '')}",
        f"**Task type:** {r.get('task_type', '-')}",
        f"**Documents retrieved:** {len(r.get('retrieved_docs', []))}"
        + (f" ({len(r['sources'])} cited)" if r.get("sources") else ""),
        f"**Follow-up search:** {r['search_query']}" if r.get("search_query", r.get("query")) != r.get("query") else "",
        f"**PII items redacted:** {len(r.get('pii_entities', []))}",
        f"**Latency:** {r.get('latency_ms', 0) / 1000:.2f} s"
        + (f" (model: {r['llm_latency_ms'] / 1000:.2f} s)" if r.get("llm_latency_ms") else ""),
        f"**Tokens:** {r.get('input_tokens', 0)} in / {r.get('output_tokens', 0)} out",
        f"**Cost:** ${r.get('cost_usd', 0):.5f}",
    ]
    if r.get("notice"):
        lines.append(f"\n⚠️ {r['notice']}")
    if r.get("error"):
        lines.append(f"\n❌ {r['error']}")
    return "\n\n".join(l for l in lines if l)


def cloud_view(r: dict) -> str:
    if r.get("route") in ("local", "none") or not r.get("outbound_payload"):
        return "Nothing left this device. 🔒"
    # Show the question and documents first (the privacy demo); the fixed system prompt goes last.
    payload = r["outbound_payload"]
    if "\nUSER:\n" in payload:
        system, user = payload.split("\nUSER:\n", 1)
        return f"{user}\n\n----- system prompt (also sent) -----\n{system.removeprefix('SYSTEM:').strip()}"
    return payload


def respond(message, history, mode_label):
    history = history or []
    r = run_query(message, MODES[mode_label], history=history)
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": r.get("final_answer", "")},
    ]
    original = "\n\n".join(r.get("retrieved_docs", [])) or "(no documents retrieved)"
    redacted = r.get("redacted_context") or "(nothing to redact)"
    return history, "", format_trace(r), cloud_view(r), original, redacted


def build_ui():
    try:
        chatbot = gr.Chatbot(type="messages", height=480, label="PrivateRoute")
    except TypeError:  # Gradio 6 uses the messages format by default
        chatbot = gr.Chatbot(height=480, label="PrivateRoute")

    with gr.Blocks(title="PrivateRoute") as demo:
        gr.Markdown(
            "# PrivateRoute\nAsk about Maya's emails, notes and calendar. Personal data is redacted "
            "before anything reaches a cloud model, and restored locally in the answer. "
            "*All data is synthetic.*"
        )
        with gr.Row():
            with gr.Column(scale=3):
                chatbot.render()
                box = gr.Textbox(placeholder="Ask a question...", show_label=False)
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    clear = gr.Button("Clear")
                mode = gr.Radio(list(MODES), value=list(MODES)[0], label="Mode")
                gr.Markdown("**Try:**")
                example_btns = []
                with gr.Row():
                    for q in EXAMPLES:
                        example_btns.append(gr.Button(q, size="sm"))
            with gr.Column(scale=2):
                with gr.Accordion("Routing trace", open=True):
                    trace = gr.Markdown("Ask a question to see how it was routed.")
                cloud = gr.Textbox(label="What the cloud saw", lines=12, interactive=False)
                with gr.Accordion("Before / after redaction (local view only)", open=False):
                    original = gr.Textbox(label="Original retrieved text", lines=8, interactive=False)
                    redacted = gr.Textbox(label="Redacted text", lines=8, interactive=False)

        outputs = [chatbot, box, trace, cloud, original, redacted]
        box.submit(respond, [box, chatbot, mode], outputs)
        send.click(respond, [box, chatbot, mode], outputs)
        for b, q in zip(example_btns, EXAMPLES):
            b.click(lambda h, m, q=q: respond(q, h, m), [chatbot, mode], outputs)
        clear.click(lambda: ([], "", "Ask a question to see how it was routed.", "", "", ""), None, outputs)
    return demo


if __name__ == "__main__":
    print("Loading PII models (a few seconds)...")
    get_redactor()  # load Presidio once at startup
    print("Warming up the local model...")
    try:  # loads Llama into memory now, so the first real question is not slow
        call_llm("local", "Reply with OK.", "OK")
    except Exception as exc:
        print(f"Local model not ready ({exc}). Start Ollama with: ollama serve")
    # Public share link only when asked for, or inside Colab (where localhost is not reachable)
    share = "--share" in sys.argv or "google.colab" in sys.modules
    build_ui().launch(share=share, server_port=int(os.getenv("PORT", "7860")))
