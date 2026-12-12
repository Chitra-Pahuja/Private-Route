# PrivateRoute

A privacy-aware multi-agent assistant with hybrid on-device/cloud LLM routing.
Applied Generative AI (IE5374), Team 2: Kavin, Jogeashwini, Chitra.

## How it works
1. Memory agent keeps the last two turns so follow-ups ("what is her phone number?") work.
2. Planner agent classifies the question: lookup, reasoning or summary, and whether it asks for a raw personal value.
3. Retrieval agent pulls relevant emails, notes and calendar events from Chroma (local embeddings).
   Off-topic questions retrieve nothing and get a "not found" reply with no model call.
4. PII agent (Presidio + known names) replaces personal data in the documents, the question and the
   chat history with placeholders like <PERSON_1>. The lookup table never leaves the device.
5. Router picks a model:
   - Llama 3.2 3B (Ollama, local): questions needing raw personal values, and simple lookups
   - GPT-4o: multi-step reasoning, redacted text only
   - Gemini: long-context summarization, redacted text only
   If a cloud model fails, the question is answered locally and the UI shows a notice.
6. Response agent restores real values locally, lists cited sources, and warns about
   prompt-injection / phishing documents.

## Setup
    pip install -r requirements.txt
    pip install -e .                     # makes `privateroute` importable
    python -m spacy download en_core_web_lg
    cp .env.example .env   # add your API keys
    ollama pull llama3.2:3b

## Run
    python -m privateroute.data_gen      # create synthetic data
    python -m privateroute.ingest        # load into Chroma (90 records)
    python -m privateroute.llms          # check each model answers
    python -m privateroute.graph "When is my doctor's appointment?"
    python -m privateroute.agents.pii --leakage   # PII leakage before/after known names
    python app/app.py                    # launch UI
    python eval/run_eval.py              # run evaluation (needs API keys + Ollama)
    python eval/run_eval.py --fake-llm   # smoke test: no keys needed; routing + leakage still real
    python docs/make_architecture.py     # redraw docs/architecture.png

## Evaluation
Follows Section 10 of the project plan. `eval/queries.json` holds 17 questions in the plan's format
(`id`, `question`, `type`, `expected_route`, `reference_answer`, plus `expected_keywords` and
`relevant_ids`): easy lookups, sensitive raw-value questions, multi-step reasoning, long summaries,
a follow-up, and edge cases (empty question, off-topic question, prompt-injection email).

`eval/run_eval.py` runs them through PrivateRoute, always-cloud and always-local and reports
PII leakage rate, answer quality (LLM-as-judge, 1-5, against the reference answer), latency and cost
(overall and per route), routing accuracy, keyword accuracy and retrieval recall. Results go to
`eval/results/` (gitignored): `results.csv`, `summary.csv`, `by_route.csv`, `summary.md` and charts.

## Colab
`notebooks/PrivateRoute.ipynb` installs everything (including Ollama), walks through each agent,
runs the evaluation and launches the Gradio demo with a share link. Add `OPENAI_API_KEY` and
`GEMINI_API_KEY` as Colab secrets, or set `OFFLINE = True` to run without keys.

![Architecture](docs/architecture.png)

All data in this repo is synthetic. No real personal data is used.
