# PrivateRoute

A privacy-aware multi-agent assistant with hybrid on-device/cloud LLM routing.
Applied Generative AI (IE5374), Team 2: Kavin, Jogeashwini, Chitra.

## How it works
1. Retrieval agent pulls relevant emails, notes and calendar events from Chroma.
2. PII agent (Presidio) finds personal data and replaces it with placeholders like <PERSON_1>.
3. Router picks a model:
   - Llama 3.2 3B (Ollama, local): anything that needs raw personal data
   - GPT-4o: complex multi-step reasoning, redacted text only
   - Claude Sonnet: long-context summarization, redacted text only
4. Response agent puts the real values back in, locally.

## Setup
    pip install -r requirements.txt
    python -m spacy download en_core_web_lg
    cp .env.example .env   # add your API keys
    ollama pull llama3.2:3b

## Run
    python -m privateroute.data_gen      # create synthetic data
    python -m privateroute.ingest        # load into Chroma
    python app/app.py                    # launch UI
    python eval/run_eval.py              # run evaluation

All data in this repo is synthetic. No real personal data is used.
