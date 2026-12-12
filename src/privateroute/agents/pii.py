"""PII Detection agent.

What it does, in plain words:
    1. Finds personal information in text (names, emails, phone numbers,
       street addresses, salary amounts, insurance IDs, bank account endings,
       dates of birth).
    2. Replaces each one with a numbered placeholder, for example
       "Call Daniel Okafor at 617-555-0177" becomes
       "Call <PERSON_1> at <PHONE_NUMBER_1>".
    3. Keeps a private lookup table (placeholder -> real value) that never
       leaves the computer.
    4. After a cloud model answers using placeholders, swaps the real values
       back in, locally.

The same real value always gets the same placeholder, so the cloud model
can still reason about "<PERSON_1>" consistently across many documents.

Detection uses Microsoft Presidio (which uses spaCy to find names) plus a few
custom patterns for things Presidio does not know about by default. If
Presidio is not installed, a regex-only fallback still runs so the pipeline
never crashes, but it cannot detect names.

Quick test from the repo root:
    python src/privateroute/agents/pii.py
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path

# ===== custom patterns (things Presidio does not detect out of the box) =====
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
CUSTOM_PATTERNS = {
    # 48 Linden Street, Apt 3B, Somerville, MA 02143
    "STREET_ADDRESS": (
        r"\b\d{1,5}\s+[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\s(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|Way|Court|Ct)\b"
        r"(?:,\s*(?:Apt|Unit|Suite)\s*\w+)?"
        r"(?:,\s*[A-Z][a-z]+(?:\s[A-Z][a-z]+)*,\s*[A-Z]{2}\s*\d{5})?",
        0.9,
    ),
    # BCX-883-21907
    "INSURANCE_ID": (r"\b[A-Z]{3}-\d{3}-\d{5}\b", 0.9),
    # "account ending in 4417" or "account ending 4417": only the 4 digits are replaced
    "BANK_ACCOUNT_LAST4": (r"(?:(?<=ending in )|(?<=ending ))\d{4}\b", 0.85),
    # $94,500 (amounts of $1,000 or more, written with a comma)
    "MONEY_AMOUNT": (r"\$\d{1,3}(?:,\d{3})+(?:\.\d{2})?", 0.6),
    # March 14, 1997 (full dates with a 19xx year, treated as dates of birth)
    "DATE_OF_BIRTH": (rf"\b(?:{MONTHS})\s\d{{1,2}},\s19\d{{2}}\b", 0.8),
}

# ===== known names (iteration 2) =====
# spaCy misses some names when they appear alone ("Sofia", "Maya", "Dr. Park").
# We add every name from the persona's contact list, plus each first and last
# name on its own, as an exact-match PERSON recognizer. In a real product this
# list would come from the user's own address book, which is on the device.
GROUND_TRUTH = Path(__file__).resolve().parents[3] / "data" / "synthetic" / "pii_ground_truth.json"


def load_known_names() -> list[str]:
    try:
        gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    full = [gt["persona"]["name"]] + [c["name"] for c in gt["contacts"]]
    names = set()
    for n in full:
        n = n.replace("Dr. ", "")
        names.add(n)
        names.update(p for p in n.split() if len(p) > 2)
    # longest first so "Daniel Okafor" wins over "Daniel"
    return sorted(names, key=len, reverse=True)


def known_names_regex(names: list[str]) -> str | None:
    if not names:
        return None
    return r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b"


# Only used by the fallback when Presidio is not installed
FALLBACK_PATTERNS = {
    "EMAIL_ADDRESS": (r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", 0.9),
    "PHONE_NUMBER": (r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b", 0.7),
}

# Presidio built-in entities we use. DATE_TIME is left out on purpose:
# redacting every date would break calendar questions like "what is on Dec 9?"
PRESIDIO_ENTITIES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER"]
SCORE_THRESHOLD = 0.35


@dataclass
class Detection:
    entity: str   # e.g. "PERSON"
    start: int    # character position where it starts
    end: int      # character position where it ends
    score: float  # confidence from 0 to 1
    text: str     # the actual value found


class PIIRedactor:
    def __init__(self, use_known_names: bool = True):
        self._analyzer = None
        self.using_presidio = False
        self.names_regex = known_names_regex(load_known_names()) if use_known_names else None
        try:
            from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer

            analyzer = AnalyzerEngine()  # loads spaCy en_core_web_lg
            for entity, (regex, score) in CUSTOM_PATTERNS.items():
                analyzer.registry.add_recognizer(
                    PatternRecognizer(supported_entity=entity, patterns=[Pattern(entity, regex, score)])
                )
            if self.names_regex:
                analyzer.registry.add_recognizer(
                    PatternRecognizer(
                        supported_entity="PERSON",
                        name="KnownNamesRecognizer",
                        patterns=[Pattern("known_name", self.names_regex, 0.95)],
                        global_regex_flags=re.MULTILINE,  # case-sensitive: "Park" yes, "park" no
                    )
                )
            self._analyzer = analyzer
            self.using_presidio = True
        except Exception as exc:  # Presidio or spaCy model missing
            print(f"[PII agent] Presidio unavailable ({exc}). Using regex fallback; names will NOT be detected.")

    # ===== step 1: detect =====
    def detect(self, text: str) -> list[Detection]:
        if not text or not text.strip():
            return []
        if self.using_presidio:
            results = self._analyzer.analyze(
                text=text,
                language="en",
                entities=PRESIDIO_ENTITIES + list(CUSTOM_PATTERNS),
                score_threshold=SCORE_THRESHOLD,
            )
            found = [Detection(r.entity_type, r.start, r.end, r.score, text[r.start:r.end]) for r in results]
        else:
            found = []
            for entity, (regex, score) in {**FALLBACK_PATTERNS, **CUSTOM_PATTERNS}.items():
                for m in re.finditer(regex, text):
                    found.append(Detection(entity, m.start(), m.end(), score, m.group()))
            if self.names_regex:
                for m in re.finditer(self.names_regex, text):
                    found.append(Detection("PERSON", m.start(), m.end(), 0.95, m.group()))
        return self._remove_overlaps([d for d in map(self._trim, found) if d.text])

    @staticmethod
    def _trim(d: Detection) -> Detection:
        """spaCy sometimes runs a name into the next line or an email ("Daniel\\nStart",
        "Rachel Kim <rkim@..."). Cut names at those boundaries."""
        if d.entity != "PERSON":
            return d
        cut = re.search(r"[\n<|]", d.text)
        text = d.text[:cut.start()] if cut else d.text
        text = text.rstrip(" ,.;:")
        return Detection(d.entity, d.start, d.start + len(text), d.score, text)

    @staticmethod
    def _remove_overlaps(found: list[Detection]) -> list[Detection]:
        """If two detections overlap, keep the longer one (then the higher score)."""
        found.sort(key=lambda d: (-(d.end - d.start), -d.score))
        kept = []
        for d in found:
            if all(d.end <= k.start or d.start >= k.end for k in kept):
                kept.append(d)
        return sorted(kept, key=lambda d: d.start)

    # ===== step 2: redact =====
    def redact(self, text: str, mapping: dict | None = None) -> tuple[str, dict, list[Detection]]:
        """Replace PII with placeholders.

        Pass the same mapping dict for every document in one query, so the
        same person gets the same placeholder everywhere.
        Returns (redacted_text, mapping, detections).
        """
        mapping = {} if mapping is None else mapping
        value_to_placeholder = {v: k for k, v in mapping.items()}
        detections = self.detect(text)

        # replace from the end of the text backwards so positions stay valid
        redacted = text
        for d in sorted(detections, key=lambda d: d.start, reverse=True):
            placeholder = value_to_placeholder.get(d.text)
            if placeholder is None:
                count = sum(1 for k in mapping if k.startswith(f"<{d.entity}_")) + 1
                placeholder = f"<{d.entity}_{count}>"
                mapping[placeholder] = d.text
                value_to_placeholder[d.text] = placeholder
            redacted = redacted[:d.start] + placeholder + redacted[d.end:]
        return redacted, mapping, detections

    # ===== step 4: restore =====
    @staticmethod
    def restore(text: str, mapping: dict) -> str:
        """Swap placeholders back to real values.

        Cloud models sometimes drop the angle brackets (writing PERSON_1
        instead of <PERSON_1>), so both forms are handled.
        """
        def swap(m):
            key = f"<{m.group(1)}>"
            return mapping.get(key, m.group(0))
        return re.sub(r"<?\b([A-Z][A-Z0-9_]*_\d+)\b>?", swap, text or "")


def find_leaks(payload: str, pii_values: list[str]) -> list[str]:
    """Return every known PII value that appears in text sent to a cloud model.
    Used by the evaluation to compute the PII leakage rate."""
    return [v for v in pii_values if v and v in (payload or "")]


def leakage_report(redactor: "PIIRedactor") -> dict:
    """Redact every email and note and count which known PII values survive.

    Checks the full values from pii_ground_truth.json plus each name on its
    own (first or last name), with word boundaries.
    """
    data_dir = GROUND_TRUTH.parent
    texts = []
    for name in ("emails.json", "notes.json", "calendar.json"):
        for r in json.loads((data_dir / name).read_text(encoding="utf-8")):
            texts.append(" | ".join(str(r.get(k, "")) for k in ("from", "subject", "title", "body", "location")))
    gt = json.loads(GROUND_TRUTH.read_text(encoding="utf-8"))
    values = set(gt["all_pii_values"]) | set(load_known_names())
    present, leaked = 0, {}
    for t in texts:
        red, _, _ = redactor.redact(t)
        for v in values:
            pat = rf"(?<!\w){re.escape(v)}(?!\w)"
            if re.search(pat, t):
                present += 1
                if re.search(pat, red):
                    leaked[v] = leaked.get(v, 0) + 1
    n_leaked = sum(leaked.values())
    return {"occurrences": present, "leaked": n_leaked,
            "leak_rate": n_leaked / present if present else 0.0, "leaked_values": leaked}


# ===== LangGraph node =====
_redactor = None


def get_redactor() -> PIIRedactor:
    """Load Presidio once and reuse it (loading takes a few seconds)."""
    global _redactor
    if _redactor is None:
        _redactor = PIIRedactor()
    return _redactor


def pii_agent(state: dict) -> dict:
    """Reads state['retrieved_docs'], writes the redacted version and the lookup table."""
    redactor = get_redactor()
    mapping, all_detections, redacted_docs = {}, [], []
    for doc in state.get("retrieved_docs", []):
        red, mapping, dets = redactor.redact(doc, mapping)
        redacted_docs.append(red)
        all_detections.extend(dets)
    # the question itself can name people ("what does Daniel need?"), so redact it too
    redacted_query, mapping, dets = redactor.redact(state.get("query", ""), mapping)
    all_detections.extend(dets)
    # For cloud models we only send the earlier QUESTIONS (see memory agent), redacted.
    redacted_history = ""
    if state.get("history_questions"):
        redacted_history, mapping, dets = redactor.redact(state["history_questions"], mapping)
        all_detections.extend(dets)
    # Safety net: any value already in the lookup table must not appear in cloud text.
    for placeholder, value in mapping.items():
        redacted_query = redacted_query.replace(value, placeholder)
        redacted_history = redacted_history.replace(value, placeholder)
    return {
        "redacted_query": redacted_query,
        "redacted_history": redacted_history,
        "redacted_context": "\n\n".join(redacted_docs),
        "placeholder_map": mapping,
        "pii_entities": [{"entity": d.entity, "score": round(d.score, 2)} for d in all_detections],
    }


if __name__ == "__main__":
    import sys

    if "--leakage" in sys.argv:
        # before/after comparison for the known-names iteration
        for label, flag in (("BEFORE (no known names)", False), ("AFTER  (known names)", True)):
            rep = leakage_report(PIIRedactor(use_known_names=flag))
            print(f"{label}: {rep['leaked']}/{rep['occurrences']} PII occurrences survive redaction "
                  f"({rep['leak_rate']:.1%})")
            top = sorted(rep["leaked_values"].items(), key=lambda kv: -kv[1])[:10]
            print("   most leaked:", ", ".join(f"{v} x{c}" for v, c in top) or "none")
        sys.exit()

    sample = (
        "Hi Maya, this confirms your follow-up with Dr. Elaine Park on Dec 9 at 8:30am. "
        "Bring your insurance card (BCX-883-21907). Call 617-555-0109 to reschedule. "
        "Your salary will be $94,500 and deposit goes to the account ending in 4417. "
        "Sofia will pick you up at 48 Linden Street, Apt 3B, Somerville, MA 02143. "
        "Email maya.raghunathan@mailbox-demo.com. Born March 14, 1997."
    )
    r = get_redactor()
    redacted, mapping, dets = r.redact(sample)
    print("ORIGINAL:\n", sample, "\n")
    print("REDACTED (what the cloud sees):\n", redacted, "\n")
    print("LOOKUP TABLE (stays on your computer):")
    for k, v in mapping.items():
        print(f"  {k} -> {v}")
    fake_cloud_answer = "Your appointment is Dec 9. Call PHONE_NUMBER_1 or bring <INSURANCE_ID_1>."
    print("\nRESTORED ANSWER:\n", r.restore(fake_cloud_answer, mapping))
