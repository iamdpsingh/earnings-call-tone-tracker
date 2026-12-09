"""Run a transparent English financial tone baseline on attributed local text."""

import argparse
import hashlib
import re
import sys
from datetime import UTC, datetime
from decimal import Context, localcontext
from pathlib import Path

from .boundary import Policy, Request, admitted, canonical, digest, read_json, serial
from .engine import analyze

RULES = {
    "positive": (
        "accelerated",
        "better than expected",
        "exceeded",
        "improved",
        "outperformed",
        "raised guidance",
        "record revenue",
        "recovered",
        "stronger",
        "upside",
    ),
    "negative": (
        "below expectations",
        "declined",
        "deteriorated",
        "impairment",
        "lowered guidance",
        "missed",
        "outage",
        "shortfall",
        "weaker",
        "write down",
    ),
    "negators": ("no", "not", "never", "without", "neither"),
    "contrast": ("however", "but", "although"),
    "version": "finance-tone-rules-v1",
}
TOKEN = re.compile(r"[a-z]+|[.!?;:]")
BREAKS = frozenset(".!?;:")


def classify(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 4000:
        raise ValueError("Bounded sentence text is required")
    tokens = TOKEN.findall(text.lower().replace("’", "'").replace("n't", " not"))
    positive = negative = 0
    cues = []
    recent = []
    i = 0
    # Prefer longer exact phrases to avoid double counting overlapping cues.
    vocabulary = sorted(
        (
            (tuple(term.split()), label)
            for label in ("positive", "negative")
            for term in RULES[label]
        ),
        key=lambda item: (-len(item[0]), item[0]),
    )
    while i < len(tokens):
        word = tokens[i]
        if word in BREAKS or word in RULES["contrast"]:
            recent.clear()
            i += 1
            continue
        matched = next(
            (
                (phrase, label)
                for phrase, label in vocabulary
                if tokens[i : i + len(phrase)] == list(phrase)
            ),
            None,
        )
        if matched is None:
            recent = (recent + [word])[-3:]
            i += 1
            continue
        phrase, label = matched
        negated = any(word in RULES["negators"] for word in recent)
        # Negated positives or negatives are ambiguous rather than reliable opposite sentiment.
        if not negated:
            positive += label == "positive"
            negative += label == "negative"
        cues.append({"phrase": " ".join(phrase), "label": label, "negated": negated})
        recent = (recent + list(phrase))[-3:]
        i += len(phrase)
    label = "positive" if positive > negative else "negative" if negative > positive else "neutral"
    return label, cues


def infer(raw, policy_raw, principal, *, now=None):
    request = Request.model_validate(raw)
    policy = Policy.model_validate(policy_raw)
    clock = now or datetime.now(UTC)
    if clock.tzinfo is None or clock.utcoffset().total_seconds() or request.as_of > clock:
        raise ValueError("UTC evaluation cutoff required")
    records = admitted(request, policy, principal, clock)
    if set(request.options) - {"section"} or len(records) > 200:
        raise ValueError("Unsupported inference options or workload")
    implementation = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    model_hash = digest([RULES, implementation])
    tokenizer_hash = digest([TOKEN.pattern, implementation])
    transformed = []
    evidence = []
    total = 0
    for record in records:
        payload = dict(record.payload)
        texts = payload.pop("sentence_texts", None)
        if {"sentences", "model_sha256", "tokenizer_sha256"} & payload.keys():
            raise ValueError("Raw-text mode cannot accept classifier receipts")
        if not isinstance(texts, list) or not 1 <= len(texts) <= 500:
            raise ValueError("Expected 1 to 500 attributed sentences per call")
        total += len(texts)
        if total > 5000:
            raise ValueError("Inference workload exceeded")
        payload.update(model_sha256=model_hash, tokenizer_sha256=tokenizer_hash, sentences=[])
        for i, text in enumerate(texts):
            label, cues = classify(text)
            payload["sentences"].append(
                {
                    "text": text,
                    **{
                        value: str(int(value == label))
                        for value in ("positive", "neutral", "negative")
                    },
                }
            )
            evidence.append(
                {
                    "source_id": record.source_id,
                    "source_sha256": record.payload_sha256,
                    "index": i,
                    "label": label,
                    "cues": cues,
                }
            )
        transformed.append(
            record.model_copy(update={"payload": payload, "payload_sha256": digest(payload)})
        )
    with localcontext(Context(prec=60)):
        data, warnings = analyze(
            transformed,
            {**request.options, "model_sha256": model_hash, "tokenizer_sha256": tokenizer_hash},
            request.as_of,
        )
    data["inference_mode"] = "local_financial_phrase_baseline"
    data["classification_evidence"] = evidence
    result = serial(
        {
            "schema_version": "earnings-tone-baseline-v1",
            "as_of": request.as_of,
            "model_version": RULES["version"],
            "data": data,
            "warnings": [
                warnings[1],
                "One-hot labels are deterministic lexical votes, not calibrated probabilities or independent signals of returns.",
            ],
        }
    )
    if len(canonical(result).encode()) > 8_000_000:
        raise ValueError("Inference output budget exceeded")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--principal", required=True)
    args = parser.parse_args()
    try:
        print(canonical(infer(read_json(args.file), read_json(args.policy), args.principal)))
        return 0
    except (ValueError, OSError, ArithmeticError, RecursionError):
        print(
            "Tone inference rejected. Check source access, dates, text and input shape.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
