"""Compare cited sentence probability receipts; no implicit classifier or model download."""

from decimal import Decimal
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .boundary import Day, Hash, Identifier, Model, Positive, Probability, Timestamp

PROJECT_ID = "MDP-05"


class Sentence(Model):
    text: Annotated[str, Field(min_length=1, max_length=4000)]
    positive: Probability
    neutral: Probability
    negative: Probability

    @model_validator(mode="after")
    def probability_mass(self):
        if abs(self.positive + self.neutral + self.negative - 1) > Decimal("0.000001"):
            raise ValueError("Probability mass must sum to one within 1e-6")
        return self


class Close(Model):
    at: Timestamp
    price: Positive


class Call(Model):
    issuer: Identifier
    executive: Identifier
    period_end: Day
    call_at: Timestamp
    section: Literal["prepared", "qa"]
    language: Literal["en"]
    model_sha256: Hash
    tokenizer_sha256: Hash
    sentences: Annotated[list[Sentence], Field(min_length=1, max_length=500)]
    trailing_closes: Annotated[list[Close], Field(min_length=21, max_length=21)]


class Options(Model):
    model_sha256: Hash
    tokenizer_sha256: Hash
    section: Literal["prepared", "qa"] = "prepared"


def payload_schema():
    return Call.model_json_schema()


def analyze(records, raw_options, as_of):
    options = Options.model_validate(raw_options)
    groups = {}
    seen = set()
    for record in records:
        call = Call.model_validate(record.payload)
        if (
            call.model_sha256 != options.model_sha256
            or call.tokenizer_sha256 != options.tokenizer_sha256
        ):
            raise ValueError("Model/tokenizer receipt mismatch")
        if call.call_at > min(as_of, record.published_at) or call.period_end > call.call_at.date():
            raise ValueError("Call after evidence availability")
        closes = call.trailing_closes
        times = [c.at for c in closes]
        if (
            times != sorted(set(times))
            or len({t.date() for t in times}) != 21
            or times[-1] >= call.call_at
        ):
            raise ValueError(
                "Exactly 21 unique increasing daily closes strictly before call required"
            )
        key = (call.issuer, call.executive, call.period_end, call.section)
        if key in seen:
            raise ValueError("Duplicate executive-period-section")
        seen.add(key)
        if call.section != options.section:
            continue
        score = sum((s.positive - s.negative for s in call.sentences), Decimal(0)) / len(
            call.sentences
        )
        groups.setdefault((call.issuer, call.executive), []).append(
            {
                "period_end": call.period_end,
                "call_at": call.call_at,
                "score": score,
                "trailing_20_session_return": closes[-1].price / closes[0].price - 1,
                "source_id": record.source_id,
                "sentence_evidence": [
                    {"index": i, "text": s.text, "score": s.positive - s.negative}
                    for i, s in enumerate(call.sentences)
                ],
            }
        )
    comparisons = []
    for (issuer, executive), periods in sorted(groups.items()):
        periods.sort(key=lambda p: (p["period_end"], p["call_at"]))
        previous = None
        for period in periods:
            change = None if previous is None else period["score"] - previous["score"]
            comparisons.append(
                {
                    "issuer": issuer,
                    "executive": executive,
                    "section": options.section,
                    **period,
                    "tone_change": change,
                    "opposite_signs": change is not None
                    and change * period["trailing_20_session_return"] < 0,
                }
            )
            previous = period
    if not comparisons:
        raise ValueError("No comparable management section")
    return {
        "inference_mode": "supplied_probability_receipts",
        "model_sha256": options.model_sha256,
        "tokenizer_sha256": options.tokenizer_sha256,
        "comparisons": comparisons,
    }, [
        "Supplied probabilities are not independently verified inference or evidence of sentiment/deception/return accuracy.",
        "Same-executive and same-section comparisons; quarter continuity and real exchange calendars require source qualification.",
    ]
