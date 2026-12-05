from datetime import UTC, datetime
from decimal import Decimal

import pytest

from av_earnings_call_tone_tracker.boundary import digest, execute


def calculate(sample, policy):
    for record in sample["records"]:
        record["payload_sha256"] = digest(record["payload"])
    return execute(sample, policy, "researcher", now=datetime(2026, 12, 5, 12, tzinfo=UTC))["data"]


def test_comparable_tone_change_and_pre_call_return(sample, policy):
    d = calculate(sample, policy)
    c = d["comparisons"][-1]
    assert Decimal(c["tone_change"]) == Decimal("-0.24")
    assert Decimal(c["trailing_20_session_return"]) == Decimal("0.06")
    assert c["opposite_signs"]
    assert d["inference_mode"] == "supplied_probability_receipts"


@pytest.mark.parametrize(
    "change", ["model", "tokenizer", "probability", "future_price", "language", "repeated_session"]
)
def test_invalid_model_receipt_and_temporal_inputs_rejected(sample, policy, change):
    payload = sample["records"][0]["payload"]
    if change == "model":
        payload["model_sha256"] = "c" * 64
    elif change == "tokenizer":
        payload["tokenizer_sha256"] = "c" * 64
    elif change == "probability":
        payload["sentences"][0]["positive"] = "0.99"
    elif change == "future_price":
        payload["trailing_closes"][-1]["at"] = payload["call_at"]
    elif change == "language":
        payload["language"] = "xx"
    elif change == "repeated_session":
        payload["trailing_closes"][-1]["at"] = payload["trailing_closes"][-2]["at"]
    with pytest.raises(ValueError):
        calculate(sample, policy)


def test_changed_speaker_never_silently_compared(sample, policy):
    sample["records"][-1]["payload"]["executive"] = "NEW-CEO"
    assert all(c["tone_change"] is None for c in calculate(sample, policy)["comparisons"])
