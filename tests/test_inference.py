import json
import sys
from datetime import UTC, datetime

import pytest

from earnings_call_tone_tracker.boundary import digest
from earnings_call_tone_tracker.inference import classify, infer, main

NOW = datetime(2026, 12, 5, tzinfo=UTC)


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("Despite the outage, results outperformed and improved.", "positive"),
        ("The project has not improved.", "neutral"),
        ("We recorded a shortfall; however, the new line recovered.", "neutral"),
        ("The board lowered guidance after demand declined.", "negative"),
        ("We did not see impairment; the delayed launch missed estimates.", "negative"),
        ("Investment and revenue were disclosed in the quarterly table.", "neutral"),
    ],
)
def test_expert_readable_synthetic_scenarios(phrase, expected):
    assert classify(phrase)[0] == expected


def raw_text(sample):
    sample["options"] = {"section": "prepared"}
    for row, sentence in zip(
        sample["records"], ["Results improved.", "Revenue declined."], strict=True
    ):
        item = row["payload"]
        for name in ("sentences", "model_sha256", "tokenizer_sha256"):
            del item[name]
        item["sentence_texts"] = [sentence]
        row["payload_sha256"] = digest(item)
    return sample


def test_engine_cites_local_labels_and_admits_before_inference(sample, policy):
    raw = raw_text(sample)
    first = raw["records"][0]
    denied = {**first, "source_id": "denied", "payload": {"sentence_texts": [None]}}
    raw["records"].append(denied)
    result = infer(raw, policy, "researcher", now=NOW)
    assert result["data"]["inference_mode"] == "local_financial_phrase_baseline"
    assert [x["label"] for x in result["data"]["classification_evidence"]] == [
        "positive",
        "negative",
    ]
    assert result["data"]["classification_evidence"][0]["source_sha256"] == first["payload_sha256"]
    assert result["data"]["comparisons"][-1]["tone_change"] == "-2"


def test_cli_reads_files_and_rejects_precomputed_receipts(
    sample, policy, tmp_path, monkeypatch, capsys
):
    request = tmp_path / "request.json"
    permit = tmp_path / "policy.json"
    request.write_text(json.dumps(sample))
    permit.write_text(json.dumps(policy))
    monkeypatch.setattr(
        sys,
        "argv",
        ["infer", "--file", str(request), "--policy", str(permit), "--principal", "researcher"],
    )
    assert main() == 2
    assert "rejected" in capsys.readouterr().err
    request.write_text(json.dumps(raw_text(sample)))
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["schema_version"] == "earnings-tone-baseline-v1"
