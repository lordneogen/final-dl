# Regression tests for schemas, parsing, metrics, language rules and data splitting.
from __future__ import annotations

import copy

import pytest

from src.config import taxonomy
from src.data.dedupe import drop_exact_duplicates, find_near_duplicates
from src.data.language import guess_language
from src.data.schema import ValidationError, assert_dataset, validate_complaint
from src.data.split import split_by_group
from src.evaluation.bootstrap import paired_bootstrap
from src.evaluation.metrics import aggregate, score_items
from src.inference.json_parser import parse_model_output

TRAIN_RECORD = {
    "id": "train_001",
    "text": "Телефон пришёл с трещиной, прошу заменить",
    "product": "electronics",
    "problem_type": "damaged",
    "customer_request": "replacement",
    "language": "ru",
    "reply": "Приносим извинения, заменим товар.",
    "is_synthetic": False,
    "source": {"kind": "appstore_review", "group": "appstore:1", "reference": "https://example.test"},
}


def record(**overrides):
    merged = copy.deepcopy(TRAIN_RECORD)
    merged.update(overrides)
    return merged


def test_valid_record_passes_and_bad_taxonomy_fails():
    assert validate_complaint(TRAIN_RECORD, split="train") == []
    assert_dataset([TRAIN_RECORD], split="train")

    broken = record(problem_type="Broken")
    problems = validate_complaint(broken, split="train")
    assert any("problem_type" in problem for problem in problems)
    with pytest.raises(ValidationError):
        assert_dataset([broken], split="train")


def test_test_split_rejects_synthetic_and_missing_provenance():
    synthetic = record(is_synthetic=True)
    problems = validate_complaint(synthetic, split="test")
    assert any("synthetic" in problem for problem in problems)

    no_reference = record(source={"kind": "manual", "group": "g1"})
    problems = validate_complaint(no_reference, split="test")
    assert any("source.reference" in problem for problem in problems)


def test_json_parser_handles_fences_and_out_of_taxonomy():
    good = '{"product":"electronics","problem_type":"damaged","customer_request":"refund","language":"ru","reply":"Ок"}'
    parsed = parse_model_output("```json\n" + good + "\n```")
    assert parsed.parsed and parsed.schema_valid

    chatty = "Вот ответ: " + good + " Итог."
    assert parse_model_output(chatty).schema_valid

    off_taxonomy = good.replace('"damaged"', '"broken"')
    parsed = parse_model_output(off_taxonomy)
    assert parsed.parsed and not parsed.schema_valid
    assert "taxonomy" in (parsed.error or "")

    assert not parse_model_output("я не знаю").parsed


def test_exact_match_zeroes_all_fields_for_invalid_json():
    labels = [record(id="t1")]
    invalid = [{"id": "t1", "parsed": None, "schema_valid": False, "valid_json": False}]
    items = score_items(invalid, labels)
    metrics = aggregate(items)
    assert metrics["exact_match_accuracy"] == 0.0
    assert metrics["valid_json_rate"] == 0.0
    assert all(value == 0.0 for value in metrics["field_accuracy"].values())


def test_field_accuracy_and_language_breakdown():
    labels = [record(id="t1", language="kk"), record(id="t2", language="ru")]
    predictions = [
        {
            "id": "t1",
            "schema_valid": True,
            "valid_json": True,
            "parsed": {
                "product": "electronics",
                "problem_type": "damaged",
                "customer_request": "wrong",
                "language": "kk",
                "reply": "Иә",
            },
        },
        {
            "id": "t2",
            "schema_valid": True,
            "valid_json": True,
            "parsed": {
                "product": "electronics",
                "problem_type": "damaged",
                "customer_request": "replacement",
                "language": "ru",
                "reply": "Да",
            },
        },
    ]
    metrics = aggregate(score_items(predictions, labels))
    assert metrics["exact_match_accuracy"] == pytest.approx((0.75 + 1.0) / 2)
    assert metrics["field_accuracy"]["customer_request"] == pytest.approx(0.5)
    assert metrics["by_language"]["kk"]["exact_match_accuracy"] == pytest.approx(0.75)
    assert metrics["by_language"]["ru"]["exact_match_accuracy"] == pytest.approx(1.0)


def test_paired_bootstrap_is_deterministic_and_detects_zero():
    scores = {"a": 1.0, "b": 0.5, "c": 0.0}
    first = paired_bootstrap(scores, scores, resamples=300, seed=7)
    second = paired_bootstrap(scores, scores, resamples=300, seed=7)
    assert first == second
    assert first.includes_zero
    assert first.mean_difference == 0.0

    better = {"a": 1.0, "b": 1.0, "c": 1.0}
    worse = {"a": 0.0, "b": 0.0, "c": 0.0}
    result = paired_bootstrap(worse, better, resamples=300, seed=7)
    assert not result.includes_zero
    assert result.mean_difference == 1.0


def test_language_rule_separates_kk_ru_and_mixed():
    tax = taxonomy()
    assert guess_language("Тауарым сынған болып келді", tax).language == "kk"
    assert guess_language("Мне прислали сломанный товар, верните деньги", tax).language == "ru"
    assert guess_language("Тауарым сынған болып келді, верните деньги за заказ", tax).language == "mixed"
    assert guess_language("Мне не привезли тапсырыс", tax).language == "mixed"
    assert guess_language("Бұл тапсырыс қате келді", tax).language == "kk"
    ambiguous = guess_language("ok", tax)
    assert ambiguous.needs_review


def test_worksheet_build_and_apply_corrections():
    from src.data.worksheet import apply_corrections, build_worksheet

    raw = [
        {
            "text": "Товар пришёл повреждённым, верните деньги пожалуйста",
            "source_kind": "appstore_review",
            "group": "appstore:1",
            "reference": "https://example.test",
            "rating": 1,
            "external_id": "e1",
            "published": "2026-01-01 10:00:00",
        }
    ]
    rows = build_worksheet(raw, min_tokens=3, ratings=(1,))
    assert len(rows) == 1
    assert rows[0]["worksheet_id"] == "ws_0001"
    assert "damaged" in rows[0]["hint_problem_type"]
    assert "refund" in rows[0]["hint_customer_request"]

    corrections = [
        {
            "worksheet_id": "ws_0001",
            "product": "other",
            "problem_type": "damaged",
            "customer_request": "refund",
            "language": "ru",
            "reply": "Приносим извинения, оформим возврат.",
        }
    ]
    labeled = apply_corrections(rows, corrections)
    assert labeled[0]["id"] == "test_001"
    assert labeled[0]["is_synthetic"] is False
    assert labeled[0]["source"]["group"] == "appstore:1"

    with pytest.raises(ValueError):
        apply_corrections(rows, [{"worksheet_id": "ws_9999"}])

    with pytest.raises(ValueError):
        apply_corrections(rows, [{**corrections[0], "problem_type": "broken"}])


def test_duplicates_and_group_split():
    texts = [
        record(id="a1", text="Товар пришёл повреждённым, хочу вернуть деньги сегодня"),
        record(id="a2", text="Товар пришёл повреждённым, я хочу вернуть деньги сегодня"),
        record(id="b1", text="Курьер очень долго вёз посылку и задержал доставку"),
    ]
    kept, removed = drop_exact_duplicates(texts)
    assert removed == 0
    pairs = find_near_duplicates(kept)
    assert pairs and pairs[0].left_id == "a1" and pairs[0].right_id == "a2"

    exact = record(id="a3", text=" Товар   пришёл повреждённым, хочу вернуть деньги сегодня. ")
    kept, removed = drop_exact_duplicates([texts[0], exact])
    assert removed == 1
    assert [item["id"] for item in kept] == ["a1"]

    grouped = [
        record(id="a1", source={"kind": "k", "group": "g1"}),
        record(id="a2", source={"kind": "k", "group": "g1"}),
        record(id="b1", source={"kind": "k", "group": "g2"}),
        record(id="b2", source={"kind": "k", "group": "g3"}),
        record(id="b3", source={"kind": "k", "group": "g4"}),
    ]
    split = split_by_group(grouped, seed=42)
    ids_by_group: dict[str, set[str]] = {}
    for name, items in split.items():
        for item in items:
            ids_by_group.setdefault(item["source"]["group"], set()).add(name)
    assert all(len(names) == 1 for names in ids_by_group.values())
