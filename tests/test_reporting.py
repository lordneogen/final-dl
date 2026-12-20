# Test evaluation-report aggregation and document rendering.
from pathlib import Path
from typing import Any

import pytest

from src.reporting.pdf import Meta, Section, render_report, render_slides
from src.reporting.table import (
    bootstrap_rows,
    build_comparison,
    comparison_rows,
    load_results,
    missing_runs,
    vertical_table,
    write_comparison,
)


def result(
    method: str,
    seed: int,
    exact: float,
    *,
    rank: int | None = None,
    split: str = "validation",
    bootstrap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "run_id": f"{method}-s{seed}",
        "method": method,
        "rank": rank,
        "seed": seed,
        "split": split,
        "count": 300,
        "exact_match_accuracy": exact,
        "valid_json_rate": 0.98,
        "schema_valid_rate": 0.95,
        "field_accuracy": {"product": 0.9, "problem_type": 0.8, "customer_request": 0.75, "language": 0.85},
        "by_language": {
            "kk": {"count": 100, "exact_match_accuracy": exact - 0.1, "valid_json_rate": 0.97},
            "ru": {"count": 100, "exact_match_accuracy": exact + 0.1, "valid_json_rate": 0.99},
            "mixed": {"count": 100, "exact_match_accuracy": exact - 0.2, "valid_json_rate": 0.94},
        },
        "latency": {"mean_ms": 240.0, "p95_ms": 410.0},
        "paired_bootstrap_vs_baseline": bootstrap,
    }


def test_comparison_averages_seeds_and_keeps_language_split() -> None:
    results = [
        result("prompting", 42, 0.20),
        result("prompting", 123, 0.22),
        result("lora", 42, 0.41, rank=8),
        result("lora", 123, 0.37, rank=8),
        result("lora", 42, 0.46, rank=32),
    ]
    comparison = build_comparison(results, split="validation", log_rows=[])

    arms = {arm["arm"]: arm for arm in comparison["arms"]}
    assert list(arms) == ["prompting", "lora-8", "lora-32"]
    assert arms["prompting"]["summary"]["exact_match"]["mean"] == pytest.approx(0.21)
    assert arms["prompting"]["summary"]["exact_match"]["min"] == pytest.approx(0.20)
    assert arms["lora-8"]["summary"]["exact_match"]["std"] > 0.0
    assert arms["lora-32"]["summary"]["exact_match"]["runs"] == 1
    assert arms["lora-32"]["by_language"]["kk"]["exact_match_mean"] == pytest.approx(0.36)


def test_missing_runs_are_listed_instead_of_estimated() -> None:
    results = [result("prompting", 42, 0.2, split="test"), result("qlora", 42, 0.44, rank=32, split="test")]
    missing = missing_runs(results, split="test", arms=["prompting", "lora-32", "qlora"], seeds=[42, 123])
    assert missing == ["prompting-s123", "lora-32-s42", "lora-32-s123", "qlora-s123"]


def test_bootstrap_interval_widens_over_seeds(tmp_path: Path) -> None:
    results = [
        result("lora", 42, 0.41, rank=8, bootstrap={"mean_difference": 0.2, "ci_low": 0.1, "ci_high": 0.3, "includes_zero": False}),
        result("lora", 123, 0.37, rank=8, bootstrap={"mean_difference": 0.16, "ci_low": -0.02, "ci_high": 0.29, "includes_zero": True}),
    ]
    comparison = build_comparison(results, split="validation", log_rows=[])
    rows = bootstrap_rows(comparison)

    assert rows[1][2] == "[-0.0200, +0.3000]"
    assert rows[1][3] == "yes"
    assert rows[1][1] == "+0.1800"


def test_table_marks_absent_metrics_as_not_run() -> None:
    comparison = build_comparison([result("prompting", 42, 0.2)], split="validation", log_rows=[])
    rows = comparison_rows(comparison)

    assert rows[0][0] == "Method"
    assert rows[1][2] == "0.200 [0.200-0.200]"
    assert rows[1][11] == "n/a"
    assert rows[1][8] == "not run"
    vertical = vertical_table(comparison)
    assert vertical[0] == ["Metric", "Few-shot prompting (5 examples)"]
    assert vertical[1][1] == "0.200 [0.200-0.200]"


def test_load_results_skips_files_without_run_metadata(tmp_path: Path) -> None:
    (tmp_path / "good.json").write_text(
        '{"run_id": "x", "method": "prompting", "seed": 42, "split": "validation", "exact_match_accuracy": 0.2}',
        encoding="utf-8",
    )
    (tmp_path / "legacy.json").write_text('{"exact_match_accuracy": 0.2}', encoding="utf-8")
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")

    assert [item["run_id"] for item in load_results(tmp_path)] == ["x"]


def test_report_and_slides_render_with_kazakh_glyphs(tmp_path: Path) -> None:
    comparison = build_comparison(
        [
            result("prompting", 42, 0.20),
            result("lora", 42, 0.44, rank=32, split="validation", bootstrap={"mean_difference": 0.24, "ci_low": 0.15, "ci_high": 0.33, "includes_zero": False}),
        ],
        split="validation",
        log_rows=[],
    )
    meta = Meta(title="Бәрі жақсы, тек жеткізу кешікті", subtitle="әөұүқғңһі", footer="test")
    sections = [
        Section(heading="Салыстыру", paragraphs=("Тест: 300 жаза.",), table=vertical_table(comparison), table_size=6.2),
        Section(heading="Bootstrap", table=bootstrap_rows(comparison)),
    ]

    report = render_report(sections, meta=meta, out_path=tmp_path / "report.pdf", max_pages=2)
    slides = render_slides(sections, meta=meta, out_path=tmp_path / "slides.pdf", max_slides=5)

    assert Path(report["path"]).stat().st_size > 1_000
    assert report["pages"] <= 2
    assert slides["pages"] == 2


def test_slide_budget_is_enforced(tmp_path: Path) -> None:
    slides = [Section(heading=f"Slide {index}") for index in range(6)]
    with pytest.raises(ValueError, match="exceed the budget"):
        render_slides(slides, meta=Meta(title="t"), out_path=tmp_path / "slides.pdf", max_slides=5)


def test_write_comparison_emits_json_and_markdown(tmp_path: Path) -> None:
    comparison = build_comparison([result("prompting", 42, 0.2)], split="validation", log_rows=[])
    paths = write_comparison(comparison, out_dir=tmp_path)

    assert paths["json"].exists() and paths["markdown"].exists()
    assert "Few-shot prompting" in paths["markdown"].read_text(encoding="utf-8")
