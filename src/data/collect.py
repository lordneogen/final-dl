# Collect customer-review candidates with source metadata from configured providers.
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.config import REPO_ROOT, load
from src.data.normalize import normalize_text
from src.log import get_logger

log = get_logger("collect")

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) small-llm-adaptation data collection"
APPSTORE_REVIEW_URL = (
    "https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/json"
)
APPSTORE_REVIEW_URL_NO_PAGE = (
    "https://itunes.apple.com/{country}/rss/customerreviews/id={app_id}/sortby=mostrecent/json"
)


APPSTORE_SEARCH_URL = "https://itunes.apple.com/search"
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"


def _review_urls(page: int, app_id: int, country: str) -> list[str]:
    urls = [APPSTORE_REVIEW_URL.format(country=country, page=page, app_id=app_id)]
    if page == 1:
        urls.append(APPSTORE_REVIEW_URL_NO_PAGE.format(country=country, app_id=app_id))
    return urls


@dataclass
class RawComplaint:
    text: str
    source_kind: str
    group: str
    reference: str
    language_hint: str | None = None
    rating: int | None = None
    published: str | None = None
    external_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


_HOST_LAST: dict[str, float] = {}
MIN_INTERVAL_SECONDS = 1.0


def _throttle(url: str) -> None:
    host = urllib.parse.urlsplit(url).netloc
    now = time.monotonic()
    wait = MIN_INTERVAL_SECONDS - (now - _HOST_LAST.get(host, 0.0))
    if wait > 0:
        time.sleep(wait)
    _HOST_LAST[host] = time.monotonic()


def http_json(url: str, *, timeout: int = 30, attempts: int = 4) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        _throttle(url)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read().decode("utf-8", errors="replace")
            return json.loads(payload)
        except urllib.error.HTTPError as error:
            last_error = error
            backoff = 20.0 * attempt if error.code == 429 else 2.0 * attempt
            log.warning("http %s on %s, retrying in %ss", error.code, url, backoff)
            time.sleep(backoff)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            last_error = error
            log.warning("http attempt %s/%s failed for %s: %s", attempt, attempts, url, error)
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"could not fetch {url}: {last_error}")


def search_app(term: str, *, country: str = "kz", limit: int = 3) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode({"term": term, "country": country, "entity": "software", "limit": limit})
    payload = http_json(f"{APPSTORE_SEARCH_URL}?{query}")
    results = payload.get("results", [])
    return [
        {
            "app_id": item["trackId"],
            "name": item.get("trackName"),
            "seller": item.get("sellerName"),
        }
        for item in results
        if item.get("trackId")
    ]


def _entries(feed_payload: dict[str, Any]) -> list[dict[str, Any]]:
    feed = feed_payload.get("feed", {})
    entries = feed.get("entry", [])
    if isinstance(entries, dict):
        entries = [entries]
    return entries


def _label(node: Any) -> str | None:
    if isinstance(node, dict):
        value = node.get("label")
        return value if isinstance(value, str) else None
    return node if isinstance(node, str) else None


def fetch_appstore_reviews(
    app_id: int,
    app_name: str,
    *,
    country: str = "kz",
    pages: int = 10,
    sleep_seconds: float = 0.3,
) -> list[RawComplaint]:
    records: list[RawComplaint] = []
    for page in range(1, pages + 1):
        entries: list[dict[str, Any]] = []
        for url in _review_urls(page, app_id, country):
            entries = _entries(http_json(url))
            if entries:
                break
        if not entries:
            log.info("appstore %s page %s returned no reviews, stopping", app_id, page)
            break
        for entry in entries:
            text = normalize_text(_label(entry.get("content")) or "")
            title = normalize_text(_label(entry.get("title")) or "")
            rating_raw = _label(entry.get("im:rating"))
            if len(text) < 12:
                continue
            records.append(
                RawComplaint(
                    text=f"{title}. {text}" if title and title.lower() not in text.lower() else text,
                    source_kind="appstore_review",
                    group=f"appstore:{app_id}",
                    reference=f"https://apps.apple.com/{country}/app/id{app_id}",
                    rating=int(rating_raw) if rating_raw and rating_raw.isdigit() else None,
                    published=_label(entry.get("updated")),
                    external_id=_label(entry.get("id")),
                    meta={"app_name": app_name, "page": page},
                )
            )
        log.info("appstore %s (%s) page %s: %s reviews kept so far", app_id, app_name, page, len(records))
        time.sleep(sleep_seconds)
    return records


def fetch_hf_rows(
    dataset: str,
    *,
    config: str = "default",
    split: str = "train",
    text_field: str,
    title_field: str | None = None,
    rating_field: str | None = None,
    meta_fields: list[str] | None = None,
    max_rows: int = 2000,
    page_size: int = 100,
) -> list[RawComplaint]:
    records: list[RawComplaint] = []
    offset = 0
    while offset < max_rows:
        query = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": min(page_size, max_rows - offset),
            }
        )
        payload = http_json(f"{HF_ROWS_URL}?{query}", timeout=60)
        rows = payload.get("rows", [])
        if not rows:
            break
        for row in rows:
            values = row.get("row", {})
            text = normalize_text(str(values.get(text_field, "")))
            title = normalize_text(str(values.get(title_field, ""))) if title_field else ""
            if title and title.lower() not in text.lower():
                text = f"{title}. {text}"
            if len(text) < 12:
                continue
            rating_raw = values.get(rating_field) if rating_field else None
            records.append(
                RawComplaint(
                    text=text,
                    source_kind="huggingface_dataset",
                    group=f"hf:{dataset}",
                    reference=f"https://huggingface.co/datasets/{dataset}",
                    rating=rating_raw if isinstance(rating_raw, int) else None,
                    external_id=str(values.get("id", row.get("row_idx"))),
                    meta={
                        "dataset": dataset,
                        "config": config,
                        "split": split,
                        "fields": sorted(values),
                        **(
                            {name: values.get(name) for name in meta_fields}
                            if meta_fields
                            else {}
                        ),
                    },
                )
            )
        total = payload.get("num_rows_total")
        offset += len(rows)
        log.info("hf %s split=%s: fetched %s/%s rows", dataset, split, offset, total)
        if total is not None and offset >= int(total):
            break
    return records


def write_raw(records: list[RawComplaint], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False, sort_keys=True) + "\n")
    log.info("wrote %s raw records to %s", len(records), out_path.resolve().relative_to(REPO_ROOT))
    return len(records)


def load_sources() -> dict[str, Any]:
    return load("sources")


def collect_appstore(sources: dict[str, Any], pool: str) -> list[RawComplaint]:
    section = sources.get("appstore", {})
    pages = int(section.get("pages", 10))
    sleep_seconds = float(section.get("sleep_seconds", 1.0))
    country = str(section.get("country", "kz"))
    records: list[RawComplaint] = []

    for app in section.get(pool, []):
        app_id = int(app["app_id"])
        collected = fetch_appstore_reviews(
            app_id, str(app.get("name", app["term"])), country=country, pages=pages
        )
        log.info("appstore %s (%s): %s reviews", app_id, app.get("name"), len(collected))
        records.extend(collected)
        time.sleep(sleep_seconds)

    return records


def _slug(dataset: str) -> str:
    return dataset.replace("/", "__")


def fetch_googleplay_reviews(
    app_id: str,
    app_name: str,
    *,
    country: str = "kz",
    languages: tuple[str, ...] = ("kk", "ru"),
    count: int = 400,
) -> list[RawComplaint]:
    from google_play_scraper import Sort, reviews

    collected: dict[str, RawComplaint] = {}
    for ui_language in languages:
        try:
            results, _ = reviews(
                app_id,
                lang=ui_language,
                country=country,
                sort=Sort.NEWEST,
                count=count,
            )
        except Exception as error:
            log.warning("googleplay %s lang=%s failed: %s", app_id, ui_language, error)
            continue

        for item in results:
            text = normalize_text(str(item.get("content", "")))
            if len(text) < 12:
                continue
            review_id = str(item.get("reviewId") or "").strip()
            if not review_id or review_id in collected:
                continue
            score = str(item.get("score") or "")
            collected[review_id] = RawComplaint(
                text=text,
                source_kind="googleplay_review",
                group=f"googleplay:{app_id}",
                reference=f"https://play.google.com/store/apps/details?id={app_id}",
                rating=int(score) if score.isdigit() else None,
                published=str(item.get("at") or "") or None,
                external_id=review_id,
                meta={"app_name": app_name, "ui_language": ui_language, "app_id": app_id},
            )

        log.info("googleplay %s lang=%s: %s unique reviews so far", app_id, ui_language, len(collected))

    return list(collected.values())


def collect_googleplay(sources: dict[str, Any], pool: str, out_path: Path) -> list[RawComplaint]:
    section = sources.get("googleplay", {})
    country = str(section.get("country", "kz"))
    languages = tuple(str(item) for item in section.get("languages", ["kk", "ru"]))
    count = int(section.get("count_per_language", 400))
    sleep_seconds = float(section.get("sleep_seconds", 1.0))
    records: list[RawComplaint] = []

    for app in section.get(pool, []):
        app_id = str(app["app_id"])
        collected = fetch_googleplay_reviews(
            app_id,
            str(app.get("name", app_id)),
            country=country,
            languages=tuple(str(item) for item in app.get("languages", languages)),
            count=int(app.get("count", count)),
        )
        per_app = out_path.with_name(f"{out_path.stem}__{app_id}.jsonl")
        write_raw(collected, per_app)
        records.extend(collected)
        time.sleep(sleep_seconds)

    return records


def collect_huggingface(sources: dict[str, Any], pool: str, out_path: Path) -> list[RawComplaint]:
    records: list[RawComplaint] = []
    for entry in sources.get("huggingface", {}).get(pool, []):
        dataset = entry["dataset"]
        try:
            collected = fetch_hf_rows(
                dataset,
                config=entry.get("config", "default"),
                split=entry.get("split", "train"),
                text_field=entry["text_field"],
                title_field=entry.get("title_field"),
                rating_field=entry.get("rating_field"),
                meta_fields=entry.get("meta_fields"),
                max_rows=int(entry.get("max_rows", 2000)),
            )
        except RuntimeError as error:
            log.error("dataset %s failed: %s", dataset, error)
            continue
        per_source = out_path.with_name(f"{out_path.stem}__{_slug(dataset)}.jsonl")
        write_raw(collected, per_source)
        records.extend(collected)
    return records


def _restrict_pools(sources: dict[str, Any], only: list[str]) -> dict[str, Any]:
    wanted = set(only)
    restricted: dict[str, Any] = {}
    for channel, section in sources.items():
        if not isinstance(section, dict):
            restricted[channel] = section
            continue
        entries = {
            key: (
                [app for app in apps if isinstance(app, dict) and str(app.get("app_id")) in wanted]
                if all(isinstance(app, dict) and "app_id" in app for app in apps)
                else apps
            )
            if isinstance(apps, list)
            else apps
            for key, apps in section.items()
        }
        restricted[channel] = entries
    chosen = {
        str(app.get("app_id"))
        for section in restricted.values()
        if isinstance(section, dict)
        for apps in section.values()
        if isinstance(apps, list)
        for app in apps
        if isinstance(app, dict) and "app_id" in app
    }
    missing = sorted(wanted - chosen)
    if missing:
        raise ValueError(f"app ids absent from configs/sources.yaml: {missing}")
    return restricted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect raw complaint texts")
    parser.add_argument("channel", choices=["appstore", "googleplay", "huggingface", "all"])
    parser.add_argument("--pool", choices=["train_pool", "test_pool"], required=True)
    parser.add_argument("--out", required=True, help="output jsonl path under data/raw")
    parser.add_argument("--only", nargs="+", help="collect only these app ids")
    args = parser.parse_args(argv)

    sources = load_sources()
    if args.only:
        sources = _restrict_pools(sources, list(args.only))
        log.info("restricted collection to app ids: %s", ", ".join(sorted(args.only)))
    out_path = Path(args.out)
    records: list[RawComplaint] = []
    if args.channel in {"appstore", "all"}:
        records.extend(collect_appstore(sources, args.pool))
    if args.channel in {"googleplay", "all"}:
        records.extend(collect_googleplay(sources, args.pool, out_path))
    if args.channel in {"huggingface", "all"}:
        if args.pool == "test_pool":
            log.info("huggingface has no test_pool entries: the test set is collected manually only")
        else:
            records.extend(collect_huggingface(sources, args.pool, out_path))

    log.info("channel=%s pool=%s collected=%s", args.channel, args.pool, len(records))
    if records and args.channel == "appstore":
        write_raw(records, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

