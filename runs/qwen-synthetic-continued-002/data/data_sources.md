# Data Sources and Licenses

All collection code: `src/data/collect.py`. Every raw record keeps `source.kind`, `source.group`, `source.reference`,
`external_id`, date and rating, so any complaint can be traced back to its original page during the defense.

Counts below were produced on 2026-12-18 by `python -m src.data.inventory data/raw/**/*.jsonl`
(report file: `reports/raw_inventory.json`) and a per-file pass over `data/raw/test_candidates`. They are **raw fetched
candidates**, not labeled data: after deduplication, quality filtering and labeling the labeled pool will be smaller.

## 1. Channels that are reachable without any API key

| Channel | Endpoint / tool | Used for |
|---|---|---|
| App Store (Kazakhstan storefront) review RSS | `https://itunes.apple.com/kz/rss/customerreviews/page={n}/id={app}/sortby=mostrecent/json` | real dated consumer reviews with 1–5 rating |
| Google Play (Kazakhstan) | `google-play-scraper` 1.4.0 with `lang='kk', country='kz'` and `lang='ru'` | real dated reviews; the only practical **Kazakh** faucet found |
| Hugging Face dataset rows API | `https://datasets-server.huggingface.co/rows?...` | public review/support corpora (train and validation only) |

The iTunes `page=1` feed returns an empty feed for some apps; the collector then retries the page-less URL
(`.../customerreviews/id={app}/sortby=mostrecent/json`), which is why both URL forms are implemented.

## 2. Measured yield

Totals: **29 998 raw candidates** (13 799 training-pool + 16 199 test-pool), language by the rule of
`data/labeling_rules.md`: **ru 25 122 / kk 4 755 / mixed 121**, 57 source groups.

### Test pool (reserved for the 300 hand-collected test complaints; never used for training)

Measured after the deep pull (1 200 reviews per app per UI language) and after widening the pool by eight
Kazakh-heavy Kazakhstani apps:

| Source | Records | ru | kk | mixed |
|---|---:|---:|---:|---:|
| Google Play `ru.dublgis.dgismobile` (2GIS) | 1 565 | 1 043 | 517 | 5 |
| Google Play `kz.kaspi.mobile` (Kaspi.kz) | 1 559 | 938 | 615 | 6 |
| Google Play `kz.slando` (OLX Kazakhstan) | 1 441 | 981 | 454 | 6 |
| Google Play `ffinbank.MyFreedom` (Freedom SuperApp) | 1 254 | 801 | 445 | 8 |
| Google Play `kz.kolesa` (Kolesa.kz) | 1 160 | 826 | 330 | 4 |
| Google Play `com.qazpost.app` (QazPost) | 1 114 | 1 011 | 99 | 4 |
| Google Play `kz.krisha` (Krisha.kz) | 1 105 | 958 | 141 | 6 |
| Google Play `kz.mobile.mgov` (eGov mobile) | 1 066 | 648 | 412 | 6 |
| Google Play `kz.home.capp` (Home.kz) | 1 041 | 954 | 80 | 7 |
| Google Play `kz.chocofood.chocofoodapp` (Chocofood) | 992 | 883 | 108 | 1 |
| Google Play `kz.technodom.mobile` (Technodom) | 930 | 858 | 71 | 1 |
| Google Play `kz.eubank.smartbank` (Eurasian Bank) | 838 | 778 | 59 | 1 |
| App Store KZ (8 apps: Kaspi.kz, Sulpak, TechnoDom, Mechta, POST.KZ, Chocofood, 2GIS, Air Astana) | 658 | 616 | 38 | 4 |
| Google Play `kz.MobyDev.AirAstana` (Air Astana) | 624 | 604 | 20 | 0 |
| Google Play `sulpak.kz` (Sulpak) | 620 | 590 | 30 | 0 |
| Google Play `kz.mechta` (Mechta.kz) | 232 | 216 | 16 | 0 |
| Google Play `com.cta.thewine_shop` (The Wine Shop) | 0 | - | - | - |
| **Test pool total** | **16 199** | **12 705** | **3 435** | **59** |

`com.cta.thewine_shop` has no retrievable Kazakhstan reviews at all (0 records at both `lang=kk` and `lang=ru`) and is
kept in the config only as a recorded null result.

### Training pool (train + validation + holdout; synthetic also allowed here)

| Source | Records | ru | kk | mixed | License field |
|---|---:|---:|---:|---:|---|
| App Store KZ (19 banking/telco/marketplace apps) | 1 460 | 1 324 | 131 | 5 | public storefront reviews |
| Google Play KZ (12 apps: Halyk, Beeline, Kcell, Tele2, ForteApp, Plus24, OZON, WB, Yandex Go, inDrive, BeeTV, Glovo) | 2 857 | 1 874 | 868 | 29 | public storefront reviews |
| `Elanddd/2gis_review` | 1 139 | 915 | 212 | 12 | not stated in the card |
| `MisterWho31/russian-support-toxicity-balanced` | 3 995 | 3 994 | 0 | 1 | not stated in the card |
| `Romjiik/Russian_bank_reviews` | 4 000 | 3 998 | 0 | 2 | not stated in the card |
| `Spuf0Ain/kaspi.appliance_reviews` | 216 | 202 | 0 | 14 | not stated in the card |
| `kkenbbi/kazakh_reviews_2gis` | 132 | 2 | 129 | 1 | not stated in the card |

## 3. License position

- The five Hugging Face corpora ship an **empty license field** in their dataset cards (verified via
  `datasets-server.huggingface.co/info`). They therefore feed **only train and validation**, never the graded test
  set, and they are used as research text, not redistributed binaries.
- App Store and Google Play reviews are publicly displayed user-generated content. We store the text, the review id,
  the date and the rating, drop the author identity, and use them for a non-commercial course experiment.
- PII: author names and nicknames are never stored; the collector keeps `external_id` and the review date only.
  Phone numbers, order numbers and e-mails are removed before labeling.

## 4. Split discipline (leakage control)

- `configs/sources.yaml` defines `test_pool` and `train_pool` as **disjoint source lists**. A source group
  (`appstore:<id>`, `googleplay:<package>`, `hf:<dataset>`) appears in exactly one pool, so no complaint from a test
  source can reach training.
- `python -m src.data.validate data/test/labels.jsonl --split test --against data/processed/train.jsonl` audits exact
  duplicates (normalized text), near duplicates (character 5-gram Jaccard ≥ 0.8) and shared source groups.
- `is_synthetic` is mandatory; the test set rejects any synthetic record in code (`src/data/schema.py`).
- One product-level straddle is known and accepted: the Choco group appears as "Ryadom" (App Store, training pool) and
  as Chocofood (both storefronts, test pool). These are two different applications with different reviewer bases; the
  near-duplicate audit above is what actually protects the split, and it is run before the test set is locked.

## 5. Known gap: Kazakh and code-switched text

Measured facts, not assumptions (a screen over every raw file, re-run 2026-12-18 after widening the test pool):

- Kazakh is scarce in Russian-language storefront listings but not unreachable: Google Play queried with `lang='kk'`
  returns **3 435 Kazakh candidates in the reserved test pool** (19 % of it) and 1 320 in the training pool.
- **Code-switched `mixed` complaints are the scarcest category.** Across all 29 998 raw candidates the strict rule of
  `data/labeling_rules.md` finds 121. A deliberately loose screen (any Kazakh signal plus at least one Russian marker)
  finds **232 usable candidates inside the test pool** (>= 5 tokens, any rating).

How the gap was closed, and what the numbers say at each step:

| Test-pool depth | Candidates | loose-screened mixed |
|---|---:|---:|
| 8 apps, 200 reviews per app per language | 2 084 | 13 |
| 8 apps, 1 200 reviews per app per language | 6 729 | 85 |
| 16 apps (8 added: 2GIS, OLX, Kolesa, Krisha, Freedom, Home.kz, Eurasian Bank, eGov mobile), 1 200 reviews | 16 199 | **232** |

1. Deepening the same apps bought 6.5x the candidates for 6.5x the mixed - density unchanged. **Adding Kazakh-heavy
   Kazakhstani products** (eGov mobile, OLX, Kolesa, Krisha, Freedom SuperApp) bought 2.4x the candidates for 2.7x the
   mixed, and the Kaspi share of mixed fell from 58 % to 21 %, which matters because a mixed category sourced from one
   single app would not be a language measurement but a Kaspi measurement.
2. **Kazakh is covered**: `data/test/worksheet_kk.jsonl` holds 300 screened candidates rated 1-3 for 100 slots.
   **Russian is covered**: `data/test/worksheet_ru.jsonl` holds 500 screened candidates of at least 8 tokens.
   **Mixed** now has 232 screened candidates for 100 slots; the human screen will reject some of them (a Kazakh
   personal name or a borrowed word is not code-switching), so the surplus is deliberately below 3x and will be topped
   up from more KZ apps if the acceptance rate turns out to be under 45 %.
3. `data/test/worksheet_mixed.jsonl` is built with `python -m src.data.worksheet --language mixed --loose-mixed
   --ratings 1 2 3 4 5`. The rating filter is deliberately relaxed for this category because a 4-5 star review can
   still contain a real complaint ('barlyq jaqsy, tek jetkizu keshikti'), and complaint-ness is decided by the human
   labeler, not by stars.
4. Still not collected, and the next lever if the human screen rejects most candidates: Kazakh-language comment
   sections (Kazakh news posts, Kazakh YouTube channels, 2GIS pages of Kazakh-language businesses), where
   code-switching is the norm. This is the only channel that changes density rather than volume.
5. If fewer than 100 genuinely mixed real complaints survive labeling, the shortfall is reported as a limitation in
   the error-analysis section with the collected counts stated exactly; the test set is **not** padded with synthetic
   mixed examples, and the language split of the test set is reported as measured rather than as designed. This is
   written into `docs/preregistrations.md` before any experiment was run.
