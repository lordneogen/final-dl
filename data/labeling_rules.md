# Labeling Rules

Fixed before any labeling and before any training. All three methods (Few-shot Prompting, LoRA, QLoRA) use these
rules unchanged. Source of truth for allowed values: `configs/taxonomy.yaml`; the code reads that file, it does not
duplicate the lists.

## 1. Output schema

Every labeled complaint is one JSON object:

```json
{
  "id": "test_001",
  "text": "Мне пришёл повреждённый телефон, хочу вернуть деньги",
  "product": "electronics",
  "problem_type": "damaged",
  "customer_request": "refund",
  "language": "ru",
  "reply": "Приносим извинения, вы можете оформить возврат.",
  "is_synthetic": false,
  "source": {"kind": "googleplay_review", "group": "googleplay:kz.kaspi.mobile", "reference": "https://..."}
}
```

## 2. Closed value sets

| Field | Allowed values |
|---|---|
| `product` | `electronics`, `clothing`, `food`, `home`, `beauty`, `other` |
| `problem_type` | `damaged`, `wrong_item`, `late_delivery`, `missing_item`, `other` |
| `customer_request` | `refund`, `replacement`, `repair`, `information`, `other` |
| `language` | `kk`, `ru`, `mixed` |

Any other value is a labeling or prediction error, not a synonym. `broken`, `Доставка`, `возврат денег`, `kz`,
`русский` are all invalid.

## 3. Field decision order

Decide in this order, one field at a time, from the complaint text alone.

1. `product` — what the complaint is about. Physical goods map to the listed category; a complaint about a service
   (bank transfer, mobile plan, delivery fee) is `other`. When several goods are involved, use the goods the complaint
   asks to act upon.
2. `problem_type` — the failure that happened.
   - `damaged`: the item arrived broken, defective, scratched, expired as a defect of the item itself.
   - `wrong_item`: a different item, size, color or model than ordered was delivered.
   - `late_delivery`: the item or service did not arrive on time; includes "still not delivered".
   - `missing_item`: part of the order is absent (short shipment, no charger in the box).
   - `other`: none of the above (rude staff, wrong charge amount, app failure).
   - If both `damaged` and `wrong_item` apply, label the one the customer asks to fix.
3. `customer_request` — what the customer asks for.
   - `refund`: money back, "верните деньги", "ақшамды қайтарыңыз".
   - `replacement`: a new item instead of this one, exchange for correct size/model.
   - `repair`: fix the item.
   - `information`: the customer asks what happened / what to do, without demanding an action.
   - `other`: anything else (complaint about staff, request to cancel).
   - A complaint that only states a problem and asks a question is `information`.
4. `language` — see section 4.
5. `reply` — see section 5.

## 4. Language rule

Applied automatically as a pre-label by `src/data/language.py`, then verified by a human. A complaint is:

- `kk` if it contains at least one Kazakh-specific letter (`ә ө ұ ү қ ғ ң һ і`, also Latin `ә ө ұ ү қ ғ ң і`) or at
  least one Kazakh marker word from `configs/taxonomy.yaml`, and fewer than 2 Russian marker words.
- `mixed` if it satisfies the Kazakh condition **and** contains at least 2 distinct Russian marker words.
- `ru` if it contains at least 2 distinct Russian marker words and no Kazakh signal.
- Otherwise `ru` with `needs_review = true` (short or ambiguous text; a human decides and the case is logged in
  section 7).

The rule is deliberately mechanical so that both labeling and evaluation are reproducible; the human pass exists
because the letter test misses Kazakh words written with shared Cyrillic letters.

## 5. Reply rules

- One or two sentences, in the language of the complaint (for `mixed`, the dominant language of the complaint).
- Apology plus what happens next. No invented facts: no brand, no order number, no date, no amount, no delivery
  promise that is not in the complaint.
- A generic polite apology is allowed and is not a hallucination.

## 6. Normalization (identical for all three methods)

- Labels compared after `normalize_label`: trim, collapse whitespace, `casefold`, spaces and hyphens to `_`.
- Text normalization: Unicode NFC, control characters removed, whitespace collapsed. No translation, no language
  correction, no spelling correction of the complaint.
- The model output is normalized only by `src/pipeline.py::normalize_parsed`, and only into an allowed value
  (for example `Damaged` to `damaged`). Any value that is still outside the taxonomy after normalization is a
  schema violation.
- Scoring rules are fixed in `configs/evaluation.yaml`: unparseable JSON gives zero on all four scored fields; an
  out-of-taxonomy value keeps per-field scoring but makes the output schema-invalid, which lowers the Valid JSON Rate.

## 7. Ambiguous cases

Every case a human overrode or had to think about is appended here with the reason. This is the record the defense
shows for "how did you label ambiguous examples".

| id | text (truncated) | machine label | human label | reason |
|---|---|---|---|---|
| _to be filled during labeling_ | | | | |

## 8. Provenance and PII

- Every record keeps `source.kind`, `source.group` (one app, one dataset, one store = one group) and
  `source.reference`.
- Reviews keep their original text. Author names, nicknames, phone numbers, order numbers and emails are dropped
  before labeling; the raw fetched record (with `external_id`, date and rating) is kept in `data/raw/` and
  `data/test/raw/` as proof of collection.
- `is_synthetic` is mandatory on every record. The test set contains only `is_synthetic: false`.

## 9. Checks

```bash
python -m src.data.validate data/processed/train.jsonl --split train
python -m src.data.validate data/processed/validation.jsonl --split validation
python -m src.data.validate data/test/labels.jsonl --split test --against data/processed/train.jsonl
```

The last command also reports exact and near duplicates and shared source groups between the test set and the
training pool; all three must be zero (or explained in section 7) before training starts.
