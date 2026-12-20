# Filter raw data, construct labeling candidates and separate approved records by source group.
"""Build immutable unlabeled training candidates, independently of data/processed."""
from __future__ import annotations
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.data.normalize import normalize_text, read_jsonl, tokenize, dedup_key, char_ngrams
from src.data.schema import assert_dataset

VERSION = 1
SPLITS = ("train", "validation", "holdout")

def source_files(root, path):
    allowed = (root/"data/raw/train").resolve()
    directory = Path(path).resolve()
    if directory != allowed:
        raise ValueError("Only data/raw/train is allowed; independent test data is never read.")
    files = sorted(directory.glob("*.jsonl"))
    if not files or any(p.resolve().parent != allowed for p in files):
        raise ValueError("No raw training JSONL or unsafe symlink.")
    return files

def file_hashes(files):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

# Use a Jaccard prefix filter to avoid storing every possible candidate pair.
def remove_near(rows, threshold=.8):
    # Exact Jaccard prefix filter: rare-first ordering avoids quadratic candidate memory.
    sets=[char_ngrams(r["text"],5) for r in rows]
    freq=Counter(g for grams in sets for g in grams)
    index=defaultdict(list)
    kept=[]
    for i,grams in enumerate(sets):
        if not grams: continue
        prefix=sorted(grams,key=lambda g:(freq[g],g))[:len(grams)-math.ceil(threshold*len(grams))+1]
        candidates={j for g in prefix for j in index[g]}
        duplicate=False
        for j in candidates:
            other=sets[j]
            if min(len(grams),len(other)) < threshold*max(len(grams),len(other)):
                continue
            overlap=len(grams & other)
            if overlap/(len(grams)+len(other)-overlap)>=threshold:
                duplicate=True
                break
        if not duplicate:
            kept.append(rows[i])
            for g in prefix:index[g].append(i)
    return kept

# Filter records using provenance, normalization and selection settings before labeling.
def candidates(root, path, *, redact, seed=42, limit=None, include_hf=False, include_positive=False):
    files=source_files(root,path)
    groups=defaultdict(list); seen=set(); counts=Counter()
    for p in files:
        for row in read_jsonl(p):
            counts["raw"]+=1
            kind=row.get("source_kind");group=row.get("group")
            if kind not in ("googleplay_review","appstore_review","huggingface_dataset") or not group or not row.get("reference"):
                counts["missing_provenance"]+=1;continue
            if kind=="huggingface_dataset" and not include_hf:
                counts["hf_excluded_unverified_license"]+=1;continue
            rating=row.get("rating")
            if not include_positive and isinstance(rating,(int,float)) and rating>3:
                counts["high_rating_excluded"]+=1;continue
            text=normalize_text(redact(str(row.get("text",""))))
            if not 8<=len(text)<=1000 or len(tokenize(text))<5:
                counts["length_filter"]+=1;continue
            key=dedup_key(text)
            if not key or key in seen:
                counts["exact_removed"]+=1;continue
            seen.add(key)
            external=str(row.get("external_id") or "")
            rid="raw_"+hashlib.sha256((str(group)+"\0"+external+"\0"+key).encode()).hexdigest()[:24]
            groups[str(group)].append({"id":rid,"text":text,"rating":rating,"is_synthetic":False,
                "source":{"kind":kind,"group":str(group),"reference":row["reference"],"external_id":external,
                          "published":row.get("published")}})
    rng=random.Random(seed); order=sorted(groups);rng.shuffle(order)
    for group in order:rng.shuffle(groups[group])
    # Interleave groups so limited smoke/default preview is not just one source.
    rows=[]
    length=max((len(g) for g in groups.values()),default=0)
    for i in range(length):
        for group in order:
            if i<len(groups[group]):rows.append(groups[group][i])
    before=len(rows)
    rows=remove_near(rows)
    counts["near_removed"]=before-len(rows)
    counts["eligible_after_dedupe"]=len(rows)
    if limit is not None: rows=rows[:limit]
    counts["selected"]=len(rows)
    if len({r["source"]["group"] for r in rows})<3:
        raise ValueError("Need at least three distinct source groups; increase --limit or collect more training sources.")
    return rows,dict(counts),file_hashes(files)

# Allocate entire source groups rather than individual records across splits.
def split_approved(records,seed=42):
    """Approximate 70/15/15 while never placing a source group in multiple splits."""
    assert_dataset(records,split="train")
    groups=defaultdict(list)
    for r in records:groups[r["source"]["group"]].append(r)
    if len(groups)<3:raise ValueError("At least three approved source groups are required.")
    ordered=sorted(groups)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda g:-len(groups[g]))
    total=len(records); targets=dict(zip(SPLITS,(total*.70,total*.15,total*.15)))
    out={s:[] for s in SPLITS}
    for i,g in enumerate(ordered):
        empty=[s for s in SPLITS if not out[s]]
        options=empty if len(ordered)-i<=len(empty) else list(SPLITS)
        dest=max(options,key=lambda s:targets[s]-len(out[s]))
        out[dest].extend(groups[g])
    for name,rows in out.items():
        if not rows:raise ValueError(f"Empty split {name}")
        assert_dataset(rows,split="validation" if name=="validation" else "train")
    return out
