# Post-hoc evaluation helpers: preserve test evidence, inspect prompting, and manage hallucination reviews.
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def read(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def dump(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)

def save(p, content):
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(p)

def experiment(eid):
    if not eid or Path(eid).name != eid or eid.startswith("."):
        raise SystemExit("Invalid ID")
    p = ROOT / "runs" / eid
    if not (p / "experiment.json").is_file():
        raise SystemExit(f"Experiment not found: {p}")
    return p

# Prepare and record the holdout artifacts and their checksums.
def freeze(r):
    from src.data.schema import assert_dataset
    from src.data.normalize import dedup_key, char_ngrams
    ds = r / "data/processed"
    test = read(ds / "holdout.jsonl")
    seen = read(ds / "train.jsonl") + read(ds / "validation.jsonl")
    if not test or any(x.get("is_synthetic") is not False for x in test):
        raise SystemExit("Holdout must be nonempty and real-only.")
    assert_dataset(test, split="test")
    if {x["id"] for x in seen} & {x["id"] for x in test}:
        raise SystemExit("ID leakage")
    groups = lambda rows: {x.get("source", {}).get("group") for x in rows}
    if any(not g for g in groups(test)) or groups(test) & groups(seen):
        raise SystemExit("Source-group leakage or missing source group.")
    keys = {dedup_key(x["text"]) for x in seen}
    if any(dedup_key(x["text"]) in keys for x in test):
        raise SystemExit("Exact text leakage")
    ref = [char_ngrams(x["text"], 5) for x in seen]
    for x in test:
        a = char_ngrams(x["text"], 5)
        for b in ref:
            if not a or not b or min(len(a),len(b)) < .8 * max(len(a),len(b)):
                continue
            n = len(a & b)
            if n / (len(a)+len(b)-n) >= .8:
                raise SystemExit(f"Near-duplicate leakage: {x['id']}")
    folder = r / "data/test"
    payloads = {
        folder / "labels.jsonl": dump(test),
        folder / "complaints.jsonl": dump([{"id":x["id"],"text":x["text"]} for x in test]),
    }
    manifest = {"labels": hashlib.sha256(payloads[folder / "labels.jsonl"].encode()).hexdigest(),
                "complaints": hashlib.sha256(payloads[folder / "complaints.jsonl"].encode()).hexdigest(),
                "source": "reserved_real_holdout", "records":len(test),
                "label_review_status":"not_verified_by_this_tool"}
    payloads[folder / "MANIFEST.json"] = json.dumps(manifest, indent=2) + "\n"
    for p, data in payloads.items():
        if p.exists() and p.read_text(encoding="utf-8") != data:
            raise SystemExit(f"Refusing to replace existing frozen test: {p}")
    for p,data in payloads.items():
        if not p.exists():
            save(p,data)
    print(f"Frozen {len(test)} real holdout records; no detected train/validation leakage.")
    print("Languages:", dict(Counter(x["language"] for x in test)))
    print("Review label quality before reporting this as a gold test.")

def fix_prompt():
    p = ROOT / "src/inference/generate.py"
    s = p.read_text(encoding="utf-8")
    marker = "    # Preserve the full few-shot prompt."
    if marker in s:
        print("Few-shot fix already installed.")
        return
    old = '    max_input_tokens = int(load("model")["generation"]["max_input_tokens"])'
    if s.count(old) != 1:
        raise SystemExit("Unknown generate.py version; no changes made.")
    new = old + '\n' + marker + '\n    if any(m.get("role") == "user" and m.get("content", "").startswith("Examples:") for messages in messages_batch for m in messages):\n        max_input_tokens = max(max_input_tokens, 2048)'
    backup = p.with_suffix(".py.before_fewshot")
    if backup.exists():
        raise SystemExit(f"Backup already exists: {backup}")
    compile(s.replace(old,new), str(p), "exec")
    shutil.copy2(p,backup)
    save(p,s.replace(old,new))
    print("Few-shot input budget raised to 2048; adapter inference unchanged. Run a small validation check.")

def diagnostic(r):
    p = r / "predictions/prompting/validation.jsonl"
    rows = read(p)
    print("Parse errors:", Counter(x.get("parse_error") for x in rows))
    for x in rows[:3]:
        print("Tokens:",x.get("prompt_tokens"),"Error:",x.get("parse_error"),"Raw:", repr(x.get("raw"))[:800])

def archive(r):
    folder = r / "reports/prompting_before_fix"
    paths = [r/"predictions/prompting/validation.jsonl", r/"predictions/prompting/validation.jsonl.partial",
             r/"experiments/results/prompting-val.json"]
    for p in paths:
        if p.exists() and (folder / p.name).exists():
            raise SystemExit("Old baseline backup exists. No changes made.")
    folder.mkdir(parents=True,exist_ok=True)
    for p in paths:
        if p.exists():
            shutil.move(str(p),folder/p.name)
    print("Archived old validation baseline only. Training weights untouched.")

# Select review examples from saved test predictions.
def cases(r, n):
    labelpath = r / "data/test/labels.jsonl"
    labels = {x["id"]:x for x in read(labelpath)}
    sample = sorted(random.Random(42).sample(sorted(labels),min(n,len(labels))))
    for f in sorted((r/"experiments/results").glob("*.json")):
        res = json.loads(f.read_text(encoding="utf-8"))
        if res.get("split") != "test":
            continue
        pp = r / res["predictions"]
        pred = {x["id"]:x for x in read(pp)}
        prediction_hash = digest(pp)
        for i in sample:
            row = pred[i]
            parsed = row.get("parsed")
            reply = parsed.get("reply") if isinstance(parsed,dict) else None
            reply = reply if isinstance(reply,str) and reply.strip() else ""
            yield {"run_id":res["run_id"],"id":i,"text":labels[i]["text"],"reply":reply,
                   "prediction_sha256":prediction_hash,
                   "hallucination":"" if reply else "not_applicable","reason":""}

def review(r,n):
    rows = list(cases(r,n))
    if not rows:
        raise SystemExit("No test predictions yet.")
    p = r/"reports/hallucination_review.csv"
    if p.exists():
        raise SystemExit(f"Review already exists: {p}")
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    save(p.with_suffix(".meta.json"),json.dumps({"sample":n,"labels_sha256":digest(r/"data/test/labels.jsonl")}))
    print(f"Review {len(rows)} rows: {p}")
    print("Fill hallucination with 0 or 1; explain 1 in reason. No reply = not_applicable.")

# Validate the review CSV and attach the reviewed hallucination measurements to saved results.
def apply(r):
    p = r/"reports/hallucination_review.csv"
    meta = json.loads(p.with_suffix(".meta.json").read_text())
    if meta["labels_sha256"] != digest(r/"data/test/labels.jsonl"):
        raise SystemExit("Test labels changed since review.")
    with p.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    expected={(x["run_id"],x["id"]):x for x in cases(r,meta["sample"])}
    keys=[(x["run_id"],x["id"]) for x in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=set(expected):
        raise SystemExit("Review rows changed or missing.")
    by={}
    for row in rows:
        original=expected[(row["run_id"],row["id"])]
        if any(row[k]!=original[k] for k in ("text","reply","prediction_sha256")):
            raise SystemExit("Prediction or review source changed.")
        value=row["hallucination"].strip().lower()
        bucket=by.setdefault(row["run_id"],{"annotated":0,"with_hallucination":0,"invalid_or_empty_reply":0,"reasons":Counter()})
        if not original["reply"]:
            if value!="not_applicable": raise SystemExit("No reply must be not_applicable")
            bucket["invalid_or_empty_reply"]+=1
            continue
        if value not in ("0","1") or (value=="1" and not row["reason"].strip()):
            raise SystemExit(f"Unfinished review: {row['run_id']} {row['id']}")
        bucket["annotated"]+=1
        if value=="1":
            bucket["with_hallucination"]+=1
            bucket["reasons"][row["reason"].strip()]+=1
    changes=[]
    for f in (r/"experiments/results").glob("*.json"):
        data=json.loads(f.read_text())
        if data.get("run_id") not in by: continue
        b=by[data["run_id"]]
        if b["annotated"]:
            b["hallucination_rate"]=round(b["with_hallucination"]/b["annotated"],6)
            data["hallucination"]=b
        else:
            data.pop("hallucination",None)
            data["hallucination_review"]=b
        changes.append((f,json.dumps(data,ensure_ascii=False,indent=2)))
    for f,data in changes: save(f,data)
    print("Updated",len(changes),"test results. Rebuild report with --report-only.")

def main():
    a=argparse.ArgumentParser()
    a.add_argument("command",choices=["freeze","fix-prompt","diagnostic","archive","review","apply"])
    a.add_argument("--id",default="qwen-expanded-full-1")
    a.add_argument("--sample",type=int,default=50)
    args=a.parse_args()
    if args.command=="fix-prompt":
        fix_prompt(); return
    r=experiment(args.id)
    os.environ["DL_EXPERIMENT_ID"]=args.id
    if args.command=="review":
        if args.sample<1: raise SystemExit("Sample must be positive.")
        review(r,args.sample)
    else:
        {"freeze":freeze,"diagnostic":diagnostic,"archive":archive,"apply":apply}[args.command](r)
if __name__=="__main__":
    main()
