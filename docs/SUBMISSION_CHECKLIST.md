# Final submission and repository cleanup

This is a checklist, not a claim that the work is verified or complete.

## Preserve evidence before cleanup

Keep the exact inputs, configs, predictions, results, experiment log (including failures),
environment information, reviewed annotations, test worksheets and manifest used for all reported numbers.
Keep the baseline and synthetic continuation separate. Do not change frozen test data or commit history.

Routine IDE settings and caches can be excluded. Git ignore rules affect only untracked files.
To remove the tracked IDE files and an already-applied patch from Git without deleting local copies:

```bash
git rm -r --cached --ignore-unmatch .idea
git rm --cached --ignore-unmatch extra_metrics.patch
git status --short
```

Do not delete temp/ as a whole. It contains the synthetic training examples, combined data, review evidence and a merge/continuation script. If relocating those files, inspect all path references first and preserve the original versions and provenance.
Keep run_backups/ until its failed experiments and unique evidence have been archived securely.
Do not remove checkpoint directories until the final adapters and any required resume states have verified backups.
The separate Hugging Face Space can be linked instead of duplicating its repository; the nested Git entry should be reviewed before removal.

## Evidence checklist

- [ ] Verify original test collection and manual review; state what AI assisted with.
- [ ] Document the actual test publication chronology; preserve original commit history.
- [ ] Verify manifest checksums against the actual test files.
- [ ] Check ID, source-group and text/near-duplicate separation between splits.
- [ ] Verify that dataset licenses permit the published files; remove credentials and personal data appropriately.
- [ ] Check every reported result against its saved predictions, labels and seed.
- [ ] Verify the hallucination annotations and denominator; distinguish manual review from automated signals.
- [ ] Document representative errors by language and by cause.
- [ ] Explain at least one genuine unsuccessful result, including failed experiments.
- [ ] Document the baseline's single seed and ask the instructor if deterministic decoding satisfies the seed requirement.
- [ ] Record a comparable latency-per-request benchmark with batch size 1 separately from the historical predictions.
- [ ] Link the actual trained adapters for every reported method/seed and include revision and hashes.
- [ ] Reproduce a metric and test inference on new input in a clean environment.
- [ ] Write a 1–2 page report and at most five defense slides independently.
- [ ] Add a truthful AI-use statement, including assistance with code and data labeling actually received.

## Read-only checks (examples)

From the repository root:

```bash
git status --short
git log --follow -- runs/qwen-expanded-full-1/data/test/MANIFEST.json
git log --follow -- runs/qwen-expanded-full-1/data/test/labels.jsonl
sha256sum runs/qwen-expanded-full-1/data/test/complaints.jsonl
sha256sum runs/qwen-expanded-full-1/data/test/labels.jsonl
git ls-files | grep -E '(^|/)(\.env($|\.)|\.idea/|__pycache__/)' || true
```

Compare checksums with the manifest; do not replace recorded hashes to make a mismatch disappear.
The filename check is not a complete secret or privacy audit. If a credential was committed, revoke it;
removing a tracked file in a later commit does not remove it from history. Discuss any test provenance
problem with the instructor rather than manufacturing earlier commits or silently replacing the test.

## Report / defense outline

1. Problem, research question, hypothesis.
2. Data, data provenance, test independence, architecture and training objective.
3. Methods, hyperparameter selection, seeds and comparable experimental settings.
4. Actual results, confidence intervals, computation costs and error analysis.
5. Negative result, limitations, deployment, monitoring and AI-use disclosure.
