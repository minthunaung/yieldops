# Human-agreement baseline — method

**Purpose.** Measure how much two independent yield engineers agree
when they label the same 100 historical excursions as Test / Product /
Technology / Review, using `LABELLING_GUIDE.md`. That agreement number
is the baseline every model must be judged against. No agreement
numbers are reported here — there are no labelled cases yet. This file
defines the method only.

## 1. Setup

- **Cases:** the same 100 cases in `labelling_sheet_template.csv`
  (EXC-001 to EXC-100), labelled independently by **two** yield
  engineers (Reviewer A and Reviewer B).
- **Blind:** neither reviewer sees the other's labels until both have
  finished all 100. No discussion of individual cases during labelling.
- **Same material:** both reviewers get the same evidence pack per
  case (test results, process data, pre-silicon evidence, change log).
  If one reviewer had extra evidence, the agreement number is meaningless
  — record any evidence asymmetry in `disagreement_notes`.
- **Same guide:** both reviewers use the current `LABELLING_GUIDE.md`. If the
  guide changes mid-way, restart the count — do not mix guide versions.

## 2. What to record

File: `agreement_sheet_template.csv` — one row per case, columns:
`case_id, reviewer_A, reviewer_B, label_A, label_B, agree_yes_no,
disagreement_notes`.

- `label_A` / `label_B`: Test / Product / Technology / Review.
- `agree_yes_no`: yes if `label_A == label_B`, else no.
- `disagreement_notes`: filled in **after** both labels are in, during
  adjudication (§5) — what each reviewer saw differently.

## 3. Metrics to report

Report **all three**, on the same 100 cases. Do not report only the
flattering one.

### 3.1 Percentage agreement

```
Po = (number of cases where label_A == label_B) / 100
```

Simple, intuitive, but it does not correct for chance agreement
(e.g. if both reviewers label most cases "Test", they will agree
often by chance alone).

### 3.2 Cohen's kappa

```
kappa = (Po - Pe) / (1 - Pe)
```

where `Pe` is the agreement expected by chance, from the reviewers'
marginal label distributions:

```
Pe = sum over classes c of ( fraction of cases A labelled c
                             × fraction of cases B labelled c )
```

- Compute `Pe` from the actual label counts in the agreement sheet —
  do not assume equal class frequencies.
- **Spreadsheet method:** make a 4×4 confusion table (rows = A,
  columns = B, classes in order Test, Product, Technology, Review).
  `Po` = sum of the diagonal / 100. For each class c, `Pe` contributes
  (row total for c / 100) × (column total for c / 100). Sum those four
  products to get `Pe`, then apply the formula above.

**Interpretation (Landis & Koch, 1977 — conventional, not a hard rule):**

| kappa | Reading |
|---|---|
| < 0.00 | Worse than chance |
| 0.00–0.20 | Slight |
| 0.21–0.40 | Fair |
| 0.41–0.60 | Moderate |
| 0.61–0.80 | Substantial |
| 0.81–1.00 | Almost perfect |

Report kappa to two decimal places, with the 4×4 table, so anyone can
recompute it. Also report **per-class agreement**: for each class,
of the cases where at least one reviewer chose it, how often did
both choose it? A high overall kappa can hide one class (often
Product, the rarest) on which reviewers almost never agree.

### 3.3 Review-rate agreement

Report, separately, how often each reviewer chose **Review**, and how
often they agreed on Review. If A chooses Review on 30 cases and B
on 10, the two reviewers have different abstention thresholds — that
is a finding in itself, and it must be aligned (see §5) before the
labels are used to train a model that is supposed to abstain.

## 4. Why agreement is the ceiling for any model claim

A model cannot credibly beat the humans who labelled its training
data, on the same task, with the same evidence.

- If two engineers agree on **85%** of cases (Po = 0.85), then at
  least 15% of cases are genuinely ambiguous given the evidence
  available. A model claiming **95%** accuracy on that task is
  almost certainly overfitting, leaking, or being evaluated on
  easier cases — it is not 10 points better than the humans, it is
  measuring something else.
- The same applies to kappa: a model whose agreement with the
  adjudicated labels is far above the human–human kappa should be
  treated as suspicious, not celebrated, until the evaluation is
  re-checked (split by lot? by time? same evidence?).
- **Practical rule:** set the model's target at or below the
  human-agreement level, and report the model-vs-human agreement
  alongside the human–human agreement, on the same cases, with the
  same split. If the model is evaluated on a different, easier set,
  say so.

This is also why **Review is a first-class label**: cases where humans
disagree are the cases the model should abstain on. A model that
never abstains, on a task where humans disagree 15% of the time, is
a model that is wrong with confidence on ambiguous cases.

## 5. Adjudication — what to do with disagreements

1. List every case where `label_A != label_B`.
2. Both reviewers re-read the evidence pack together, with the guide
   open, and decide a **final label** — or agree the case stays
   **Review** (unresolvable with the evidence available).
3. Record the final label in the labelling sheet's `label` column,
   and the reason in `disagreement_notes` (e.g. "A saw site
   correlation, B saw tool fault same day — agreed Review, needs
   retest").
4. **Do not** change the original `label_A` / `label_B` in the
   agreement sheet — the agreement metrics in §3 are computed on the
   original independent labels, not the adjudicated ones.
5. If a pattern of disagreement appears (e.g. Test vs Technology
   whenever a program change and a tool change coincide), write it
   down and **revise the guide** — then re-label any cases affected
   by the revision, and re-measure agreement on those cases.

## 6. Sample size note

100 cases is a starting point, not a precise estimate. With 100 cases,
a 95% confidence interval on an 85% agreement rate is roughly
±7 percentage points. That is enough to set a model target and to
spot a large gap, and not enough to claim a 2–3 point model
improvement. If the first 100 show kappa below 0.6 (moderate), fix
the guide and the evidence packs before labelling more — more cases
will not fix a disagreement that comes from ambiguous rules.
