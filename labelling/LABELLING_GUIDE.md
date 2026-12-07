# Labelling guide — Test / Product / Technology yield-loss classification

**Purpose.** Turn a historical yield excursion into a labelled case a model
can learn from, and a human can audit. This guide is for the two yield
engineers who will label the first 100 cases (see
`agreement_method.md`). It does **not** contain any real labelled cases.
All worked examples below are marked **EXAMPLE / SYNTHETIC** — they are
illustrations of how to apply the rules, not real lots, not real labels.

**Scope.** One case = one excursion: one product, one test insertion
(normally wafer sort), one lot (or a small group of lots with the same
signature), one time window. If the signature changes mid-window, split
it into two cases. If you cannot bound the case, label it **Review** —
do not force a class.

**Golden rule.** Label the **cause of the yield loss**, not the pattern
on the wafer map, not the symptom, and not the team that fixed it.
A Scratch pattern can be Test, Product, or Technology. The pattern is
evidence. The cause is the label.

---

## 1. The three classes

### 1.1 Test — the measurement / test system is wrong

The silicon is (probably) fine. The test, the handler, the program, or
the test environment mis-measures it, mis-handles it, or rejects good
dies.

**Includes:** test program (limits, timing, test sequence, program
revision), test driver / test vectors, ATE hardware or channel, handler
/ contact / probe card, site-to-site differences, temperature control
during test, test-time / parallel-test artefacts, binning / disposition
logic in test.

**Typical evidence:**
- Loss correlates with **site** (one site fails, others pass the same
  wafers), or with a **program revision** (loss starts the day a new
  revision is released, and reverts on rollback).
- Same wafer retested on a different tester / site / program passes.
- Failures cluster on **contact / IDD**, on a specific test, or on a
  specific bin (SBIN) with no matching process or design signal.
- Temperature: loss appears only at hot / cold test, with no
  corresponding process shift.
- A test-program change, a handler change, or a probe-card change
  fixes it — and no process or design change was made at the same time.

**Label Test only if** you can point to a test-system change, correlation,
or retest result. "We think it might be test" is **Review**, not Test.

### 1.2 Product — the design / product is wrong

The design, the specification, or the product's own behaviour makes
good silicon fail, or makes marginal silicon untestable / unreliable.

**Includes:** RTL / design bug, design marginality (timing, power,
signal integrity), specification error or ambiguity, characterisation
gap, reliability / ageing mechanism in the design, layout weakness,
testability / DFT gap, firmware / ROM behaviour.

**Typical evidence:**
- **Pre-silicon evidence:** the failing behaviour is reproduced in
  simulation, or triaged to an RTL module (e.g. VCDiag-style triage),
  or matches a known erratum / design note.
- Loss follows the **design revision / product variant**, not the test
  program or the process lot.
- Failures are **functional / pattern-dependent** in a way that matches
  a design feature (a specific mode, a specific block, a specific
  sequence), and test and process evidence are both clean.
- A design fix, a spec change, a screening change, or a workaround in
  firmware fixes it — and no test or process change was made at the
  same time.

**Label Product only if** there is design-side evidence (simulation,
triage, erratum, design-revision correlation). A scattered pattern
alone is **not** Product evidence.

### 1.3 Technology — the process / technology is wrong

The manufacturing process, the tool, or the material makes the silicon
itself defective.

**Includes:** process step / recipe, tool fault or drift, material /
wafer quality, process window / marginality, contamination, lithography
/ etch / deposition / CMP issues, package / assembly process.

**Typical evidence:**
- Loss correlates with **process** data: a process step, a tool, a
  chamber, a recipe change, a PCM (process control monitor) shift,
  a wafer / lot process history.
- **Wafer-map pattern + tool evidence together:** e.g. an Edge-Ring
  or Center pattern that tracks a specific tool / chamber, or a
  pattern that appears on wafers processed together and not on
  others.
- **Tool-fault evidence:** PHM / FDC / tool-sensor data shows a fault,
  drift, or excursion on the same tool and time window.
- A process fix, a tool repair / recalibration, a recipe change, or
  a material change fixes it — and no test or design change was made
  at the same time.

**Label Technology only if** there is process / tool evidence, not
just a wafer pattern. A Center pattern alone is **not** Technology
evidence.

---

## 2. Evidence to check per case — the checklist

Check **all four** evidence families before labelling. Write what you
checked in the `evidence` column of the sheet, even if the answer was
"checked, clean". "Not checked" is a reason to choose Review.

| Evidence family | What to check | Where it lives (generic) |
|---|---|---|
| **Test** | Program revision + date, site mix, temperature, contact/IDD, failing test / SBIN, retest result on another site/tester | Test results, STDF/ATDF, test log, program-revision history |
| **Process / Technology** | PCM, tool / chamber / recipe, process step history, wafer-map pattern, FDC / tool-sensor data | MES, FDC, yield system, process history |
| **Product / Design** | Design revision, simulation / RTL triage, errata, spec, characterisation data | Design / verification records, pre-silicon triage, errata |
| **Time / lot** | When did it start? Which lots? Did it stop? What changed that day? | Lot history, change log — test, process, and design changes on the same date |

**Minimum evidence to label (not Review):** at least one positive
piece of evidence for the chosen class **and** at least one checked-and-
clean result for each of the other two classes. If you only checked one
family, choose Review.

---

## 3. Decision rules

Apply in order. Stop at the first rule that fits.

1. **Test** — loss correlates with site, program revision, temperature,
   contact, or a specific test, AND retest / rollback supports it,
   AND process + design evidence are checked and clean.
2. **Technology** — loss correlates with a process step, tool, chamber,
   recipe, or PCM shift, AND test + design evidence are checked and
   clean.
3. **Product** — pre-silicon / design evidence points to a design
   cause (simulation, triage, erratum, design-revision correlation),
   AND test + process evidence are checked and clean.
4. **Review (abstain)** — any of: evidence is missing for a family,
   evidence conflicts (e.g. both a program change and a tool change
   on the same day), the pattern is novel / never seen before, the
   loss is near-total / ambiguous, or two reviewers would reasonably
   disagree. **Review is a correct answer, not a failure.** The model
   must learn to abstain here too.

### 3.1 Mixed / conflicting evidence

- **Two changes on the same day** (e.g. new program revision AND a
  tool repair): choose **Review**, and note both changes in
  `disagreement_notes`. Do not guess which one caused it.
- **Mixed wafer patterns** (e.g. Edge-Ring + Scratch on the same lot):
  note both patterns in `pattern`. If the evidence points to one
  cause for the dominant pattern, label that cause and note the
  second pattern. If it points to two causes, choose **Review**.
- **A fix that changed two things at once:** note it. The case is
  weaker evidence for either class — say so in `disagreement_notes`.

### 3.2 Confidence

Use the `confidence` column (0–1, your own judgement, not a model
score):
- **0.9–1.0:** direct evidence (retest, rollback, reproduced in
  simulation, tool fault logged).
- **0.7–0.89:** strong correlation + clean checks on the other classes.
- **0.5–0.69:** suggestive, but one family is thin — consider Review.
- **Below 0.5:** choose **Review**. Do not label on a hunch.

Low-confidence labels are still useful — they teach the model where
humans are unsure — but only if the confidence is honest.

---

## 4. Worked examples — EXAMPLE / SYNTHETIC, not real cases

These are illustrations only. Lot IDs, dates, and numbers are invented.

**EXAMPLE 1 — Test (SYNTHETIC).** Lot EX-EXAMPLE-1, Edge-Loc pattern,
loss starts the day program Rev-2 is released, only Site-B fails,
same wafers pass on Site-A, rollback to Rev-1 clears it, PCM and
design evidence clean. **Label: Test, confidence 0.95.** Evidence:
"site-correlated + program-revision-correlated + retest passes +
rollback clears".

**EXAMPLE 2 — Technology (SYNTHETIC).** Lot EX-EXAMPLE-2, Edge-Ring
pattern, loss tracks one chamber, FDC shows a tool fault in the same
window, PCM shifts on the same lots, test program unchanged, no
design signal. **Label: Technology, confidence 0.9.** Evidence:
"pattern + tool-fault signal + PCM shift, test/design clean".

**EXAMPLE 3 — Review (SYNTHETIC).** Lot EX-EXAMPLE-3, scattered
Random pattern, a new program revision AND a recipe change happened
on the same day, no retest done, no pre-silicon triage. **Label:
Review, confidence 0.4.** Evidence: "conflicting changes, retest
missing". Disagreement notes: "cannot separate test vs process —
needs retest + tool history".

---

## 5. How to fill the sheet

File: `labelling_sheet_template.csv` — 100 blank rows, EXC-001 to
EXC-100.

| Column | What to put in it |
|---|---|
| `case_id` | EXC-001 … EXC-100 (pre-filled) |
| `lot` | Lot ID, or a group of lots with the same signature. Leave blank if the lot must not be named in a shared copy — use the case_id instead. |
| `pattern` | Wafer-map pattern: Center, Donut, Edge-Loc, Edge Ring, Loc, Near Full, None, Random, Scratch — or "mixed: …" |
| `evidence` | One line per evidence family, with the result: e.g. "Test: site-B only, Rev-2, retest passes. Process: PCM clean, no tool fault. Design: no erratum, no triage hit." |
| `label` | Test / Product / Technology / Review — exactly one |
| `confidence` | 0–1, see §3.2 |
| `reviewer` | Your name / initials |
| `disagreement_notes` | Anything a second reviewer might disagree with, mixed evidence, missing evidence, or why you chose Review |

**Do not** invent a label to fill a row. A blank row is better than a
guessed label. **Do not** copy a label from a previous similar case
without re-checking its evidence.

## 6. What happens after labelling

The 100 labelled cases go to the agreement step
(`agreement_method.md`): a second yield engineer labels the same 100
cases independently, blind to your labels. Agreement is measured, cases
where you disagree are adjudicated together, and the final labelled
set — with its agreement number — becomes the training / evaluation
set for the Test / Product / Technology classifier. The agreement
number is the ceiling for any model claim: see `agreement_method.md`
§4.
