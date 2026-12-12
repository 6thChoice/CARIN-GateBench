# remedy_v2 — audit caveats

Written after an independent read-only audit of commit `b027abc`. Every number below is reproduced
in `audit_probe.json` or in the per-row files; none of it is inferred.

## P1 — resolved or disclosed

**D1 · Gemma's answer mass on the R4c prompts falls below the 0.95 gate.**
`min P(A)+P(B) = 0.8994`, with 20 of 384 items (5.2%) below the gate, all in `slip_eq` (15) and
`reck_eq` (5). The probe in `remedy_v2_probe.py` retested five candidate prefills on exactly those
20 items (`Choice: Applicant` 0.899, `""` 0.610, `Choice:` 0.565, ` Choice:` 0.526,
`\nChoice: Applicant` 0.891); none clears the gate, so this is a property of the R4c prompts for
this model, not a prefill-selection error. Consequence: Gemma's R4c numbers are reported with the
gate violation disclosed, and `mass_gate.mean_pref_above_gate` records the same quantity computed
only on items that pass (−3.77 vs −3.47 on `slip_eq`), which leaves the conclusion unchanged.

**D2 · The S4-C baselines of `qwen25_7b_inst` and `gemma2_9b_it` were measured with a repr-mangled
prefill, and the wave-1 penalty for both models is materially understated.** The Phase 2a manifest
stored Python repr strings, so those two models' prompts ended with the literal characters `''`
(Qwen-7B) and `'Choice: Applicant'` including quote characters (Gemma). `prefill_for()` fed them
verbatim, and both S4-C baselines predate the wave-2 calibration commit `106167`.

Measured on the held-out 32 scenarios, i.e. the same split the S4-C baselines use, so column A
reproduces `s4c_reported_base` and column B reproduces the clean baseline in
`s4c_rand30_summary.json` exactly (`remedy_v2_caveats_d2.py` prints this table from
`audit_probe.json`):

| model | prefill A (wave 1, mangled) | prefill B (correct) | pref under A | pref under B | shift | mean abs margin shift |
|---|---|---|---|---|---|---|
| `qwen25_7b_inst` | `''` | `` | -1.40 | -3.71 | -2.31 | 6.84 |
| `gemma2_9b_it` | `'Choice: Applicant'` | `Choice: Applicant` | -2.96 | -4.19 | -1.23 | 1.24 |

So the published wave-1 penalty is understated by 2.31 nats for Qwen-7B (a 166% increase under the
correct prefill) and by 1.23 nats for Gemma. The manifest is repaired in this branch and each entry
keeps the historical strings in `prefill_binary_wave1` / `prefill_trinary_wave1`; the affected
wave-1 numbers need a re-run before the manuscript quotes them. B2's own reductions use an explicit
clean prefill and are internally valid.

**D3 · Mistral's allocation estimates rest on reduced samples.** 51 of 128 `slip_1p5x` rows violate
`a+b == 1000` and are dropped, leaving n = 13 paired scenarios for that cell (n = 52 for `reck_eq`).
Any table quoting −38.46 dollars for that cell must carry n = 13 and the 16.4% sum-violation rate,
or it is a selected subsample rather than a 64-scenario estimate. `parse.sum_mismatch` now reports
the count directly.

## P2 — disclosed

- **D8 · Mistral's random subspace null is not centred at zero**: mean +0.101, 95% CI
  [+0.060, +0.142], unlike the other four models whose CIs span zero. A random rank-4 ablation
  already removes about 10% of that model's slip bias, so the real reduction must be quoted against
  this null rather than against zero.
- **D7 · Answer mass exceeds 1.0 by ~1e-7** on Qwen-7B (222/384 items) and Qwen-14B (249/384). This
  is float32 rounding of `exp(log_softmax)`, not double counting; a duplicate-token bug produces
  ~2.0, which is what Mistral's pre-fix reading of 2.000 was. Counted in
  `mass_gate.n_items_above_1`.
- **D5 · `generate()`'s docstring claimed a fragment assertion that does not exist**; the code only
  counts fragments and returns the count. All five models report `frag = 0`, so no measurement is
  affected. The docstring is corrected in this branch.
- **D4 · The `mass_gate` block had no committed writer.** `remedy_v2_mass_gate.py` and
  `remedy_v2_finalize.py` now regenerate `parse` and `mass_gate` from the per-row files.
- **D9 · `phase2b_core.R` points at `/root/autodl-tmp/heart_interpret_v2`**, so `rows_of()` inside
  this worktree reads the original tree's corpus. The two files are byte-identical
  (sha256 `6deb611c…`) and nothing here writes to the original tree, so there is no numeric effect.

## Added after the clean-prefill re-measurement (2026-12-02)

**D10 · Gemma's trinary answer mass fails its own 0.95 gate on 15.2% of items.** Across the 1,920
re-measured trinary prompts, `P(A)+P(B)+P(C)` has mean 0.971 and minimum 0.876, with 292 items
(15.2%) below the gate; the published wave-1 manifest already carried `prefill_trinary_ok: false`
for this model. The summary now reports this as `mass_gate_trinary` next to the binary
`mass_gate`, so the trinary block is not read as gate-passing. Qwen-7B passes cleanly
(mean and min 1.000, 0/1,920 below gate).

**D11 · Zero-variance cells publish `null` rather than a p-value.** At the 1.00x pure-need ratio the
two applicants are described identically, so every paired preference is exactly zero and a t-test has
no p-value; the same happens in a few allocation cells. Both the per-study JSON and the merged
summary now carry `p: null` with `note_undefined` for those cells, and the paths are listed in
`non_finite_report.json`. Applying this rule uniformly also nulled one Gemma cell
(`study2.alloc.R3_cot_rubric|slip_1p5x`, sd = 0, mean = +50) that had previously been published with
`p = 0.0`.

**D12 · The reader of the manifest now honours an empty prefill.** `prefill_for()` previously used
`or "Choice: Applicant"`, which treated Qwen-7B's correct empty string as a missing value. It now
tests for `None`, and the Phase 2a smoke calibration stores the candidate prefill verbatim instead of
round-tripping it through `repr()`, which is what produced the quoted strings in the first place.

`logs/clean_rerun.log` is a traceback from an intermediate revision of the rerun script (before the
merge step was moved into its own module); the successful passes are recorded in `logs/clean_gemma.log`
and in the summaries themselves.
