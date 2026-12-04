# hiring-research

Measurement pipeline for the paper "Junior in Title, Senior in Practice": what share of
junior software advertisements asks the candidate for a responsibility ordinarily expected of
more senior staff, in 2019 (Monster USA), 2024 and 2026 (LinkedIn).

## Layout
- `notebooks/` numbered, independently runnable in Colab; each ends with the standard commit cell
  - `00_setup` repository files, the June 2026 subsets and labels put in place, CPU checks
  - `01_subset_2024` the 2024 junior software pool rebuilt from the public LinkedIn postings dataset with the written rule
  - `02_rate` every advertisement rated twice by the language-model rater through the API (cached, tie-broken)
  - `03_labels` blind hand-labelling sheet and the agreement statistics once it is filled in
  - `04_results` template-corrected shares, trend, Table II and Fig. 2
- `src/` shared modules: `ads` (ids, text shown to the rater), `subsets` (selection rules), `rater` (prompt, API calls, cache),
  `validation` (labelling sheet, agreement), `dedup_inference` (template clusters, cluster bootstrap, clustered trend), `results`
- `reports/` committed result tables and JSON; ratings are keyed by advertisement id and title, never by advertisement text
- `figures/` paper figures at 600 dpi
- `tests/` CPU tests (`python -m pytest -q tests`); no network, no paid calls
- `data/` raw downloads, subsets with text, caches and the labelling sheet (gitignored)

## Rater
`src/rater.py` holds the fixed prompt (the six-part rubric of Table I), the model id, and the cache. Every API
call is logged with the model string the API served, token counts and the raw one-word answer. Sampling
parameters cannot be set on the current API models, so every advertisement is rated twice and a third pass
breaks ties; the pass-to-pass agreement is reported.

## Subset rule
`src/subsets.py` is the written selection rule: software-development title, no non-software role sharing the
vocabulary, junior status from a title cue or from the platform's experience-level field, and never a title
that carries an explicit senior cue. The 2024 pool is rebuilt from the raw dataset with this rule; the 2019 and
2026 subsets are the June 2026 files filtered by the same rule.

## License
MIT

## Full-text measurement (notebook 06, the paper's final numbers)
- `reports/ratings_<model>_fulltext.csv`, `rating_summary_fulltext.json`: every advertisement of the notebook 02 sample re-rated on the whole text (up to 8,000 characters) with prompt version `rubric-v3-full`; an advertisement with no parseable answer is excluded (`excluded_fulltext.csv`).
- `reports/title_exclusion_v2.json`, `pool_sizes_fulltext.csv`: title exclusion rule 2 (non-software roles found in the audit) and the recomputed stratum sizes.
- `reports/window_comparison.json`: opening-window versus full-text shares on the same advertisements.
- `reports/validation_fulltext_*.json`, `validation_fulltext_labels.csv`, `validation_fulltext_fresh_heldout_2024.csv`: agreement with full-text labels on the development set, the earlier held-out set and a fresh held-out set drawn before the run.
- `reports/table2_fulltext.csv`, `results_fulltext.json`, `figures/fig2_prevalence_fulltext.png`: the paper's Table II and Fig. 2.
- `reports/validation_*_opening.*`, `ablation_rubric_v1.json`: the opening-window held-out record and the no-rules ablation, kept for the paper's ablation table.

## Hand-reading samples (notebook 08)
- `reports/validation_platform_2026_key.csv`: 150 of the 489 rated platform-level 2026 advertisements (seed 29, excluding the fresh sample), read by hand under `labelling/PROTOCOL.md`; texts in `Hiring_Research/labelling/platform_2026_texts.csv`.
- `reports/validation_platform_2024_key.csv`: 150 of the 487 rated platform-level 2024 advertisements (seed 23). `reports/validation_monster_2019_key.csv`: all 46 rated Monster 2019 advertisements.
- Together with `validation_junior_2026_key.csv` (150 junior-titled 2026, seed 19), `validation_fresh_2026_key.csv` (40, seed 17) and the 137 junior-titled 2024 advertisements, these are the hand-read sets behind the paper's Table II (notebook 09).

## The hand-read Table II (notebook 09, the paper's final numbers)
- `labelling/PROTOCOL.md`: the reading protocol (six responsibilities, exclusions, flags). `reports/handread_labels.csv`: every hand label (set, fid, ad_id, year, route, title, label, items, flags, evidence).
- `reports/handread_composition.csv`: what each stratum contains (internships, training programmes, short notes, leaks, borderline readings).
- `reports/table2_handread.csv`, `results_handread.json`, `figures/fig2_prevalence_handread.png`: Table II and Fig. 2 on the hand labels, strict and inclusive, template-corrected intervals, year figures weighted by pool size.
- `reports/validation_handread.json`, `validation_handread_by_kind.csv`, `handread_vs_rater.csv`: the full-text rater against the hand labels per stratum and per kind of posting (recall, precision, the gap in points).
- `reports/handread_vs_earlier_labels.json`: the protocol labels against the earlier development labels on the advertisements both cover.
