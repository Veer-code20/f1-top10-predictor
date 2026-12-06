# CS 439 experiment notes

Final report due December 9, 2026 at 11:59 PM. Target: 6–8 single-spaced pages. These are working notes. Write the report in your own words and cite the tools and sources used, as required by the course guide.

## Data and setup

- Verified 152 Grands Prix and 3,038 driver-race rows. Training has 82 races and 1,640 rows (2019–2022). Testing has 70 races and 1,398 rows (2023–2025).
- The Kaggle download contained all 24 rounds of 2024. Jolpica supplied 24 races and 479 results from 2025. Compared driver and circuit IDs for the overlapping 2024 results and found matching ID sets.
- Lapped finishers count as finishers. Both sources record ten positive labels in each included race after normalization. Sprint results are excluded.
- Features are calculated before the current race enters history. The models and preprocessing stay fixed after 2022. Earlier test race results may inform later test race features.
- Database check: loaded the same 3,038 rows twice through psycopg2 into a temporary PGlite PostgreSQL instance. The notebook produced an identical summary from the database and CSV. A native PostgreSQL server could not start in this session.
- Verification: changed the first 2023 race's result fields and confirmed its own features and baselines stayed the same while the following race's features changed.

## Initial experiment results (December 2, 2026)

Metric: mean correct top-10 picks per race. Shared races are the 69 test races where all five methods made a prediction.

| Method | Races scored | Avg. picks | Mean correct | Mean correct on shared races |
|---|---:|---:|---:|---:|
| Random Forest + circuit | 70 | 10.000 | 7.100 | 7.116 |
| Random Forest recent only | 70 | 10.000 | 7.271 | 7.275 |
| Logistic Regression | 70 | 10.000 | 7.543 | 7.522 |
| Previous race | 70 | 9.900 | 6.900 | 6.899 |
| Previous circuit | 69 | 9.275 | 6.551 | 6.551 |

- In this run, the main Random Forest beat both historical baselines on shared races. Logistic Regression had the highest score. Adding circuit history to the same Random Forest reduced mean overlap by 0.171 picks over the 70 test races.
- Of 700 picks by the full Random Forest, 90 were drivers without recorded prior starts at that circuit (43.3% correct), and 610 had recorded circuit history (75.1% correct). This is a comparison among chosen drivers and can reflect experience and differences in driver mix.
- The historical baselines can pick fewer than ten when prior finishers are absent from the current roster. The prior-circuit baseline cannot score a circuit with no prior event in the dataset. Report the number of races and the pick counts alongside overlap.
- The roster in each results file is an approximation to the official pre-race entry list. Team changes and car pace can affect outcomes. Sparse early history and this particular seven-season window limit how broadly the findings apply. No uncertainty interval or claim of statistical significance is included in this initial run.

## Follow-up after professor feedback

The professor suggested accounting for the car and driver moves, smoothing sparse circuit history, and checking whether performance changes across seasons. The tests below extend the initial experiment. They retain the two baseline methods, the 2019–2022 training period, and the 2023–2025 holdout. The 2022 regulation change occurred in the last training season.

Each model was fit with the same settings across three feature sets. Constructor form comes from the current constructor's last five race appearances. Circuit smoothing adds three assumed starts at the driver's overall prior rate. Constructor IDs follow the sources, so a new ID starts a new history. Both features only use completed earlier races.

| Model feature set | All 70 races | 2023 | 2024 | 2025 |
|---|---:|---:|---:|---:|
| Random Forest: driver only | 7.271 | 7.364 | 7.542 | 6.917 |
| Random Forest: driver + constructor | 7.157 | 7.409 | 7.333 | 6.750 |
| Random Forest: driver + constructor + circuit | 7.371 | 7.500 | 7.625 | 7.000 |
| Logistic Regression: driver only | 7.514 | 7.727 | 7.875 | 6.958 |
| Logistic Regression: driver + constructor | 7.457 | 7.727 | 7.833 | 6.833 |
| Logistic Regression: driver + constructor + circuit | 7.529 | 7.727 | 7.958 | 6.917 |

Compared with driver plus constructor, adding smoothed circuit history raised mean overlap by 0.214 for Random Forest and 0.071 for Logistic Regression. Constructor form alone lowered the pooled mean for both families. The full models scored lower in 2025 than in 2023 or 2024. These differences are descriptive and do not isolate the effect of the regulation change. Baseline scores and season-specific shared-race comparisons are in `results/season_summary.csv`.

Checked that the overlapping 2024 results agreed on constructor IDs, that Hamilton's form uses Ferrari's previous results after his move, and that changing outcomes in one race leaves its own and earlier feature rows unchanged while changing later constructor form.

## Proposal decisions to record

- The proposal estimated about 170 races and 3,500 rows. The counts above are the verified totals.
- Recent performance uses up to five previous starts. Circuit history uses the available starts at that circuit within 2019–2025. Missing rates and averages are imputed from training data, with missing indicators.
- The same-circuit baseline uses the most recent race at that circuit in the dataset, which may be older than one season. The first held race at an unseen circuit is excluded from that baseline.
- The final deliverables should include results and limitations, plus any later protocol changes. Avoid tuning against the 2023–2025 results and then describing that same run as untouched.

## Report checklist and contributions

- Cover the problem and its relevance, related work, dataset collection and storage, feature construction, chronological experimental setup, findings, limitations, and changes from the proposal.
- Use the saved plots and the generated results to support your own interpretation.
- Veer Patel: record your actual implementation, review, experiments, and writing contributions as they happen.
- Mohammad Abuawad: record actual data, database, evaluation, and writing contributions as they happen. Confirm both entries together before submitting.
- Record the tools used: Python, Pandas, NumPy, scikit-learn, Matplotlib, PostgreSQL, psql, VS Code, and OpenAI Codex for implementation assistance. Add any other sources or tools the team uses.

## Sources

- [Rohan Rao, Formula 1 World Championship (1950–2024), Kaggle](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020)
- [Jolpica-F1 documentation](https://github.com/jolpica/jolpica-f1/tree/main/docs) and [2025 results](https://api.jolpi.ca/ergast/f1/2025/results/)
- CS 439 Course Project Guidelines, edited by Prof. Gunawardena (2026).

The current version runs from the terminal with `predict.py`. It uses Matplotlib for plots and `psql` for the optional PostgreSQL run. Earlier experiments were run in Jupyter.
