# Formula 1 Top 10 Race Finish Predictor

**Rutgers University | CS 439: Introduction to Data Science | Fall 2026**

**Team:** Veer Patel and Mohammad Abuawad

## Project Overview

This project explores whether historical Formula 1 race results can help predict which drivers will finish in the top 10 of a Grand Prix.

Instead of predicting the exact finishing order, our goal is to identify the ten drivers most likely to finish in the points-paying positions. We study how recent driver performance, constructor (team) performance, and past results at the same circuit contribute to these predictions.

Our main research question is: **Does circuit history improve top-10 predictions after accounting for recent driver and constructor performance?**

## Dataset

We use Formula 1 race results from 2019 through 2025, combining two sources:

- **Kaggle Formula 1 World Championship dataset:** Historical results from 2019–2024.
- **Jolpica-F1 API:** Race results for the 2025 season.

The combined dataset contains **3,038 driver-race observations across 152 Grands Prix**.

Each observation represents one driver's entry in a race. Our target is whether that driver finished in the top 10.

## Machine Learning Approach

We compare two classification models:

- Random Forest
- Logistic Regression

Each model is trained on races from **2019–2022** and evaluated on unseen races from **2023–2025**.

We test three groups of features:

1. Recent driver performance
2. Recent driver and constructor performance
3. Recent driver, constructor, and circuit performance

All features are calculated using results from earlier races to avoid using future information.

For each test race, the models rank drivers by their predicted probability of finishing in the top 10 and select the ten highest-ranked drivers.

## Results

We evaluate performance by counting how many of the ten predicted drivers actually finished in the top 10.

| Method | Average Correct Picks |
|---|---:|
| Logistic Regression (all features) | **7.529 / 10** |
| Random Forest (all features) | 7.371 / 10 |
| Previous-race baseline | 6.900 / 10 |
| Previous-circuit baseline | 6.551 / 10 |

The previous-circuit baseline covers 69 test races, while the other methods cover 70.

Logistic Regression achieved the highest overall score. Circuit history provided a small improvement over the driver-and-constructor feature combination, although adding constructor performance alone did not improve results.

## Project Files

| File | Description |
|---|---|
| `prepare_data.py` | Loads, combines, and cleans race data |
| `predict.py` | Builds features, trains models, and evaluates predictions |
| `plots.py` | Makes four plots in `results/`: team top 10 rate, drivers with no circuit history, driver consistency, and model performance by season |
| `requirements.txt` | Python dependencies |

## How to run the project?

From the project folder:

```sh
python3 -m pip install -r requirements.txt
python3 prepare_data.py
python3 predict.py
python3 plots.py
```

`predict.py` uses the included `data/race_results.csv`. It prints the scores and an example race. The PNG graphs are in `results/`, and the four result CSVs are in `results/report/`.

`plots.py` saves four PNGs in `results/`: `team_top10_rate.png`, `no_circuit_history.png`, `driver_consistency.png`, and `season_performance.png`. Run it after `predict.py`, because one plot reads `results/report/season_summary.csv`. It does not retrain any models.

To rebuild the cleaned CSV, download the Kaggle ZIP, save it as `data/kaggle-f1.zip`, and run `python3 prepare_data.py` with internet access. This combines Kaggle results with the Jolpica-F1 API results. You can skip this step if you just want to run the predictor.

## Tools and Technologies

Python, Pandas, NumPy, scikit-learn, Matplotlib, and Git.

## Data Sources

- [Formula 1 World Championship dataset by Rohan Rao (Kaggle)](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020)
- [Jolpica-F1 API](https://github.com/jolpica/jolpica-f1)

We used Kaggle and Jolpica data to make this CSV. It’s shared under CC BY-NC-SA 4.0 per Jolpica’s terms. 
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)  
[Jolpica's terms](https://github.com/jolpica/jolpica-f1/blob/main/TERMS.md).
