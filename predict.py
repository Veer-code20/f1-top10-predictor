import os
import subprocess
from collections import defaultdict
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent


def read_races():
    url = os.getenv("F1_DATABASE_URL")
    if not url:
        return pd.read_csv(ROOT / "data" / "race_results.csv")
    query = """
        SELECT season, round, circuit_id, driver_id, driver_name,
               position, started, dnf, top10, constructor_id
        FROM f1_cs439.race_results
        JOIN f1_cs439.races USING (season, round)
        JOIN f1_cs439.drivers USING (driver_id)
    """
    result = subprocess.run(
        ["psql", "-X", "--csv", "-q", "-v", "ON_ERROR_STOP=1", url, "-c", query],
        check=True, stdout=subprocess.PIPE, text=True,
    )
    races = pd.read_csv(StringIO(result.stdout))
    for name in ["started", "dnf", "top10"]:
        races[name] = races[name].map({"t": True, "f": False})
    return races


def history_stats(history):
    # Each past start stores the finish, top-10 result, and DNF flag.
    finishes = [position for position, _, _ in history if pd.notna(position)]
    return (
        np.mean(finishes) if finishes else np.nan,
        np.mean([top10 for _, top10, _ in history]) if history else np.nan,
        np.mean([dnf for _, _, dnf in history]) if history else np.nan,
    )


HISTORY_WINDOW = 5
CIRCUIT_PRIOR_STARTS = 3
NO_HISTORY_RATE = 0.5


def make_features(results):
    driver_history = defaultdict(list)
    circuit_history = defaultdict(list)
    constructor_history = defaultdict(list)
    previous_top10 = None
    circuit_top10 = {}
    features, baseline_picks = [], {}

    for (season, round_number), race in results.groupby(["season", "round"], sort=True):
        circuit = race["circuit_id"].iloc[0]
        entrants = set(race["driver_id"])
        past_circuit = circuit_top10.get(circuit)
        baseline_picks[season, round_number] = {
            "Previous race": None if previous_top10 is None else previous_top10 & entrants,
            "Previous circuit": None if past_circuit is None else past_circuit & entrants,
        }

        for driver in race.itertuples(index=False):
            prior_starts = driver_history[driver.driver_id]
            recent = prior_starts[-HISTORY_WINDOW:]
            track = circuit_history[driver.driver_id, circuit]
            recent_finish, recent_top10, recent_dnf = history_stats(recent)
            track_finish, _, _ = history_stats(track)
            driver_prior = (sum(top10 for _, top10, _ in prior_starts) / len(prior_starts)
                            if prior_starts else NO_HISTORY_RATE)
            track_successes = sum(top10 for _, top10, _ in track)
            track_top10 = (track_successes + CIRCUIT_PRIOR_STARTS * driver_prior) / (
                len(track) + CIRCUIT_PRIOR_STARTS
            )
            team_races = constructor_history[driver.constructor_id][-HISTORY_WINDOW:]
            team_form = (sum(hits for hits, _ in team_races) /
                         sum(starts for _, starts in team_races)
                         if team_races else NO_HISTORY_RATE)
            features.append({
                "season": season, "round": round_number, "driver_id": driver.driver_id,
                "driver_name": driver.driver_name, "top10": driver.top10,
                "recent_finish": recent_finish, "recent_top10_rate": recent_top10,
                "recent_dnf_rate": recent_dnf, "recent_starts": len(recent),
                "constructor_top10_rate": team_form,
                "circuit_finish": track_finish, "circuit_top10_rate": track_top10,
                "circuit_starts": len(track), "has_circuit_history": int(bool(track)),
            })

        # Add this race's results after making everyone's features.
        for driver in race.itertuples(index=False):
            if driver.started:
                finish = driver.position if not driver.dnf else np.nan
                result = (finish, driver.top10, driver.dnf)
                driver_history[driver.driver_id].append(result)
                circuit_history[driver.driver_id, circuit].append(result)
        for constructor, team in race.loc[race["started"]].groupby("constructor_id"):
            constructor_history[constructor].append((int(team["top10"].sum()), len(team)))
        previous_top10 = set(race.loc[race["top10"], "driver_id"])
        circuit_top10[circuit] = previous_top10

    return pd.DataFrame(features), baseline_picks


def forest():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         RandomForestClassifier(n_estimators=200, random_state=439))


def logistic():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler(), LogisticRegression(max_iter=1000))


def main():
    races = read_races().sort_values(["season", "round", "driver_id"])
    features, baseline_picks = make_features(races)
    recent_columns = ["recent_finish", "recent_top10_rate", "recent_dnf_rate", "recent_starts"]
    constructor_columns = recent_columns + ["constructor_top10_rate"]
    full_columns = constructor_columns + [
        "circuit_finish", "circuit_top10_rate", "circuit_starts", "has_circuit_history"
    ]
    train = features[features["season"].between(2019, 2022)]
    test = features[features["season"].between(2023, 2025)].copy()

    feature_sets = {
        "driver only": recent_columns,
        "driver + constructor": constructor_columns,
        "driver + constructor + circuit": full_columns,
    }
    experiments = {}
    for model_name, build_model in [("Random Forest", forest), ("Logistic Regression", logistic)]:
        for feature_name, columns in feature_sets.items():
            experiments[f"{model_name}: {feature_name}"] = (build_model(), columns)

    full_forest = "Random Forest: driver + constructor + circuit"
    for name, (model, columns) in experiments.items():
        model.fit(train[columns], train["top10"])
        test[name] = model.predict_proba(test[columns])[:, 1]

    assert train["season"].max() < test["season"].min()
    assert train.groupby(["season", "round"]).ngroups == 82
    assert test.groupby(["season", "round"]).ngroups == 70

    scores, picks = [], []
    for (season, round_number), race in test.groupby(["season", "round"]):
        actual = set(race.loc[race["top10"], "driver_id"])
        predictions = baseline_picks[season, round_number].copy()
        for name in experiments:
            ranked = race.sort_values([name, "driver_id"], ascending=[False, True]).head(10)
            assert len(ranked) == 10
            predictions[name] = set(ranked["driver_id"])
        for name, predicted in predictions.items():
            if predicted is None:
                continue
            scores.append({"season": season, "round": round_number, "method": name,
                           "correct": len(actual & predicted), "picks": len(predicted)})
            for driver in race.itertuples(index=False):
                if driver.driver_id in predicted:
                    picks.append({"season": season, "round": round_number, "method": name,
                                  "driver": driver.driver_name, "correct": driver.top10})

    scores = pd.DataFrame(scores)
    summary = scores.groupby("method").agg(
        avg_correct=("correct", "mean"), races=("correct", "size"), avg_picks=("picks", "mean")
    )
    wide = scores.pivot(index=["season", "round"], columns="method", values="correct")
    common = wide.dropna()
    summary["avg_correct_common_races"] = common.mean()
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    scores.to_csv(results_dir / "race_scores.csv", index=False)
    pd.DataFrame(picks).to_csv(results_dir / "picks.csv", index=False)
    summary.to_csv(results_dir / "summary.csv")
    by_season = scores.groupby(["season", "method"]).agg(
        avg_correct=("correct", "mean"), races=("correct", "size"), avg_picks=("picks", "mean")
    )
    by_season["avg_correct_common_races"] = common.groupby(level="season").mean().stack()
    by_season.to_csv(results_dir / "season_summary.csv")
    print(f"All methods available in {len(common)} of {len(wide)} races.")
    for model_name in ["Random Forest", "Logistic Regression"]:
        gain = (wide[f"{model_name}: driver + constructor + circuit"]
                - wide[f"{model_name}: driver + constructor"])
        print(f"{model_name} circuit difference: {gain.mean():+.3f} picks per race")
    print()
    print(summary[["avg_correct", "races"]].round(3).to_string())
    print()
    print(by_season["avg_correct"].unstack("season").round(3).to_string())


    ax = summary["avg_correct_common_races"].sort_values().plot.barh(
        figsize=(11, 5),
        xlim=(0, 10), xlabel="Average correct picks", title="Comparison on shared test races")
    ax.figure.tight_layout()
    ax.figure.savefig(results_dir / "comparison.png", dpi=160)

    ax = wide.reset_index(drop=True)[[name for name in experiments if name.startswith("Random Forest")]].plot(
        ylim=(0, 10), xlabel="Test race in chronological order", ylabel="Correct picks",
        title="Model overlap by race")
    ax.figure.tight_layout()
    ax.figure.savefig(results_dir / "race_overlap.png", dpi=160)

    model = experiments[full_forest][0]
    importance = pd.Series(model[-1].feature_importances_,
                           index=model[0].get_feature_names_out(full_columns))
    ax = importance.sort_values().plot.barh(title="Random Forest feature importance")
    ax.figure.tight_layout()
    ax.figure.savefig(results_dir / "feature_importance.png", dpi=160)



    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    positions = races.loc[races["started"] & ~races["dnf"], "position"].dropna()
    axes[0].hist(positions, bins=np.arange(0.5, positions.max() + 1.5))
    axes[0].set(title="Finishing positions", xlabel="Position", ylabel="Count")
    driver_rates = (races.groupby("driver_name")["top10"]
                    .agg(["size", "mean"]).query("size >= 20").nlargest(10, "mean"))
    driver_rates["mean"].sort_values().plot.barh(ax=axes[1], title="Top-10 rate (20+ entries)")
    fig.tight_layout()
    fig.savefig(results_dir / "race_data.png", dpi=160)

    ax = features.groupby("season")["has_circuit_history"].mean().plot.bar(
        ylim=(0, 1), ylabel="Share with prior circuit starts", title="Circuit history by season")
    ax.figure.tight_layout()
    ax.figure.savefig(results_dir / "circuit_history.png", dpi=160)
    plt.close("all")


if __name__ == "__main__":
    main()
