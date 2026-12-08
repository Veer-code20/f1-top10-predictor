from collections import defaultdict
from pathlib import Path
from random import choice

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
    path = ROOT / "data" / "race_results.csv"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run python3 prepare_data.py first.")
    return pd.read_csv(path)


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
            driver_starts = driver_history[driver.driver_id]
            recent_starts = driver_starts[-HISTORY_WINDOW:]
            circuit_starts = circuit_history[driver.driver_id, circuit]
            recent_finish, recent_top10, recent_dnf = history_stats(recent_starts)
            track_finish, _, _ = history_stats(circuit_starts)
            driver_top10_rate = NO_HISTORY_RATE
            if driver_starts:
                driver_top10_rate = sum(top10 for _, top10, _ in driver_starts) / len(driver_starts)

            # Give the driver's overall rate the weight of three circuit starts.
            circuit_top10_finishes = sum(top10 for _, top10, _ in circuit_starts)
            prior_top10_finishes = CIRCUIT_PRIOR_STARTS * driver_top10_rate
            smoothed_circuit_rate = (circuit_top10_finishes + prior_top10_finishes) / (
                len(circuit_starts) + CIRCUIT_PRIOR_STARTS
            )

            # Use the driver's current team's history, even after a team change.
            recent_team_races = constructor_history[driver.constructor_id][-HISTORY_WINDOW:]
            team_top10_rate = NO_HISTORY_RATE
            if recent_team_races:
                team_top10_finishes = sum(hits for hits, _ in recent_team_races)
                team_starts = sum(starts for _, starts in recent_team_races)
                team_top10_rate = team_top10_finishes / team_starts
            features.append({
                "season": season, "round": round_number, "driver_id": driver.driver_id,
                "driver_name": driver.driver_name, "top10": driver.top10,
                "recent_finish": recent_finish, "recent_top10_rate": recent_top10,
                "recent_dnf_rate": recent_dnf, "recent_starts": len(recent_starts),
                "constructor_top10_rate": team_top10_rate,
                "circuit_finish": track_finish, "circuit_top10_rate": smoothed_circuit_rate,
                "circuit_starts": len(circuit_starts), "has_circuit_history": int(bool(circuit_starts)),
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


def train_models(train, test, feature_sets):
    test = test.copy()
    y_train = train["top10"]
    forest_columns = []
    logistic_columns = []
    for feature_name, columns in feature_sets.items():
        X_train = train[columns]
        X_test = test[columns]

        forest = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestClassifier(n_estimators=200, random_state=439),
        )
        forest.fit(X_train, y_train)
        forest_name = f"Random Forest: {feature_name}"
        test[forest_name] = forest.predict_proba(X_test)[:, 1]

        logistic = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        )
        logistic.fit(X_train, y_train)
        logistic_name = f"Logistic Regression: {feature_name}"
        test[logistic_name] = logistic.predict_proba(X_test)[:, 1]

        forest_columns.append(forest_name)
        logistic_columns.append(logistic_name)

    return test, forest_columns + logistic_columns


def score_races(test, model_columns, baseline_picks):
    scores, picks = [], []
    for (season, round_number), race in test.groupby(["season", "round"]):
        actual = set(race.loc[race["top10"], "driver_id"])
        predictions = baseline_picks[season, round_number].copy()
        for name in model_columns:
            ranked = race.sort_values([name, "driver_id"], ascending=[False, True]).head(10)
            assert len(ranked) == 10, f"{season} round {round_number}: fewer than 10 drivers."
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

    return pd.DataFrame(scores), pd.DataFrame(picks)


def main():
    races = read_races().sort_values(["season", "round", "driver_id"])
    features, baseline_picks = make_features(races)
    recent_columns = ["recent_finish", "recent_top10_rate", "recent_dnf_rate", "recent_starts"]
    constructor_columns = recent_columns + ["constructor_top10_rate"]
    full_columns = constructor_columns + [
        "circuit_finish", "circuit_top10_rate", "circuit_starts", "has_circuit_history"
    ]
    train = features[features["season"].between(2019, 2022)]
    test = features[features["season"].between(2023, 2025)]

    train_count = train.groupby(["season", "round"]).ngroups
    test_count = test.groupby(["season", "round"]).ngroups
    assert train_count == 82, f"Expected 82 training races (2019–2022), found {train_count}."
    assert test_count == 70, f"Expected 70 test races (2023–2025), found {test_count}."
    assert train["season"].max() < test["season"].min(), "Training and test seasons overlap."

    feature_sets = {
        "driver only": recent_columns,
        "driver + constructor": constructor_columns,
        "driver + constructor + circuit": full_columns,
    }
    test, model_columns = train_models(train, test, feature_sets)
    scores, picks = score_races(test, model_columns, baseline_picks)

    summary = scores.groupby("method").agg(
        avg_correct=("correct", "mean"), races=("correct", "size"), avg_picks=("picks", "mean")
    )
    wide = scores.pivot(index=["season", "round"], columns="method", values="correct")
    # Compare methods on the same 69 races. The circuit baseline has no pick
    # for one race because that circuit had no earlier race in the dataset.
    common = wide.dropna()
    summary["avg_correct_common_races"] = common.mean()
    results_dir = ROOT / "results"
    report_dir = results_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(report_dir / "race_scores.csv", index=False)
    picks.to_csv(report_dir / "picks.csv", index=False)
    summary.to_csv(report_dir / "summary.csv")
    by_season = scores.groupby(["season", "method"]).agg(
        avg_correct=("correct", "mean"), races=("correct", "size"), avg_picks=("picks", "mean")
    )
    by_season["avg_correct_common_races"] = common.groupby(level="season").mean().stack()
    by_season.to_csv(report_dir / "season_summary.csv")
    full_forest = "Random Forest: driver + constructor + circuit"
    full_logistic = "Logistic Regression: driver + constructor + circuit"
    main_scores = summary.loc[[full_forest, full_logistic, "Previous race"], "avg_correct"]
    main_scores.index = ["Random Forest", "Logistic Regression", "Previous race"]
    ax = main_scores.iloc[::-1].plot.barh(
        xlim=(0, 10), color=["#777777", "#3274a1", "#3274a1"],
        xlabel="Average correct picks out of 10", title=f"Top-10 picks across {len(wide)} test races",
    )
    ax.bar_label(ax.containers[0], fmt="%.2f", padding=4)
    ax.figure.tight_layout()
    ax.figure.savefig(results_dir / "comparison.png", dpi=160)

    feature_scores = pd.DataFrame({
        model: [summary.loc[f"{model}: {features_used}", "avg_correct"]
                for features_used in feature_sets]
        for model in ["Random Forest", "Logistic Regression"]
    }, index=["Driver only", "Add team form", "Add circuit history"])
    ax = feature_scores.plot.bar(
        rot=0, ylim=(0, 10), figsize=(8, 4),
        ylabel="Average correct picks out of 10", title="What changed when we added more history?",
    )
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.figure.tight_layout()
    ax.figure.savefig(results_dir / "feature_comparison.png", dpi=160)

    plt.close("all")

    print(f"\nHow many drivers did the models get right? ({len(wide)} races)\n")
    print("Each model picks 10 drivers. We count who finished in the top 10,")
    print("in any order, then average the correct picks across all races.\n")
    for method, score in main_scores.items():
        label = "Pick last race's top ten" if method == "Previous race" else method
        print(f"  {label}: {score:.2f} out of 10")
    print("\nThe last-race picks only include drivers who entered the next race.")

    # Pick a test race at random for the example, regardless of its score.
    season, round_number = choice(list(wide.index))
    example = test[(test["season"] == season) & (test["round"] == round_number)]
    actual = races[(races["season"] == season) & (races["round"] == round_number)]
    actual = actual[actual["top10"]].sort_values("position")
    predicted = example.sort_values([full_logistic, "driver_id"],
                                    ascending=[False, True]).head(10)
    hits = set(predicted["driver_id"]) & set(actual["driver_id"])
    print(f'\nExample: {season} {actual["race_name"].iloc[0]} (Logistic Regression)')
    print(f'  {"Predicted picks by confidence":<34} Actual finish')
    for guess, finish in zip(predicted.itertuples(), actual.itertuples()):
        mark = "*" if guess.driver_id in hits else " "
        print(f"  {mark} {guess.driver_name:<32} P{int(finish.position):<2} {finish.driver_name}")
    print(f"  {len(hits)} / 10 correct. A star marks a correct pick.")

    print("\nDid more information help?\n")
    print("Driver results only > add team results > add results from the same track:")
    for model in feature_scores:
        driver, team, circuit = feature_scores[model]
        print(f"  {model}: {driver:.2f} > {team:.2f} > {circuit:.2f}")
    print()
    if (feature_scores.iloc[1] < feature_scores.iloc[0]).all():
        print("Team results lowered both scores.")
    if (feature_scores.iloc[2] > feature_scores.iloc[1]).all():
        print("Adding track results helped both models.")

    print(f"\nPresentation graphs: {results_dir / 'comparison.png'}")
    print(f"                     {results_dir / 'feature_comparison.png'}")

    print("Detailed scores and picks: results/report/")


if __name__ == "__main__":
    main()
