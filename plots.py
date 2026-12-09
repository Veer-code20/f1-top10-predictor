import matplotlib.pyplot as plt
import pandas as pd
from predict import ROOT, make_features, read_races

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


races=read_races().sort_values(["season","round","driver_id"])

team=races.groupby("constructor_id")["top10"].agg(["mean", "size"])
team=team[team["size"]>=100].sort_values("mean")
team["mean"].plot.barh(figsize=(8,6),xlabel="Finishing top 10",title="Top 10 rate by team(2019-2025)")
plt.tight_layout()
plt.savefig(RESULTS / "team_top10_rate.png", dpi=160)
plt.close()




features, _=make_features(races)
test = features[features["season"]>=2023]
no_history = 1 - test.groupby("season")["has_circuit_history"].mean()
no_history.plot.bar(rot=0, ylim=(0,1),xlabel="Season",ylabel="No circuit history",title="Drivers with no earlier start")
plt.tight_layout()
plt.savefig(RESULTS / "no_circuit_history.png", dpi=160)
plt.close()

print(team["mean"].round(2))
print(no_history.round(2))



started =races[races["started"]]
drivers =pd.DataFrame({"starts": started.groupby("driver_id").size(),"top10_rate": started.groupby("driver_id")["top10"].mean() * 100,"avg_finish": started.dropna(subset=["position"]).groupby("driver_id")["position"].mean(),})
drivers =drivers[drivers["starts"]>=20]
drivers.plot.scatter(x="avg_finish", y="top10_rate", figsize=(8, 6),xlabel="Avg finishing position",ylabel="Top 10 finish rate",title="Driver consistency and their top 10 rate")
plt.tight_layout()
plt.savefig(RESULTS / "driver_consistency.png", dpi=160)
plt.close()



summary = pd.read_csv(RESULTS / "report" / "season_summary.csv")
keep = ["Logistic Regression: driver + constructor + circuit","Random Forest: driver + constructor + circuit", "Previous race"]
summary = summary[summary["method"].isin(keep)]
summary["method"] = summary["method"].str.split(":").str[0]
summary.pivot(index="season", columns="method", values="avg_correct").plot.bar(rot=0, ylim=(0, 10), figsize=(8, 5), xlabel="Season",ylabel="Average correct top 10 picks out of 10", title="Model performance by season")
plt.legend(title="")
plt.tight_layout()
plt.savefig(RESULTS / "season_performance.png", dpi=160)
plt.close()
print("Saved four plots in", RESULTS)
