import matplotlib.pyplot as plt

from predict import make_features, read_races

races=read_races().sort_values(["season","round","driver_id"])

team=races.groupby("constructor_id")["top10"].agg(["mean", "size"])
team=team[team["size"]>=100].sort_values("mean")
team["mean"].plot.barh(figsize=(8,6),xlabel="Finishing top 10",title="Top 10 rate by team(2019-2025)")
plt.tight_layout()
plt.savefig("team_top10_rate.png", dpi=160)
plt.close()

features, _=make_features(races)
test = features[features["season"]>=2023]
no_history = 1 - test.groupby("season")["has_circuit_history"].mean()
no_history.plot.bar(rot=0, ylim=(0,1),xlabel="Season",ylabel="No circuit history",title="Drivers with no earlier start")
plt.tight_layout()
plt.savefig("no_circuit_history.png", dpi=160)
plt.close()

print(team["mean"].round(2))
print(no_history.round(2))