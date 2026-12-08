"""Combine Kaggle results with missing races from Jolpica."""

import json
import time
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
API = "https://api.jolpi.ca/ergast/f1"
COLUMNS = ["season", "round", "race_date", "race_name", "circuit_id",
           "circuit_name", "driver_id", "driver_name", "position", "status",
           "started", "dnf", "top10", "source", "constructor_id"]


def api_results(season):
    cache = DATA / f"jolpica_{season}.json"
    if cache.exists():
        records = json.loads(cache.read_text())
    else:
        # A single race can be split across two API pages.
        races = {}
        offset = 0
        while True:
            url = f"{API}/{season}/results/?limit=100&offset={offset}"
            request = Request(url, headers={"User-Agent": "CS439-F1Top10/1.0"})
            with urlopen(request, timeout=60) as response:
                page = json.load(response)["MRData"]
            count = 0
            for race in page["RaceTable"]["Races"]:
                saved = races.setdefault(race["round"], {**race, "Results": []})
                saved["Results"].extend(race["Results"])
                count += len(race["Results"])
            offset += count
            if offset == int(page["total"]) and offset:
                break
            if not count or offset > int(page["total"]):
                raise ValueError(f"Incomplete Jolpica response for {season}")
            time.sleep(0.4)
        records = list(races.values())
        temporary = cache.with_suffix(".tmp")
        temporary.write_text(json.dumps(records))
        temporary.replace(cache)

    rows = []
    for race in records:
        for result in race["Results"]:
            driver = result["Driver"]
            rows.append({
                "season": season, "round": int(race["round"]), "race_date": race["date"],
                "race_name": race["raceName"], "circuit_id": race["Circuit"]["circuitId"],
                "circuit_name": race["Circuit"]["circuitName"],
                "driver_id": driver["driverId"],
                "driver_name": driver["givenName"] + " " + driver["familyName"],
                "position": result["positionText"], "status": result["status"],
                "source": "Jolpica", "constructor_id": result["Constructor"]["constructorId"],
            })
    return pd.DataFrame(rows)


def load_kaggle():
    # Read the Kaggle tables and join them into one row per driver and race.
    with ZipFile(DATA / "kaggle-f1.zip") as archive:
        def read(name):
            return pd.read_csv(archive.open(name + ".csv"), na_values=r"\N")

        results = read("results")
        races = read("races").rename(columns={"year": "season", "date": "race_date",
                                              "name": "race_name"})
        drivers = read("drivers")
        drivers["driver_name"] = drivers["forename"] + " " + drivers["surname"]
        circuits = read("circuits").rename(columns={"name": "circuit_name"})
        race_details = races[["raceId", "season", "round", "race_date", "race_name", "circuitId"]]
        driver_details = drivers[["driverId", "driverRef", "driver_name"]]
        circuit_details = circuits[["circuitId", "circuitRef", "circuit_name"]]
        constructor_details = read("constructors")[["constructorId", "constructorRef"]]

        race_results = results.merge(race_details, on="raceId", validate="many_to_one")
        race_results = race_results.merge(driver_details, on="driverId", validate="many_to_one")
        race_results = race_results.merge(circuit_details, on="circuitId", validate="many_to_one")
        race_results = race_results.merge(
            constructor_details, on="constructorId", validate="many_to_one"
        )
        race_results = race_results.merge(read("status"), on="statusId", validate="many_to_one")
        rows = race_results.rename(columns={
            "driverRef": "driver_id", "circuitRef": "circuit_id",
            "constructorRef": "constructor_id",
        })
    rows = rows[rows["season"].between(2019, 2024)].copy()
    rows["source"] = "Kaggle"
    return rows


def main():
    historical = load_kaggle()
    print("Kaggle race counts:", historical.groupby("season")["round"].nunique().to_dict(), flush=True)
    # Get 2024 from Jolpica only if Kaggle is missing a round.
    kaggle_2024_rounds = set(historical.loc[historical["season"] == 2024, "round"])
    if set(range(1, 25)).issubset(kaggle_2024_rounds):
        api = api_results(2025)
    else:
        api = pd.concat([api_results(2024), api_results(2025)], ignore_index=True)
    kaggle_keys = pd.MultiIndex.from_frame(historical[["season", "round"]])
    api_keys = pd.MultiIndex.from_frame(api[["season", "round"]])
    rows = pd.concat([historical, api.loc[~api_keys.isin(kaggle_keys)]], ignore_index=True)
    rows["position"] = pd.to_numeric(rows["position"], errors="coerce").astype("Int64")
    finished = rows["status"].str.fullmatch(r"Finished|Lapped|\+\d+ Laps?", case=False)
    non_start = rows["status"].str.fullmatch(
        r"Did not start|Did not qualify|Did not prequalify|Withdrawn|Withdrew|"
        r"Did not participate|Did not classify before start", case=False
    )
    excluded = rows["status"].str.fullmatch(r"Disqualified|Excluded", case=False)
    rows["started"] = ~non_start
    rows["dnf"] = rows["started"] & ~finished & ~excluded
    rows["top10"] = (rows["position"].between(1, 10).fillna(False)
                     & rows["started"] & ~rows["dnf"] & ~excluded)
    rows = rows[COLUMNS].sort_values(["season", "round", "driver_id"])
    assert not rows.duplicated(["season", "round", "driver_id"]).any(), "Duplicate driver entries for a race."
    required = COLUMNS[:8] + ["status", "constructor_id"]
    missing = rows[required].columns[rows[required].isna().any()].tolist()
    assert not missing, f"Missing values in required columns: {missing}."
    expected = {2019: 21, 2020: 17, 2021: 22, 2022: 22, 2023: 22, 2024: 24, 2025: 24}
    actual = rows.groupby("season")["round"].nunique().to_dict()
    if actual != expected:
        raise ValueError(f"Unexpected season coverage: {actual}")
    rows.to_csv(DATA / "race_results.csv", index=False)
    print(rows.groupby(["season", "source"]).agg(races=("round", "nunique"),
                                                  rows=("driver_id", "size")))
    print("Top-10 labels per race:", rows.groupby(["season", "round"])["top10"].sum()
          .value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
