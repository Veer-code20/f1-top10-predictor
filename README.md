# F1 Top-10 Predictor

CS 439 project by Mohammad Abuawad and Veer Patel. Can recent driver results, constructor form, and circuit history predict a race's top ten?

## Run it

Save the [Kaggle ZIP](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020) as `data/kaggle-f1.zip`. It is already in the local working copy. From the project folder:

```sh
python3 -m pip install -r requirements.txt
python3 prepare_data.py
python3 predict.py
python3 -m unittest
```

`prepare_data.py` combines Kaggle with [Jolpica's 2025 results](https://api.jolpi.ca/ergast/f1/2025/results/). `predict.py` prints the scores and saves the results, season breakdown, and plots in `results/`. Git ignores local data and results.

## What we're comparing

Random Forest and Logistic Regression train on 2019–2022 and predict 2023–2025. Each model gets ten picks per race. We compare the average number of correct picks against the previous race's top ten and the previous top ten at the same circuit.

The professor suggested accounting for the car and sparse track history. We compare driver form alone, driver plus constructor, and all three with circuit history. Constructor form uses the driver's current team's last five race appearances. The circuit rate blends the driver's prior finishes at that track with three starts at their overall prior rate. Both features use results from earlier races. Constructor IDs follow the source, so a new ID starts a new history.

See [REPORT_NOTES.md](REPORT_NOTES.md) for experiment results and report notes.

## Use PostgreSQL

The script reads the CSV by default. To run from PostgreSQL, create a local database named `f1`, then run these commands from the project folder after preparing the data:

```sh
export F1_DATABASE_URL=postgresql://localhost/f1
psql "$F1_DATABASE_URL" -X -v ON_ERROR_STOP=1 -f postgres.sql
python3 predict.py
```

Set the connection string for your local installation. PostgreSQL needs the `psql` command available in your terminal.
