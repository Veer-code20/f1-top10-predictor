BEGIN;

CREATE SCHEMA IF NOT EXISTS f1_cs439;
SET LOCAL search_path TO f1_cs439;
CREATE TABLE IF NOT EXISTS drivers (
    driver_id TEXT PRIMARY KEY,
    driver_name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS circuits (
    circuit_id TEXT PRIMARY KEY,
    circuit_name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS races (
    season INTEGER,
    round INTEGER,
    race_date DATE NOT NULL,
    race_name TEXT NOT NULL,
    circuit_id TEXT NOT NULL REFERENCES circuits,
    PRIMARY KEY (season, round)
);
CREATE TABLE IF NOT EXISTS race_results (
    season INTEGER,
    round INTEGER,
    driver_id TEXT REFERENCES drivers,
    position INTEGER,
    status TEXT NOT NULL,
    started BOOLEAN NOT NULL,
    dnf BOOLEAN NOT NULL,
    top10 BOOLEAN NOT NULL,
    source TEXT NOT NULL,
    constructor_id TEXT NOT NULL,
    PRIMARY KEY (season, round, driver_id),
    FOREIGN KEY (season, round) REFERENCES races
);
-- Older project databases were loaded before constructor IDs were collected.
ALTER TABLE race_results ADD COLUMN IF NOT EXISTS constructor_id TEXT;
CREATE TEMP TABLE imported (
    season INTEGER, round INTEGER, race_date DATE, race_name TEXT, circuit_id TEXT,
    circuit_name TEXT, driver_id TEXT, driver_name TEXT, position INTEGER,
    status TEXT, started BOOLEAN, dnf BOOLEAN, top10 BOOLEAN, source TEXT,
    constructor_id TEXT
) ON COMMIT DROP;

\copy imported FROM 'data/race_results.csv' WITH (FORMAT CSV, HEADER)

INSERT INTO drivers
SELECT DISTINCT ON (driver_id) driver_id, driver_name
FROM imported ORDER BY driver_id, season DESC, round DESC
ON CONFLICT (driver_id) DO UPDATE SET driver_name = EXCLUDED.driver_name;

INSERT INTO circuits
SELECT DISTINCT ON (circuit_id) circuit_id, circuit_name
FROM imported ORDER BY circuit_id, season DESC, round DESC
ON CONFLICT (circuit_id) DO UPDATE SET circuit_name = EXCLUDED.circuit_name;

INSERT INTO races
SELECT DISTINCT season, round, race_date, race_name, circuit_id FROM imported
ON CONFLICT (season, round) DO UPDATE
SET race_date = EXCLUDED.race_date, race_name = EXCLUDED.race_name,
    circuit_id = EXCLUDED.circuit_id;

INSERT INTO race_results
    (season, round, driver_id, position, status, started, dnf, top10, source, constructor_id)
SELECT season, round, driver_id, position, status, started, dnf, top10, source, constructor_id
FROM imported
ON CONFLICT (season, round, driver_id) DO UPDATE
SET position = EXCLUDED.position, status = EXCLUDED.status,
    started = EXCLUDED.started, dnf = EXCLUDED.dnf,
    top10 = EXCLUDED.top10, source = EXCLUDED.source,
    constructor_id = EXCLUDED.constructor_id;
ALTER TABLE race_results ALTER COLUMN constructor_id SET NOT NULL;

COMMIT;
