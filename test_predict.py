import unittest

import pandas as pd

from predict import make_features


class FeatureTest(unittest.TestCase):
    def test_team_change_and_race_timing(self):
        def result(round_number, driver, team, top10):
            return {"season": 2024, "round": round_number, "circuit_id": "track",
                    "driver_id": driver, "driver_name": driver, "constructor_id": team,
                    "position": 5 if top10 else 15, "started": True,
                    "dnf": False, "top10": top10}

        races = pd.DataFrame([
            result(1, "a", "red", True),
            result(1, "b", "blue", False),
            result(2, "a", "blue", True),
            result(3, "a", "blue", False),
        ])
        features, _ = make_features(races)
        moved = features[features["round"] == 2].iloc[0]
        self.assertEqual(moved["constructor_top10_rate"], 0.0)
        self.assertEqual(moved["recent_top10_rate"], 1.0)
        self.assertEqual(moved["circuit_top10_rate"], 1.0)

        races.loc[races["round"] == 2, "top10"] = False
        changed, _ = make_features(races)
        pd.testing.assert_frame_equal(features.iloc[:3].drop(columns="top10"),
                                      changed.iloc[:3].drop(columns="top10"))
        self.assertEqual(features.iloc[-1]["constructor_top10_rate"], 0.5)
        self.assertEqual(changed.iloc[-1]["constructor_top10_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
