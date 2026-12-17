"""Local checks for the data contract, the model and the app."""

import socket
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from . import offline

offline.install()

import pandas as pd

from . import study
from .prepare import rebuild


def pair():
    shared = dict(game_id="test", date="2025-01-01", league="TCL", patch="15.01",
                  gamelength=901, killsat15=0, deathsat15=0)
    return pd.DataFrame([
        dict(shared, side="Red", result=True, goldat10=10230, goldat15=20200,
             golddiffat10=230, golddiffat15=-500, xpdiffat15=45, csdiffat15=-20),
        dict(shared, side="Blue", result=False, goldat10=10000, goldat15=20700,
             golddiffat10=-230, golddiffat15=500, xpdiffat15=-45, csdiffat15=20),
    ])


class Contract(unittest.TestCase):
    def test_offline(self):
        with self.assertRaisesRegex(PermissionError, "getaddrinfo"):
            socket.getaddrinfo("example.invalid", 443)
        with socket.socket() as tcp, socket.socket(type=socket.SOCK_DGRAM) as udp:
            with self.assertRaisesRegex(PermissionError, "connect"):
                tcp.connect(("127.0.0.1", 1))
            with self.assertRaisesRegex(PermissionError, "sendto"):
                udp.sendto(b"test", ("192.0.2.1", 1))

    def test_trailing_team(self):
        for rows in (pair(), pair().iloc[::-1]):
            game = rebuild(rows)
            self.assertEqual(len(game), 1)
            row = game.iloc[0]
            self.assertEqual((row.side, row.gold_deficit_15, row.gold_swing_10_15,
                              row.xp_diff_15, row.cs_diff_15, row.kills_15,
                              row.deaths_15, row[study.TARGET]),
                             ("Red", 500, -730, 45, -20, 0, 0, 1))

    def test_blue_loss(self):
        teams = pair()
        teams[["goldat15", "golddiffat15"]] = [[20700, 500], [20200, -500]]
        game = rebuild(teams).iloc[0]
        self.assertEqual((game.side, game[study.TARGET], game.gold_swing_10_15), ("Blue", 0, -270))

    def test_missing_duration(self):
        with self.assertRaises(ValueError):
            rebuild(pair().assign(gamelength=None))

    def test_missing_snapshot(self):
        game = pair()
        game["goldat10"] = game["golddiffat10"] = 0
        self.assertTrue(rebuild(game).empty)
        game.loc[0, "goldat10"] = 1
        game.loc[:, "golddiffat10"] = [1, -1]
        self.assertTrue(rebuild(game).empty)

    def test_tied_gold(self):
        game = pair()
        game["goldat15"] = 20200
        game["golddiffat15"] = 0
        self.assertTrue(rebuild(game).empty)

    def test_duration(self):
        for seconds in (899, 900, 901):
            self.assertEqual(len(rebuild(pair().assign(gamelength=seconds))), int(seconds > 900))

    def test_conflicts(self):
        game = pair()
        for damaged in [pd.concat([game, game]), game.assign(result=True),
                        game.assign(golddiffat15=5), game.assign(csdiffat15=2)]:
            with self.assertRaises(ValueError):
                rebuild(damaged)

    def test_input_math(self):
        row = study.scenario("Red", 500, 230, 45, -20, 0, 0)
        pd.testing.assert_frame_equal(row, rebuild(pair())[study.FEATURES], check_dtype=False)
        self.assertEqual(study.scenario("Blue", 1, -4, 0, 0, 1, 0).gold_swing_10_15.item(), 3)

    def test_invalid_input(self):
        for side, gap, kills, deaths in [("Green", 1, 1, 1), ("Red", 0, 0, 0),
                                         ("Red", -1, 0, 0), ("Blue", 1, -1, 0),
                                         ("Blue", 1, 0, -1)]:
            with self.assertRaises(ValueError):
                study.scenario(side, gap, 0, 0, 0, kills, deaths)

    def test_non_integer(self):
        for index, value in [(1, float("nan")), (3, None), (5, 2.5), (6, True)]:
            fields = ["Blue", 1, 0, 0, 0, 1, 0]
            fields[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                study.scenario(*fields)

    def test_invalid_labels(self):
        for actual, predicted in [([0, 1], [0, 2]), ([0, 2], [0, 1]), ([], [])]:
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                study.evaluate(actual, predicted)

    def test_band_edges(self):
        games = pd.DataFrame({"gold_deficit_15": [1, 500, 501, 5000, 5001],
                              study.TARGET: [1, 0, 0, 1, 1]})
        stats = study.band_stats(games)
        self.assertEqual(list(stats["size"]), [2, 1, 1, 1])
        self.assertEqual(list(stats["mean"]), [0.5, 0, 1, 1])

    def test_metrics(self):
        scores = study.evaluate([1, 1, 1, 0, 0], [1, 0, 0, 1, 0])
        self.assertEqual(scores["Accuracy"], 2 / 5)
        self.assertEqual(scores["Error"], 3 / 5)
        self.assertEqual(scores["Recall"], 1 / 3)
        self.assertEqual(scores["Precision"], 1 / 2)
        self.assertEqual(scores["Missed"], 2)
        self.assertEqual(scores["False alarms"], 1)
        self.assertEqual(study.evaluate([0, 1], [0, 0])["Precision"], 0)

    def test_season_boundary(self):
        frame = pd.DataFrame({"date": pd.to_datetime(["2026-01-01", "2025-12-31"])})
        train, test = study.split(frame)
        self.assertEqual(list(train.index), [1])
        self.assertEqual(list(test.index), [0])

    def test_duplicate_game(self):
        row = rebuild(pair())
        with TemporaryDirectory() as directory:
            file = Path(directory) / "games.csv"
            pd.concat([row, row]).to_csv(file, index=False)
            with self.assertRaises(ValueError):
                study.load_games(file)


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.games = study.load_games()
        cls.train, cls.test = study.split(cls.games)
        cls.model = study.fit(cls.train)

    def test_cohort(self):
        self.assertEqual((len(self.train), len(self.test)), (9235, 9789))
        self.assertEqual((self.train[study.TARGET].sum(), self.test[study.TARGET].sum()),
                         (2504, 2498))
        self.assertFalse(set(self.train.game_id) & set(self.test.game_id))
        self.assertLess(self.train.date.max(), self.test.date.min())

    def test_holdout_isolation(self):
        modified = self.games.copy()
        modified.loc[self.test.index, "xp_diff_15"] = 999999
        modified.loc[self.test.index, study.TARGET] = 0
        modified.loc[self.test.index, "side"] = "Unseen"
        again = study.fit(study.split(modified)[0])
        pd.testing.assert_series_equal(study.importance(again), study.importance(self.model))
        self.assertEqual(list(again.feature_names_in_), study.FEATURES)
        self.assertEqual(list(again[0].named_transformers_["side"].categories_[0]), sorted(study.SIDES))
        self.assertTrue(study.importance(again).is_monotonic_decreasing)

    def test_validation_splits(self):
        quarter = self.train.date.dt.quarter.eq(4)
        scores = study.validation_scores(self.train)
        self.assertEqual(scores["Games"].tolist(), [quarter.sum()] * 3)
        self.assertEqual(scores["Wins"].tolist(), [218, 218, 200])
        self.assertEqual(scores["Caught"].tolist(), [29, 147, 144])
        self.assertEqual(scores["False alarms"].tolist(), [26, 201, 179])
        self.assertTrue((scores["Accuracy"] + scores["Error"] == 1).all())
        with self.assertRaisesRegex(ValueError, "training season"):
            study.validation_scores(self.games)

    def test_manual_prediction(self):
        for game in ["LOLTMNT04_109365", "LOLTMNT04_130103"]:
            sample = self.train[self.train.game_id == game]
            r = sample.iloc[0]
            form = study.scenario(r.side, r.gold_deficit_15, -r.gold_deficit_15-r.gold_swing_10_15,
                                  r.xp_diff_15, r.cs_diff_15, r.kills_15, r.deaths_15)
            outcome, score = study.predict(self.model, form)
            self.assertEqual(outcome, self.model.predict(sample[study.FEATURES])[0])
            self.assertAlmostEqual(score, self.model.predict_proba(sample[study.FEATURES])[0, 1])

    def test_baseline(self):
        actual = self.test[study.TARGET]
        baseline = study.evaluate(actual, [0] * len(actual))
        scores = study.evaluate(actual, self.model.predict(self.test[study.FEATURES]))
        self.assertGreater(scores["Balanced accuracy"], baseline["Balanced accuracy"])
        self.assertGreater(scores["Recall"], 0.5)
        self.assertGreater(scores["Precision"], actual.mean())
        print("Holdout:", scores)
