"""Exercise the same Streamlit entry point used in deployment."""

import unittest
from pathlib import Path

from . import offline

offline.install()

from streamlit.testing.v1 import AppTest

from . import study as s


class Application(unittest.TestCase):
    def test_walkthrough(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app.py"),
                                default_timeout=40).run()

        def visible_html():
            return " ".join(node.proto.body for node in app.html)

        def visit(name):
            app.session_state["section"] = name
            app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)

        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 6)
        self.assertIn("19,024", visible_html())
        self.assertIn("5,002", visible_html())
        self.assertIn("46.9%", visible_html())
        self.assertIn("1.7%", visible_html())
        self.assertEqual(len(app.dataframe), 3)
        app.toggle[0].set_value(True).run()
        self.assertTrue(any("Misa Esports came back" in item.value for item in app.markdown))
        visit("Charts")
        self.assertEqual(len(app.subheader), 2)
        self.assertTrue(any("38.25%" in item.value for item in app.markdown))
        visit("Preparation")
        encoded = app.dataframe[1].value
        self.assertEqual(encoded.iloc[:, 1].tolist(), (encoded.iloc[:, 0] == "Red").astype(int).tolist())
        visit("Importance")
        ranks = app.dataframe[0].value
        self.assertEqual(len(ranks), len(s.FEATURES))
        shares = ranks.Share.str.rstrip("%").astype(float)
        self.assertTrue(shares.is_monotonic_decreasing)
        self.assertAlmostEqual(shares.sum(), 100, delta=0.05)
        visit("Model")
        train, test = s.split(s.load_games())
        model = s.fit(train)
        scores = s.evaluate(test[s.TARGET], model.predict(test[s.FEATURES]))
        metrics = {key: f"{scores[key]:.2%}" for key in ("Accuracy", "Error")}
        for name, text in metrics.items():
            self.assertIn(text, visible_html())
            self.assertEqual(app.dataframe[0].value[name].iloc[0], text)
        visit("Predict")
        self.assertEqual([m.value for m in app.metric], list(metrics.values()))
        for name, game_id in [("Misa Esports", "LOLTMNT04_109365"),
                              ("Papara SuperMassive", "LOLTMNT04_130103")]:
            app.radio[0].set_value(name).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            row = train[train.game_id == game_id]
            win, score = s.predict(model, row)
            self.assertIn(f"{score:.1%}", visible_html())
            self.assertIn("Comeback win" if win else "Loss", visible_html())
            self.assertIn(name, app.info[0].value)
        app.number_input[0].set_value(-2200).run()
        self.assertNotIn("Comeback score", visible_html())
        app.button[0].click().run()
        self.assertIn("Comeback score", visible_html())
        self.assertFalse(app.info)
        self.assertFalse(app.exception)
