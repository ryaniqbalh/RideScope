"""Regression checks for the Group 08 demo. Run from dashboard via unittest."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import demand as d
from pipeline import BASE_FEATURES


class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = d.history()
        cls.model = d.read_model()

    def test_history(self):
        h = self.data
        self.assertEqual((len(h), h.cnt.sum(), h.period.nunique()), (17379, 3292679, 24))
        self.assertEqual(h.dteday.nunique() * 24 - len(h), 165)
        self.assertEqual(d.subset(h, 2011).cnt.sum(), 1243103)
        self.assertEqual(d.subset(h, 2012).cnt.sum(), 2049576)
        self.assertEqual(d.subset(h, 2012, 9).cnt.sum(), 218573)
        self.assertEqual(d.subset(h, 2011, 1, 1).cnt.sum(), 38189)
        self.assertTrue(d.subset(h, 2011, 1, 3).empty)
        self.assertEqual(d.SEASONS[1], "Winter")

    def test_hourly(self):
        self.assertFalse({"casual", "registered", "cnt", "instant", "dteday"} & set(BASE_FEATURES))
        ref = d.scenario_rows(2, 1, 1, 0.55)
        y = d.predict(self.model, ref)
        self.assertEqual(len(y), 24)
        np.testing.assert_allclose(y[[3, 8, 17]], [16.92773, 648.43122, 659.41855], atol=0.001)
        self.assertFalse(np.array_equal(y, d.predict(self.model, d.scenario_rows(2, 1, 3, 0.55))))
        for s in d.SEASONS:
            for w in (0, 1):
                for cond in (1, 2, 3):
                    rows = d.scenario_rows(s, w, cond, 0.02, wind=0, humidity=0.9)
                    y = d.predict(self.model, rows)
                    self.assertTrue(np.isfinite(y).all() and min(y) >= 0)
        with self.assertRaises(ValueError):
            d.scenario_rows(1, 1, 1, 0.45, weekday=0)

    def test_all_heldout_predictions(self):
        test = d.test_results(self.data)
        self.assertEqual(len(test), 3488)
        self.assertEqual(str(test.dteday.min().date()), "2012-08-07")
        y = d.predict(self.model, test[BASE_FEATURES])
        np.testing.assert_allclose(y, test.predicted, atol=1e-8)
        scores = d.measure(test.cnt, y)
        self.assertEqual(
            [round(scores[k], n) for k, n in [("MAE", 2), ("RMSE", 2), ("R2", 4)]],
            [48.91, 72.64, 0.8915],
        )
        pk = test[test.Period == "Commuting peak"]
        self.assertEqual(round(d.measure(pk.cnt, pk.predicted)["MAE"], 2), 91.38)

    def test_projection(self):
        f, p = d.projections(), d.projections(True)
        np.testing.assert_array_equal(f.Month, pd.date_range("2013-01", periods=6, freq="MS"))
        np.testing.assert_array_equal(f.active.round(), [125359, 136145, 171213, 183415, 202070, 202323])
        np.testing.assert_array_equal(p.active.round(), [137895, 149759, 188335, 201757, 222277, 222555])
        np.testing.assert_array_equal(f.lower.round(), [101655, 102622, 130156, 136007, 149066, 144260])
        np.testing.assert_array_equal(f.upper.round(), [149063, 169667, 212270, 230824, 255074, 260386])
        for key in ["active", "lower", "upper"]:
            np.testing.assert_allclose(p[key], 1.1 * f[key])
        h = self.data.groupby("period").cnt.sum()
        np.testing.assert_array_equal(f.Seasonal_Naive, h.iloc[12:18])
        self.assertEqual((round(f.active.sum()), round(p.active.sum())), (1020525, 1122578))
        v = d.validation()
        np.testing.assert_array_equal(v.Observed, h.iloc[-6:])
        for kind, expected in [
            ("Seasonal_Naive", [65575.0, 68056.1, 34.82]),
            ("Holt_Winters", [21444.6, 29513.0, 14.6]),
        ]:
            m = d.measure(v.Observed, v[kind])
            self.assertEqual(
                [round(m[k], i) for k, i in [("MAE", 1), ("RMSE", 1), ("MAPE", 2)]], expected
            )


class ViewTest(unittest.TestCase):
    def setUp(self):
        self.a = AppTest.from_file(str(d.ROOT / "app.py"), default_timeout=30).run()

    def check(self, *labels):
        self.assertFalse(self.a.exception or self.a.error or self.a.warning)
        texts = " ".join(t.proto.body for t in self.a.get("html"))
        texts += " ".join(t.value for t in self.a.caption)
        for term in labels:
            self.assertTrue(term in texts, term)

    def page(self, value):
        self.a.radio(key="nav").set_value(value).run()

    def test_filters(self):
        a = self.a
        self.check("3,292,679", "17:00")
        a.selectbox(key="ov_year").set_value(2012).run()
        self.check("2,049,576")
        a.selectbox(key="ov_month").set_value(9).run()
        self.check("218,573")
        a.selectbox(key="ov_season").set_value(1).run()
        self.assertTrue(a.info)
        a.button[0].click().run()
        self.check("3,292,679")
        a.selectbox(key="ov_day").set_value(0).run()
        self.assertEqual(a.selectbox(key="ov_day").value, 0)

    def test_path(self):
        a = self.a
        a.selectbox(key="ov_year").set_value(2011).run()
        self.page("Prediction")
        self.check("648", "0.8915", "72.64")
        a.button(key="save_button").click().run()
        self.check("Pinned conditions")
        a.selectbox(key="pr_weather").set_value(3).run()
        self.check("Pinned conditions", "Clear / partly cloudy")
        a.selectbox(key="pr_season").set_value(1).run()
        self.assertEqual(a.selectbox(key="pr_month").value, 3)
        a.selectbox(key="pr_day").set_value("Weekend").run()
        self.assertIn(a.selectbox(key="pr_weekday").value, [0, 6])
        a.slider(key="pr_hour").set_value(17).run()
        self.check("17:00")
        self.page("Projection")
        self.check("1,020,525", "14.60%", "125,359")
        a.radio(key="scenario").set_value("+10% demand").run()
        a.toggle(key="fc_naive").set_value(True).run()
        a.toggle(key="fc_focus").set_value(True).run()
        self.check("1,122,578", "102,053", "137,895")
        self.page("Overview")
        self.check("1,243,103")
        self.page("Prediction")
        self.check("Pinned conditions", "17:00")
        a.button[1].click().run()
        self.check("648")
        self.page("Projection")
        self.check("1,122,578")
        a.radio(key="scenario").set_value("Baseline").run()
        self.check("1,020,525")


if __name__ == "__main__":
    unittest.main()
