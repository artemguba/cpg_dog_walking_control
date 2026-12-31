"""Small synthetic grids for testing the INTELS'27 simulation summaries."""

import csv
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from intels00.maps import cp_lower, policies, write_maps


def row(h, g, k=256, u=0, n=256, name="ring"):
    result = dict(topology=name, h_ms=h, g_ms=g, n=n)
    for metric in ("cpg", "gait", "joint"):
        result[metric + "_pass"] = k
        result[metric + "_unknown"] = u
    return result


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class PolicyTests(unittest.TestCase):
    def test_downsets_are_relative_to_the_supplied_grid(self):
        grid = {(1, 1), (1, 2), (2, 2), (1, 4), (2, 4), (4, 4)}
        passed = {(1, 1), (1, 2), (2, 4)}
        d, c = policies(grid, passed)
        self.assertEqual(c, {(1, 1), (1, 2)})
        self.assertEqual(d, grid - {(4, 4)})
        self.assertEqual(policies(grid, set()), (set(), set()))
        self.assertEqual(policies(grid, grid), (grid, grid))
        with self.assertRaises(ValueError):
            policies(grid, {(9, 9)})

    def test_incomparable_maxima_do_not_fill_their_bounding_box(self):
        grid = {(1, 2), (1, 4), (2, 2), (2, 4)}
        passed = grid - {(2, 4)}
        self.assertEqual(policies(grid, passed), (passed, passed))

    def test_holes_in_an_irregular_grid(self):
        grid = {(h, g) for h in range(9) for g in range(10) if g >= h - 1}
        closure = {(h, g) for h, g in grid if h <= 7 and g <= 6}
        passed = closure - {(5, 5), (6, 5), (6, 6)}
        d, c = policies(grid, passed)
        self.assertEqual((len(grid), len(passed), len(d), len(c)), (62, 32, 35, 30))
        self.assertEqual(d, closure)
        self.assertEqual(passed - c, {(5, 6), (7, 6)})


class MapTests(unittest.TestCase):
    def test_exact_binomial_limits(self):
        self.assertEqual(cp_lower(0, 5, 0.05), 0)
        self.assertAlmostEqual(cp_lower(1, 2, 0.05), 1 - 0.95**0.5)
        self.assertAlmostEqual(cp_lower(256, 256, 0.05 / 1772), (0.05 / 1772)**(1/256))
        self.assertLess(cp_lower(255, 256, 0.05 / 1772), 0.95)
        self.assertGreater(cp_lower(250, 256, 0.05), 0.95)
        self.assertLess(cp_lower(249, 256, 0.05), 0.95)
        with self.assertRaises(ValueError):
            cp_lower(7, 5, 0.05)

    def test_metric_scope_missing_outcomes_and_rendering(self):
        rows = [row(1, 1, 0, 256), row(1, 2, 243, 1), row(2, 2),
                row(1, 1, 19, 1, 20, "cycle & chain")]
        rows[1].update(gait_pass=242, gait_unknown=1)
        rows[1].update(joint_pass=242, joint_unknown=1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            write_maps(rows, path)
            cells = read(path / "map_cells.csv")
            summaries = read(path / "map_summary.csv")
            self.assertEqual((len(cells), len(summaries)), (24, 12))
            self.assertTrue(all(float(c["alpha_per_cell"]) == 0.05 / 4 for c in cells))
            self.assertTrue(all("simulation_only" in c["scope"] for c in cells))

            def series(metric, criterion, name="ring"):
                return [c for c in cells if (c["metric"], c["criterion"], c["topology"])
                        == (metric, criterion, name)]

            a, b, c = series("cpg", "empirical")
            self.assertEqual([x["status"] for x in (a, b, c)], ["unresolved", "unresolved", "accepted"])
            self.assertEqual((a["unknown"], a["failed"], a["extra"]), ("256", "0", "1"))
            self.assertAlmostEqual(float(b["observed"]), 243/256)
            self.assertEqual(b["failed"], "12")
            self.assertEqual(c["lost"], "1")
            self.assertEqual(series("joint", "empirical")[1]["status"], "below_target")
            self.assertEqual(series("gait", "empirical")[1]["status"], "below_target")
            self.assertEqual(series("cpg", "cp")[2]["status"], "accepted")
            self.assertEqual(series("cpg", "empirical", "cycle & chain")[0]["status"], "accepted")
            tiny = series("cpg", "cp", "cycle & chain")[0]
            self.assertEqual((tiny["status"], tiny["cp_feasible"]), ("insufficient_evidence", "0"))
            summaries = {(s["metric"], s["criterion"], s["topology"]): s for s in summaries}
            stats = summaries["cpg", "empirical", "ring"]
            self.assertEqual((stats["accepted"], stats["D"], stats["C"]), ("1", "3", "0"))
            self.assertEqual(stats["extra_unresolved"], "2")
            self.assertAlmostEqual(float(stats["extra_fraction"]), 2 / 3)
            self.assertEqual(float(stats["lost_fraction"]), 1.0)
            empty = summaries["gait", "cp", "cycle & chain"]
            self.assertEqual((empty["extra_fraction"], empty["lost_fraction"]), ("", ""))
            svg = "".join(ElementTree.parse(path / "maps.svg").getroot().itertext())
            for phrase in ("physical robot", "cycle & chain", "unknown 256", "Insufficient CP"):
                self.assertIn(phrase, svg)

    def test_invalid_inputs(self):
        for rows in ([], [row(1, 1), row(1, 1)], [row(1, 1, 0, 0, 0)], [row(1, 1, 255, 2)],
                     [row(1, 1, -1)], [row(1, float("nan"))], [row(1, 1, 0.5)]):
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as temp, self.assertRaises(ValueError):
                write_maps(rows, Path(temp))


if __name__ == "__main__":
    unittest.main()
