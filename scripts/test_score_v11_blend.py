import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from score_v11_blend import DOMAINS, blend_scores, main, parse_skk


class BlendTest(unittest.TestCase):
    def test_domains_and_sets_each_get_equal_weight(self):
        domains = [Fraction(1, 2), Fraction(3, 4), Fraction(3, 4), 1, 1, 1]
        dev, blend = blend_scores(domains, [1, 1, Fraction(1, 2), Fraction(1, 2)])
        self.assertEqual(dev, Fraction(5, 6))
        self.assertEqual(blend, Fraction(23, 30))

    def test_skk_recovers_exact_hits(self):
        output = (
            "ALL n=81 Oracle=100.00%  Top1=91.36% (in-Oracle 91.36%)\n"
            "Latency (1-thread): mean=41.0 us | p50=30.1 us | p95=80.0 us | p99=123.4 us"
        )
        self.assertEqual(parse_skk(output), (Fraction(74, 81), {"p50_us": 30.1, "p99_us": 123.4}))

    def test_dot_examples_dir_launches_absolute_binary_path(self):
        args = ["score_v11_blend.py", "--model", "model.szsk", "--examples-dir", "."]
        with (
            patch("sys.argv", args),
            patch("score_v11_blend.split_dev", return_value=dict.fromkeys(DOMAINS, ["{}"])),
            patch("score_v11_blend.subprocess.check_output", side_effect=RuntimeError("launched")) as run,
            self.assertRaisesRegex(RuntimeError, "launched"),
        ):
            main()
        self.assertEqual(run.call_args.args[0][0], Path.cwd() / "bench_skk")
