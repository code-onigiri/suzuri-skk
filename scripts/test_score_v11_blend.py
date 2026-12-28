import unittest
from fractions import Fraction

from score_v11_blend import blend_scores, parse_skk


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
