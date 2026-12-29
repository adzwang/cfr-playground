"""Check neural rank inputs against the Bazel equity executable on each Omaha variant."""

import csv
from pathlib import Path
import subprocess
import unittest

import torch

from poker.equity.rank_inputs import rank_features


EQUITY = Path(__file__).resolve().parents[2] / "bazel-bin/poker/equity"


class RankInputsTest(unittest.TestCase):
    def test_raw_and_compact_streams_agree(self):
        for n in (4, 5, 6):
            with self.subTest(cards=n):
                left = "AsKsAd5d4cKc"[:2*n]
                right = "QdJsTc9h8s6d"[:2*n]
                line = f"example Qc7s8c 100 200 1 {left} {right}\n\n"

                def run(*options):
                    text = subprocess.check_output(
                        [EQUITY, f"--game=plo{n}", "--stream", *options],
                        input=line * 2, text=True)
                    return [row for row in csv.reader(text.splitlines()) if row]

                base, raw, compact = run(), run("--rank-tables"), run("--rank-features")
                self.assertEqual(len(base), 5)
                self.assertEqual([r[:13] for r in raw], base)
                self.assertEqual([r[:13] for r in compact], base)
                ranks = torch.tensor([list(map(int, r[13:])) for r in raw[1:]])
                expected = torch.tensor([list(map(float, r[13:])) for r in compact[1:]])
                actual = rank_features(ranks.reshape(2, 2, 1176))
                torch.testing.assert_close(actual, expected.reshape(2, 2, 18))
                torch.testing.assert_close(actual[..., :9].sum(-1), torch.ones(2, 2))

    def test_padding(self):
        padding = torch.zeros((2, 1176), dtype=torch.int32)
        torch.testing.assert_close(rank_features(padding), torch.zeros(2, 18))
        with self.assertRaises(TypeError):
            rank_features(padding.half())
        with self.assertRaises(ValueError):
            rank_features(padding[:, :-1])


if __name__ == "__main__":
    unittest.main()
