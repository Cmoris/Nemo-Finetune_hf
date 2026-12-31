"""Offline tests: WER aggregation, bucket boundaries, JSON and metadata alignment."""

import argparse
import json
from tests.paths import TemporaryDirectory
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import jiwer
import numpy as np

from analyze_bad_cases import (
    AnalysisDataset, bucket_index, parse_args, parse_bins, score_sample,
    summarize, write_reports,
)


def sample(reference, prediction, index=0, duration=2, unit="words", threshold=0.5):
    metadata = dict(sample_index=index, duration=duration,
                    audio={"path": "sample.wav", "start_time": 1, "end_time": 3},
                    manifest_duration=duration, raw_label=reference)
    return score_sample(metadata, prediction, reference, unit, threshold)


class AnalysisTests(unittest.TestCase):
    def test_known_edit_counts(self):
        row = sample("one two three", "one four three five")
        self.assertEqual((row["substitutions"], row["deletions"], row["insertions"]), (1, 0, 1))
        self.assertAlmostEqual(row["wer"], 2 / 3)
        self.assertTrue(row["is_bad_case"])
        self.assertEqual(sample("a b c", "a")["deletions"], 2)
        self.assertEqual(sample("a", "a b c")["wer"], 2)

    def test_corpus_wer_is_not_sample_average(self):
        rows = [sample("a", "x"), sample("a b c d e f g h i", "a b c d e f g h i")]
        stats = summarize(rows)
        self.assertAlmostEqual(stats["wer"], 0.1)
        self.assertAlmostEqual(stats["mean_sample_wer"], 0.5)
        self.assertAlmostEqual(stats["wer"], jiwer.wer(
            [row["decoded_labels"] for row in rows], [row["decoded_preds"] for row in rows]))

    def test_empty_reference_and_empty_bucket(self):
        row = sample("", "a b")
        self.assertIsNone(row["wer"])
        self.assertEqual(row["insertions"], 2)
        self.assertTrue(row["is_bad_case"])
        self.assertFalse(sample("", "")["is_bad_case"])
        self.assertEqual(summarize([row, sample("a", "a")])["wer"], 2)
        self.assertIsNone(summarize([])["wer"])
        self.assertEqual(summarize([])["count"], 0)

    def test_words_chars_and_bad_case_threshold(self):
        row = sample("你好 世界", "你好", unit="chars", threshold=0.5)
        self.assertEqual((row["label_words"], row["label_chars"], row["label_length"]), (2, 4, 4))
        self.assertEqual(row["wer"], 0.5)
        self.assertTrue(row["is_bad_case"])
        self.assertFalse(sample("a b", "a", threshold=0.6)["is_bad_case"])
        self.assertFalse(sample("a", "a", threshold=0)["is_bad_case"])

    def test_bins_boundaries_and_validation(self):
        edges = parse_bins("0, 2,5")
        self.assertEqual([bucket_index(x, edges) for x in [0, 1.99, 2, 4.99, 5, 999]],
                         [0, 0, 1, 1, 2, 2])
        for invalid in ["", "1,2", "0,0", "0,-1", "0,inf", "0,nan", "0,a"]:
            with self.subTest(invalid=invalid), self.assertRaises(argparse.ArgumentTypeError):
                parse_bins(invalid)
        for invalid in [-1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                bucket_index(invalid, edges)

    def test_six_json_reports_and_cross_buckets(self):
        rows = [sample("a b", "a", index=0, duration=2),
                sample("a", "x y", index=1, duration=6),
                sample("a b", "a b", index=2, duration=1)]
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=directory, duration_bins=[0, 2, 5],
                                   label_length_bins=[0, 2, 5], label_length_unit="words")
            write_reports(rows, args)
            reports = {p.name: json.loads(p.read_text(encoding="utf8")) for p in Path(directory).glob("*.json")}
            self.assertEqual(len(reports), 6)
            self.assertEqual(reports["all_samples.json"], rows)
            self.assertEqual([row["sample_index"] for row in reports["bad_cases.json"]], [1, 0])
            self.assertEqual([row["count"] for row in reports["duration_stats.json"]], [1, 1, 1])
            self.assertEqual([row["count"] for row in reports["label_length_stats.json"]], [1, 2, 0])
            self.assertEqual(sum(row["count"] for row in reports["duration_label_stats.json"]), 3)
            self.assertEqual(reports["duration_label_stats.json"][4]["count"], 1)
            self.assertIsNone(reports["duration_stats.json"][-1]["max_exclusive"])
            self.assertAlmostEqual(reports["summary.json"]["wer"], 3 / 5)
            write_reports(rows[:1], args)
            self.assertEqual(len(json.loads((Path(directory) / "all_samples.json").read_text())), 1)

    def test_cli_accepts_evaluation_style_flags(self):
        with patch("sys.argv", ["analyze_bad_cases.py", "--language", "None", "--lora_enable", "False",
                                "--duration_bins", "0,3,9", "--label_length_unit", "chars"]):
            args = parse_args()
        self.assertIsNone(args.language)
        self.assertFalse(args.lora_enable)
        self.assertEqual(args.duration_bins, [0, 3, 9])
        self.assertEqual(args.label_length_unit, "chars")

    def make_dataset(self):
        base = SimpleNamespace(data_list=[{"audio": {"path": "slice.wav"}, "duration": 1.0}],
                               sample_rate=16000, language="en", _get_list_data=Mock())
        return AnalysisDataset(base)

    def test_actual_duration_and_manifest_metadata(self):
        ds = SimpleNamespace(data_list=[{"audio": {"path":"clip.wav"}, "duration": 3.5}],
                             _get_list_data=Mock(return_value=(np.zeros(32000), 16000, "Hello", "en")),
                             language="en", sample_rate=16000)
        item = AnalysisDataset(ds)[0]
        self.assertEqual(item["metadata"]["duration"], 2)
        self.assertEqual(item["metadata"]["manifest_duration"], 3.5)
        self.assertEqual(item["metadata"]["raw_label"], "Hello")

    def test_read_failure_never_replaces_sample(self):
        dataset = self.make_dataset()
        dataset.dataset._get_list_data.side_effect = OSError("missing audio")
        with self.assertRaisesRegex(RuntimeError, "index=0"):
            dataset[0]
        dataset.dataset._get_list_data.assert_called_once_with(0)


if __name__ == "__main__":
    unittest.main()
