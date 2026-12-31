"""Offline WER filtering tests; no model downloads or GPU required."""

import json
from pathlib import Path
from tests.paths import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from utils.data_filter import (
    filter_dataset, parse_args, prepare_record, resolve_manifests, word_error_rate,
)


class DataFilterTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audio = self.root / "audio.wav"
        sf.write(self.audio, np.zeros((16000, 2), dtype=np.float32), 8000)
        self.manifest = self.root / "input.json"
        self.output = self.root / "output.jsonl"

    def row(self, sentence="ONE TWO"):
        return {"audio": {"path": "audio.wav", "start_time": 0.5, "end_time": 1.5},
                "sentence": sentence, "duration": 1.0, "language": "en", "id": "sample"}

    def write_rows(self, rows):
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def args(self, *extra):
        return parse_args(["--input_data", str(self.manifest), "--output_data", str(self.output),
                           "--wer_threshold", "0.5", "--batch_size", "2", *extra])

    def test_wer_normalization_and_empty_reference(self):
        self.assertEqual(word_error_rate("ＨＥＬＬＯ, World!", "hello world"), 0)
        self.assertEqual(word_error_rate("one two", "one three"), 0.5)
        self.assertEqual(word_error_rate("one two", ""), 1)
        self.assertEqual(word_error_rate("", "one two"), 2)
        self.assertEqual(word_error_rate("", ""), 0)
        self.assertEqual(word_error_rate("one", "two three four"), 3)

    def test_slice_resample_and_preserve_metadata(self):
        original = self.row()
        row, waveform = prepare_record(original, self.manifest, 0.5, 30)
        self.assertEqual(waveform.shape, (16000,))
        self.assertEqual(row["audio"]["path"], str(self.audio))
        self.assertEqual(row["audio"]["start_time"], 0.5)
        self.assertEqual(row["duration"], 1)
        self.assertEqual(row["id"], "sample")
        self.assertEqual(original["audio"]["path"], "audio.wav")

    def test_duration_and_bad_slice(self):
        self.assertIsNone(prepare_record(self.row(), self.manifest, 2, 30))
        row = self.row()
        row["audio"]["end_time"] = 3
        with self.assertRaisesRegex(ValueError, "超出"):
            prepare_record(row, self.manifest, 0.5, 30)

    def test_segment_transcripts(self):
        row = self.row()
        del row["sentence"]
        row["sentences"] = [{"text": "ONE "}, {"text": "TWO"}]
        prepared, _ = prepare_record(row, self.manifest, 0.5, 30)
        self.assertEqual(prepared["sentence"], "ONE TWO")
        self.assertEqual(prepared["sentences"], row["sentences"])

    def test_strict_threshold_batches_and_output(self):
        self.write_rows([self.row(), self.row(), self.row()])
        batch_sizes = []

        def transcribe(waveforms):
            batch_sizes.append(len(waveforms))
            return ["one three", "wrong words"] if len(waveforms) == 2 else ["one two"]

        stats = filter_dataset(self.args(), transcribe)
        self.assertEqual(batch_sizes, [2, 1])
        self.assertEqual(stats, {"total": 3, "scored": 3, "kept": 1, "skipped_duration": 0})
        rows = [json.loads(line) for line in self.output.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["wer"], 1)
        self.assertEqual(rows[0]["sentence"], "ONE TWO")
        self.assertEqual(rows[0]["canary_hypothesis"], "wrong words")

    def test_skip_duration_without_inference(self):
        self.write_rows([self.row()])
        stats = filter_dataset(self.args("--min_audio_len", "2"),
                               lambda _: self.fail("Skipped records must not be transcribed"))
        self.assertEqual(stats["skipped_duration"], 1)
        self.assertEqual(self.output.read_text(), "")

    def test_input_output_protection_and_failure_cleanup(self):
        self.write_rows([self.row()])
        with self.assertRaisesRegex(ValueError, "不能覆盖"):
            filter_dataset(self.args("--output_data", str(self.manifest), "--overwrite"), lambda _: [])
        self.output.write_text("existing")
        with self.assertRaises(FileExistsError):
            filter_dataset(self.args(), lambda _: [])
        with self.assertRaisesRegex(ValueError, "数量"):
            filter_dataset(self.args("--overwrite"), lambda _: [])
        self.assertEqual(self.output.read_text(), "existing")
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_manifest_directory_sorting_and_deduplication(self):
        self.write_rows([])
        other = self.root / "a.jsonl"
        other.write_text("")
        self.assertEqual(resolve_manifests([self.root, self.manifest]), [other, self.manifest])


if __name__ == "__main__":
    unittest.main()
