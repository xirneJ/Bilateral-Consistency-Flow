"""Regression checks for the V3 generated-sample evaluation wrapper."""
from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / 'scripts' / 'bico' / 'evaluate_v3.sh'


class EvaluateWrapperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = WRAPPER.read_text(encoding='utf-8')

    def test_uses_independent_validation_reference(self):
        self.assertIn("dataset.name=imagenet_val_flat", self.text)
        self.assertIn("dataset.src='${env.folder_datasets_path}/imagenet_val_flat'", self.text)
        self.assertIn("dataset.src_val='${env.folder_datasets_path}/imagenet_val_flat'", self.text)

    def test_generated_dataset_does_not_inherit_imagenet_val(self):
        # Regression: without this, Data.init_from_cfg tries to read the
        # non-existent default ImageNet val path for generated samples.
        self.assertIn('gen_dataset.src_val=null', self.text)
        self.assertIn("gen_dataset.label_shape='[]'", self.text)

    def test_uses_configured_detector_cache_and_metrics_arg(self):
        self.assertIn('export TORCH_HOME="$CACHE_DIR/torch"', self.text)
        self.assertIn('export HF_HOME="$CACHE_DIR/huggingface"', self.text)
        self.assertIn('metrics="$METRICS"', self.text)


if __name__ == '__main__':
    unittest.main()
