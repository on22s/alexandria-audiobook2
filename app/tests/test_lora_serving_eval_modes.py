import unittest

from experiments.lora_serving_eval import get_book_paths, get_eval_arms
from experiments.distill_eval import get_book_paths as get_distill_book_paths


class LoraServingEvalModeTests(unittest.TestCase):
    def test_normal_mode_toggles_both_adapter_scales(self):
        self.assertEqual((("base", 0.0), ("lora", 1.0)), get_eval_arms())

    def test_base_only_mode_never_requests_adapter_state(self):
        self.assertEqual((("base", None),), get_eval_arms(base_only=True))

    def test_corrected_data_directories_override_legacy_layout(self):
        self.assertEqual(
            ("/inputs/local_tag_04.txt",
             "/checkpoints/local_tag_04__three_pass.json.threepass_checkpoint.json"),
            get_book_paths("local_tag_04", "/inputs", "/checkpoints"),
        )

    def test_distill_eval_uses_the_same_corrected_layout(self):
        self.assertEqual(
            ("/inputs/local_tag_04.txt",
             "/checkpoints/local_tag_04__three_pass.json.threepass_checkpoint.json"),
            get_distill_book_paths("local_tag_04", "/inputs", "/checkpoints"),
        )


if __name__ == "__main__":
    unittest.main()
