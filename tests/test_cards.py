import unittest

from app.cards import parse_features, render_readme
from app.download import parse_repo_id, parse_revision
from app.format import scrub


README = """---
license: apache-2.0
pipeline_tag: image-text-to-text
library_name: transformers
tags:
- multimodal
---

# Qwen

See the figure.

<img src="./arch.png" alt="architecture">

<script>alert(1)</script>

| a | b |
| --- | --- |
| 1 | 2 |
"""


class CardTests(unittest.TestCase):
    def test_features_from_readme_and_config(self):
        features = parse_features(
            README,
            {
                "model_type": "qwen2_5_vl",
                "architectures": ["Qwen2_5_VLForConditionalGeneration"],
                "torch_dtype": "bfloat16",
                "quantization_config": {"quant_method": "fp8"},
            },
        )
        self.assertEqual(features.pipeline, "image-text-to-text")
        self.assertEqual(features.library, "transformers")
        self.assertEqual(features.license, "apache-2.0")
        self.assertEqual(features.tags, ["multimodal"])
        self.assertEqual(features.model_type, "qwen2_5_vl")
        self.assertEqual(features.architecture_label, "Qwen2_5_VLForConditionalGeneration")
        self.assertEqual(features.dtype, "bfloat16")
        self.assertEqual(features.quantization, "fp8")

    def test_readme_render_strips_front_matter_and_scripts(self):
        html = render_readme(README, "Qwen", "Qwen2.5-VL-7B-Instruct")
        self.assertNotIn("pipeline_tag", html)
        self.assertNotIn("<script>", html)
        self.assertIn("/models/Qwen/Qwen2.5-VL-7B-Instruct/raw/arch.png", html)
        self.assertIn("<table>", html)
        self.assertIn("<h1>Qwen</h1>", html)

    def test_front_matter_after_blank_lines(self):
        features = parse_features(
            "\n---\npipeline_tag: text-generation\n---\n\nHello\n",
            {"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
        )
        self.assertEqual(features.pipeline, "text-generation")
        self.assertEqual(features.model_type, "llama")
        html = render_readme(
            "\n---\npipeline_tag: text-generation\n---\n\nHello\n",
            "meta-llama",
            "Llama-Guard-3-1B-INT4",
        )
        self.assertNotIn("pipeline_tag", html)
        self.assertIn("<p>Hello</p>", html)

    def test_repo_id(self):
        self.assertEqual(
            parse_repo_id(" meta-llama/Llama-Guard-3-1B-INT4 "),
            "meta-llama/Llama-Guard-3-1B-INT4",
        )
        with self.assertRaises(ValueError):
            parse_repo_id("../secret")
        self.assertIsNone(parse_revision("  "))
        self.assertEqual(parse_revision("main"), "main")

    def test_scrub_hides_tokens(self):
        self.assertNotIn("hf_abc1234567890", scrub("bad hf_abc1234567890 token"))


if __name__ == "__main__":
    unittest.main()
