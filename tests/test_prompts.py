"""Tests for bundled prompt YAML resources and loader lookups."""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import pytest

from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder
from energy_anomaly_detection.prompts.prompt_loader import PromptConfigLoader


def test_bundled_prompt_resources_and_variants_load():
    loader = PromptConfigLoader(lazy_load=False)

    assert loader._config_dir.name == "templates"
    assert all(loader._get_cached(key) for key in loader.DEFAULT_FILES)

    expected_variants = {
        "base": "base_zero_shot",
        "chain_of_thought": "cot_zero_shot",
        "reasoning": "reasoning_universal",
        "multimodal": "multimodal_zero_shot",
    }
    for technique, variant in expected_variants.items():
        assert loader.get_prompt(technique)["name"]
        assert loader.get_prompt(technique)["template"]
        assert loader.get_prompt(technique)["name"] == loader.get_prompt(technique, variant)["name"]

    assert loader.get_prompt("base", with_few_shot=True)["shot_type"] == "few_shot"
    assert loader.get_explanation_template()["template"]
    assert loader.get_reasoning_parser_config()
    assert all(loader.list_available_prompts().values())
    assert len(loader.get_few_shot_examples(window_size=24, num_examples=2)) == 2


def test_yaml_loader_passes_text_to_pyyaml(monkeypatch):
    import yaml

    original_load = yaml.load
    received_types = []

    def capture_input(stream, Loader):
        received_types.append(type(stream))
        return original_load(stream, Loader=Loader)

    monkeypatch.setattr(yaml, "load", capture_input)
    loader = PromptConfigLoader()
    assert loader._load_yaml("category_templates.yaml")
    assert received_types == [str]


def test_prompt_builder_builds_from_bundled_zero_shot_template():
    prompt = PromptBuilder().build_prompt(
        building_id=7,
        meter_readings=[100.0] * 24,
        selected_categories=[],
        window_size=24,
        prompt_technique="base",
        num_few_shot=0,
    )

    assert "building_7_status" in prompt
    assert "100.00" in prompt


def test_few_shot_prompt_renders_requested_examples():
    prompt = PromptBuilder().build_prompt(
        building_id=7,
        meter_readings=[100.0] * 24,
        selected_categories=[],
        window_size=24,
        prompt_technique="base",
        num_few_shot=2,
    )

    assert "Example 1:" in prompt
    assert "Example 2:" in prompt


@pytest.mark.parametrize(
    ("technique", "expected_text"),
    [
        ("base", "expert energy analyst specializing"),
        ("chain_of_thought", "STEP 1: Understand the Context"),
        ("reasoning", "REASONING FRAMEWORK - Think step-by-step"),
        ("multimodal", "IMAGINE THE GRAPH"),
    ],
)
def test_zero_shot_techniques_use_their_bundled_template(technique, expected_text):
    prompt = PromptBuilder().build_prompt(
        building_id=7,
        meter_readings=[float(i) for i in range(24)],
        selected_categories=[],
        window_size=24,
        feature_data={"primary_use": "Office", "start_weekday_name": "Monday"},
        prompt_technique=technique,
        num_few_shot=0,
    )

    assert expected_text in prompt
    assert "building_7_status" in prompt
