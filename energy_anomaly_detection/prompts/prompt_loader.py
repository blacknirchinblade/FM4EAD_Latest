"""
Prompt Configuration Loader
============================

Loads all modular YAML prompt configuration files and provides a unified
interface for accessing prompts, templates, few-shot examples, and configs.

Bundled template files (under this package's templates/ directory):
- prompt_config.yaml      : Master configuration
- base_prompts.yaml       : Zero-shot, indexed, few-shot base prompts
- chain_of_thought.yaml   : CoT step-by-step prompts
- reasoning_prompts.yaml  : Universal reasoning model prompts
- multimodal_prompts.yaml : Visual pattern analysis prompts
- explanation_prompts.yaml: Explanation generation prompts
- few_shot_examples.yaml  : Curated examples per window size
- category_templates.yaml : Feature injection templates

Usage:
    from energy_anomaly_detection.prompts.prompt_loader import PromptConfigLoader
    
    loader = PromptConfigLoader()  # Loads bundled templates
    
    # Get specific prompt
    prompt = loader.get_prompt("base", "zero_shot")
    
    # Get few-shot examples for window size
    examples = loader.get_few_shot_examples(window_size=48, num_examples=3)
    
    # Get category template
    template = loader.get_category_template("building_characteristics")
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import re
import yaml
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from collections import OrderedDict


class PromptConfigLoader:
    """
    Unified loader for modular prompt configuration files.
    
    Supports:
    - Bundled default templates with optional caller-provided overrides
    - Lazy loading of individual YAML files
    - Caching of loaded configurations
    - Dynamic prompt template retrieval
    - Few-shot example selection by window size
    - Reasoning response parsing
    """
    
    # Default file names (relative to prompt config directory)
    DEFAULT_FILES = {
        "master": "prompt_config.yaml",
        "base": "base_prompts.yaml",
        "chain_of_thought": "chain_of_thought.yaml",
        "reasoning": "reasoning_prompts.yaml",
        "multimodal": "multimodal_prompts.yaml",
        "explanation": "explanation_prompts.yaml",
        "few_shot": "few_shot_examples.yaml",
        "category_templates": "category_templates.yaml",
        "index": "INDEX.yaml",
    }
    PROMPT_FILES = {
        "base": "base",
        "chain_of_thought": "chain_of_thought",
        "reasoning": "reasoning",
        "multimodal": "multimodal",
    }
    PROMPT_VARIANTS = {
        "base": {
            "default": "base_zero_shot",
            "zero_shot": "base_zero_shot",
            "indexed": "base_zero_shot_indexed",
            "minimal": "base_minimal",
            "few_shot": "base_few_shot",
        },
        "chain_of_thought": {
            "default": "cot_zero_shot",
            "zero_shot": "cot_zero_shot",
            "building_aware": "cot_building_aware",
            "detailed": "cot_explicit_thinking",
            "explicit_thinking": "cot_explicit_thinking",
            "few_shot": "cot_few_shot",
        },
        "reasoning": {
            "default": "reasoning_universal",
            "universal": "reasoning_universal",
            "compact": "reasoning_compact",
            "structured": "reasoning_structured",
            "few_shot": "reasoning_few_shot",
        },
        "multimodal": {
            "default": "multimodal_zero_shot",
            "zero_shot": "multimodal_zero_shot",
            "visual": "multimodal_visual_emphasis",
            "few_shot": "multimodal_few_shot",
            "combined": "multimodal_combined",
        },
    }
    FEW_SHOT_VARIANTS = {
        "base": "base_few_shot",
        "chain_of_thought": "cot_few_shot",
        "reasoning": "reasoning_few_shot",
        "multimodal": "multimodal_few_shot",
    }
    
    def __init__(
        self,
        config_dir: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        lazy_load: bool = True
    ):
        """
        Initialize the prompt config loader.
        
        Args:
            config_dir: Optional directory containing prompt YAML overrides.
            logger: Optional logger instance
            lazy_load: If True, load files on demand. If False, load all at init.
        """
        self.logger = logger or logging.getLogger(__name__)
        self._cache: Dict[str, Any] = {}
        self._config_dir = self._find_config_dir(config_dir)
        
        if not lazy_load:
            self._load_all()
    
    def _find_config_dir(self, config_dir: Optional[str]) -> Path:
        """Return an explicit prompt directory or this package's bundled templates."""
        if config_dir:
            path = Path(config_dir).expanduser().resolve()
            if path.is_dir() and (path / "prompt_config.yaml").is_file():
                return path
            raise FileNotFoundError(
                f"Prompt config directory must contain prompt_config.yaml: {path}"
            )

        path = Path(__file__).resolve().parent / "templates"
        if path.is_dir() and (path / "prompt_config.yaml").is_file():
            return path
        raise FileNotFoundError(f"Bundled prompt templates are missing: {path}")
    
    def _load_yaml(self, filename: str) -> Dict[str, Any]:
        """Load a YAML file from the config directory."""
        filepath = self._config_dir / filename
        if not filepath.exists():
            self.logger.warning(f"File not found: {filepath}")
            return {}
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f) or {}
            self.logger.debug(f"Loaded: {filename}")
            return data
        except yaml.YAMLError as e:
            self.logger.error(f"YAML parse error in {filename}: {e}")
            return {}
    
    def _get_cached(self, key: str) -> Dict[str, Any]:
        """Get cached data or load from file."""
        if key not in self._cache:
            filename = self.DEFAULT_FILES.get(key, f"{key}.yaml")
            self._cache[key] = self._load_yaml(filename)
        return self._cache[key]
    
    def _load_all(self):
        """Load all config files into cache."""
        for key in self.DEFAULT_FILES:
            self._get_cached(key)
    
    # =========================================================================
    # PUBLIC API: Configuration Access
    # =========================================================================
    
    @property
    def master_config(self) -> Dict[str, Any]:
        """Get the master prompt configuration."""
        return self._get_cached("master")
    
    @property
    def version(self) -> str:
        """Get the configuration version."""
        return self.master_config.get("version", "unknown")
    
    @property
    def feature_combinations(self) -> List[Dict[str, Any]]:
        """Get all 16 feature combinations for ablation study."""
        return self.master_config.get("feature_combinations", [])
    
    @property
    def prompt_techniques(self) -> List[Dict[str, Any]]:
        """Get available prompt techniques."""
        return self.master_config.get("prompt_techniques", [])
    
    @property
    def experiment_settings(self) -> Dict[str, Any]:
        """Get default experiment settings."""
        return self.master_config.get("experiment_settings", {})
    
    # =========================================================================
    # PUBLIC API: Prompt Retrieval
    # =========================================================================
    
    def get_prompt(
        self,
        technique: str,
        variant: str = "default",
        with_few_shot: bool = False
    ) -> Dict[str, Any]:
        """
        Get a prompt template by technique and variant.
        
        Args:
            technique: Prompt technique (base, chain_of_thought, reasoning, multimodal)
            variant: Variant name within the technique
            with_few_shot: If True, return few_shot variant if available
            
        Returns:
            The selected prompt configuration entry from its YAML file.
        """
        file_key = self.PROMPT_FILES.get(technique)
        if file_key is None:
            self.logger.warning("Unknown prompt technique: %s", technique)
            return {}

        data = self._get_cached(file_key)
        variants = self.PROMPT_VARIANTS[technique]
        default_key = variants["default"]
        key = self.FEW_SHOT_VARIANTS[technique] if with_few_shot else variants.get(variant, variant)
        selected = data.get(key)
        if isinstance(selected, dict):
            return selected
        fallback = data.get(default_key, {})
        self.logger.warning("Prompt variant %s/%s not found; using %s", technique, variant, default_key)
        return fallback if isinstance(fallback, dict) else {}
    
    def get_prompt_templates(
        self,
        technique: str,
        variant: str = "default"
    ) -> Tuple[str, str]:
        """
        Get just the system and user templates as strings.
        
        Returns:
            Tuple of (system_template, user_template)
        """
        prompt = self.get_prompt(technique, variant)
        system = prompt.get("system", prompt.get("role", ""))
        user = prompt.get("user", prompt.get("template", ""))
        return system, user
    
    # =========================================================================
    # PUBLIC API: Category Templates
    # =========================================================================
    
    def get_category_template(self, category: str) -> str:
        """
        Get a feature category template.
        
        Args:
            category: Category name (building_characteristics, temporal, 
                     environmental, engineered)
        
        Returns:
            Template string with format placeholders
        """
        data = self._get_cached("category_templates")
        # Categories are at the top level of the YAML, not inside 'category_templates'
        # Categories are: building_characteristics, temporal, environmental, engineered
        
        if category in data:
            return data[category].get("template", "")
        
        self.logger.warning(f"Category template not found: {category}")
        return ""
    
    def get_all_category_templates(self) -> Dict[str, str]:
        """Get all category templates as a dict."""
        data = self._get_cached("category_templates")
        # Categories are at the top level: building_characteristics, temporal, etc.
        result = {}
        for key in ['building_characteristics', 'temporal', 'environmental', 'engineered']:
            if key in data and isinstance(data[key], dict):
                result[key] = data[key].get("template", "")
        return result
    
    # =========================================================================
    # PUBLIC API: Few-Shot Examples
    # =========================================================================
    
    def get_few_shot_examples(
        self,
        window_size: int = 48,
        num_examples: int = 3,
        filter_by: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Get few-shot examples for a specific window size.
        
        Args:
            window_size: Window size to match (24, 48, 72, 96, 120, 168)
            num_examples: Number of examples to return
            filter_by: Optional filters (e.g., {"primary_use": "Office"})
            
        Returns:
            List of example dictionaries with readings, labels, explanation, metadata
        """
        data = self._get_cached("few_shot")
        
        # The YAML structure is: examples_24h, examples_48h, etc.
        window_key = f"examples_{window_size}h"
        
        # Get examples for this window size
        examples_dict = data.get(window_key, {})
        
        if not examples_dict:
            # Try alternate format: curated_examples list
            all_examples = data.get("few_shot_examples", {}).get("curated_examples", [])
            window_group_key = f"window_{window_size}h"
            for group in all_examples:
                if group.get("window_size") == window_group_key:
                    examples_dict = {f"ex_{i}": ex for i, ex in enumerate(group.get("examples", []))}
                    break
        
        if not examples_dict:
            # Try closest window size
            available_sizes = [24, 48, 72, 96, 120, 168]
            closest = min(available_sizes, key=lambda x: abs(x - window_size))
            window_key = f"examples_{closest}h"
            examples_dict = data.get(window_key, {})
            if examples_dict:
                self.logger.info(f"Using {closest}h examples for requested {window_size}h window")
        
        # Convert dict to list
        matching = []
        for name, ex in examples_dict.items():
            if isinstance(ex, dict):
                # Apply filters
                if filter_by:
                    skip = False
                    for k, v in filter_by.items():
                        if ex.get(k) != v and ex.get("metadata", {}).get(k) != v:
                            skip = True
                            break
                    if skip:
                        continue
                
                # Normalize to standard format
                normalized = self._normalize_example(ex, name)
                matching.append(normalized)
        
        return matching[:num_examples]
    
    def _normalize_example(self, ex: Dict[str, Any], name: str) -> Dict[str, Any]:
        """Normalize an example to the standard format."""
        return {
            "name": name,
            "input": {
                "building_id": ex.get("building_id"),
                "meter_readings": ex.get("readings", []),
                "window_size": ex.get("window_size"),
            },
            "output": {
                "predictions": ex.get("labels", []),
            },
            "explanation": ex.get("explanation", ""),
            "reasoning": ex.get("reasoning", ""),
            "metadata": {
                "primary_use": ex.get("primary_use"),
                "building_type": ex.get("primary_use"),
                "temporal_context": ex.get("temporal_context", {}),
                "statistics": ex.get("statistics", {}),
                "context_description": ex.get("context_description", ""),
            }
        }
    
    def _find_closest_window_size(
        self,
        target: int,
        examples: List[Dict]
    ) -> str:
        """Find the closest available window size."""
        available = []
        for group in examples:
            ws = group.get("window_size", "")
            if ws.startswith("window_") and ws.endswith("h"):
                try:
                    size = int(ws.replace("window_", "").replace("h", ""))
                    available.append(size)
                except ValueError:
                    pass
        
        if not available:
            return "window_48h"  # Default
        
        closest = min(available, key=lambda x: abs(x - target))
        return f"window_{closest}h"
    
    def format_few_shot_examples(
        self,
        examples: List[Dict[str, Any]],
        include_explanation: bool = True,
        format_style: str = "standard"
    ) -> str:
        """
        Format few-shot examples as a string for prompt injection.
        
        Args:
            examples: List of example dicts from get_few_shot_examples
            include_explanation: Whether to include explanations
            format_style: "standard", "compact", "numbered"
            
        Returns:
            Formatted string ready for prompt insertion
        """
        if not examples:
            return ""
        
        formatted_parts = []
        
        for i, ex in enumerate(examples, 1):
            input_data = ex.get("input", {})
            output_data = ex.get("output", {})
            explanation = ex.get("explanation", "")
            
            if format_style == "compact":
                # Compact single-line format
                readings = input_data.get("meter_readings", [])
                predictions = output_data.get("predictions", [])
                part = f"Input: {readings}\nOutput: {predictions}"
            
            elif format_style == "numbered":
                # Numbered with metadata
                metadata = ex.get("metadata", {})
                readings = input_data.get("meter_readings", [])
                predictions = output_data.get("predictions", [])
                building = input_data.get("building_id", "?")
                
                part = f"""Example {i}: Building {building} ({metadata.get('building_type', 'Unknown')})
Readings: {readings}
Predictions: {predictions}"""
                if include_explanation and explanation:
                    part += f"\nReasoning: {explanation}"
            
            else:  # standard
                readings = input_data.get("meter_readings", [])
                predictions = output_data.get("predictions", [])
                building = input_data.get("building_id", "?")
                
                part = f"""Example {i}:
Building: {building}
Input: {readings}
Output: {{"building_{building}_status": {predictions}}}"""
                if include_explanation and explanation:
                    part += f"\nExplanation: {explanation}"
            
            formatted_parts.append(part)
        
        return "\n\n".join(formatted_parts)
    
    # =========================================================================
    # PUBLIC API: Explanation Templates
    # =========================================================================
    
    def get_explanation_template(self, variant: str = "default") -> Dict[str, Any]:
        """Get an explanation generation template."""
        data = self._get_cached("explanation")
        variant_map = {
            "default": "explanation_base",
            "standard": "explanation_base",
            "base": "explanation_base",
            "detailed": "explanation_cot",
            "chain_of_thought": "explanation_cot",
            "multimodal": "explanation_multimodal",
            "reasoning": "explanation_reasoning",
            "few_shot": "explanation_few_shot",
        }
        key = variant_map.get(variant, variant)
        selected = data.get(key)
        if isinstance(selected, dict):
            return selected
        fallback = data.get("explanation_base", {})
        self.logger.warning("Explanation variant %s not found; using explanation_base", variant)
        return fallback if isinstance(fallback, dict) else {}
    
    # =========================================================================
    # PUBLIC API: Reasoning Response Parsing
    # =========================================================================
    
    def get_reasoning_parser_config(self) -> Dict[str, Any]:
        """Get the universal reasoning response parser configuration."""
        data = self._get_cached("reasoning")
        return data.get("response_parsing", {})
    
    def parse_reasoning_response(
        self,
        response: str,
        extract_thinking: bool = True
    ) -> Dict[str, Any]:
        """
        Parse a response from a reasoning model (any format).
        
        Automatically detects format:
        - <think>...</think> tags (DeepSeek, QWen)
        - **Thinking:**...  (Markdown)
        - Natural language reasoning followed by JSON
        
        Args:
            response: Raw response string from LLM
            extract_thinking: Whether to extract the thinking process
            
        Returns:
            Dict with 'predictions', 'thinking', 'raw_json', 'format_detected'
        """
        parser_config = self.get_reasoning_parser_config()
        auto_detect = parser_config.get("universal_response_parsing", {}).get("auto_detect", {})
        
        result = {
            "predictions": None,
            "thinking": None,
            "raw_json": None,
            "format_detected": None,
            "parse_success": False,
        }
        
        # Try to detect format
        if "<think>" in response.lower():
            result["format_detected"] = "think_tags"
            result["thinking"], result["raw_json"] = self._parse_think_tags(response)
        elif "**thinking" in response.lower() or "## thinking" in response.lower():
            result["format_detected"] = "markdown"
            result["thinking"], result["raw_json"] = self._parse_markdown_thinking(response)
        else:
            result["format_detected"] = "natural"
            result["thinking"], result["raw_json"] = self._parse_natural_reasoning(response)
        
        # Extract predictions from JSON
        if result["raw_json"]:
            try:
                import json
                json_data = json.loads(result["raw_json"])
                # Find the predictions list
                for key, value in json_data.items():
                    if isinstance(value, list) and all(v in [0, 1] for v in value):
                        result["predictions"] = value
                        result["parse_success"] = True
                        break
            except json.JSONDecodeError:
                pass
        
        return result
    
    def _parse_think_tags(self, response: str) -> Tuple[Optional[str], Optional[str]]:
        """Parse <think>...</think> format."""
        thinking = None
        json_part = None
        
        # Extract thinking
        think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL | re.IGNORECASE)
        if think_match:
            thinking = think_match.group(1).strip()
        
        # Extract JSON after thinking
        json_match = re.search(r'\{[^{}]*"building_\d+_status"\s*:\s*\[[^\]]+\][^{}]*\}', response)
        if json_match:
            json_part = json_match.group(0)
        
        return thinking, json_part
    
    def _parse_markdown_thinking(self, response: str) -> Tuple[Optional[str], Optional[str]]:
        """Parse markdown thinking format."""
        thinking = None
        json_part = None
        
        # Try to find thinking section
        patterns = [
            r'\*\*Thinking[:\*]*\*\*\s*(.*?)(?=\*\*(?:Answer|Output|Result)|```|$)',
            r'##\s*Thinking\s*\n(.*?)(?=##|```|$)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if match:
                thinking = match.group(1).strip()
                break
        
        # Extract JSON
        json_match = re.search(r'\{[^{}]*"building_\d+_status"\s*:\s*\[[^\]]+\][^{}]*\}', response)
        if json_match:
            json_part = json_match.group(0)
        
        return thinking, json_part
    
    def _parse_natural_reasoning(self, response: str) -> Tuple[Optional[str], Optional[str]]:
        """Parse natural language reasoning followed by JSON."""
        thinking = None
        json_part = None
        
        # Find JSON
        json_match = re.search(r'\{[^{}]*"building_\d+_status"\s*:\s*\[[^\]]+\][^{}]*\}', response)
        if json_match:
            json_part = json_match.group(0)
            # Everything before JSON is potential reasoning
            before_json = response[:json_match.start()].strip()
            if len(before_json) > 50:  # Only if substantial
                thinking = before_json
        
        return thinking, json_part
    
    # =========================================================================
    # PUBLIC API: Utilities
    # =========================================================================
    
    def get_recommended_settings(
        self,
        technique: str,
        model_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get recommended experiment settings for a technique/model.
        
        Args:
            technique: Prompt technique
            model_name: Optional model name for specific recommendations
            
        Returns:
            Dict with temperature, max_tokens, etc.
        """
        settings = self.experiment_settings.copy()
        
        # Technique-specific adjustments
        if technique == "reasoning":
            settings["temperature"] = 0.1
            settings["top_p"] = 0.9
        elif technique == "chain_of_thought":
            settings["temperature"] = 0.3
        
        return settings
    
    def list_available_prompts(self) -> Dict[str, List[str]]:
        """List all available prompts by technique."""
        available = {}
        prefixes = {
            "base": "base_",
            "chain_of_thought": "cot_",
            "reasoning": "reasoning_",
            "multimodal": "multimodal_",
        }
        for technique, file_key in self.PROMPT_FILES.items():
            data = self._get_cached(file_key)
            prefix = prefixes[technique]
            available[technique] = [
                key for key, value in data.items()
                if key.startswith(prefix) and isinstance(value, dict)
            ]
        return available
    
    def reload(self):
        """Clear cache and reload all configurations."""
        self._cache.clear()
        self._load_all()
        self.logger.info("Prompt configurations reloaded")


# ==============================================================================
# CONVENIENCE FUNCTIONS
# ==============================================================================

_loaders: Dict[Optional[Path], PromptConfigLoader] = {}


def get_loader(config_dir: Optional[str] = None) -> PromptConfigLoader:
    """Get a cached loader for bundled or explicitly selected prompt files."""
    key = Path(config_dir).expanduser().resolve() if config_dir else None
    if key not in _loaders:
        _loaders[key] = PromptConfigLoader(config_dir=str(key) if key else None)
    return _loaders[key]


def load_prompt(
    technique: str,
    variant: str = "default",
    config_dir: Optional[str] = None
) -> Dict[str, Any]:
    """Convenience function to load a single prompt."""
    return get_loader(config_dir).get_prompt(technique, variant)


def load_few_shot_examples(
    window_size: int = 48,
    num_examples: int = 3,
    config_dir: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Convenience function to load few-shot examples."""
    return get_loader(config_dir).get_few_shot_examples(window_size, num_examples)
