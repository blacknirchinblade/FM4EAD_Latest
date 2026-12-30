"""
Enhanced Prompt Builder
=======================

Builds prompts using modular YAML configuration files.
Supports all prompt techniques: base, chain_of_thought, reasoning, multimodal.

Key Features:
- Loads templates from energy_anomaly_detection/prompts/templates/*.yaml
- Supports 16 feature category combinations
- Integrates few-shot examples by window size
- Universal reasoning model support (any <think> format)
- Prompt caching for performance

Usage:
    from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder
    
    builder = PromptBuilder()
    
    # Build a basic prompt
    prompt = builder.build_prompt(
        building_id=123,
        meter_readings=[...],
        selected_categories=['building_characteristics', 'temporal'],
        window_size=48,
        prompt_technique='base'
    )
    
    # Build with few-shot examples
    prompt = builder.build_prompt(
        ...,
        prompt_technique='few_shot',
        num_few_shot=3
    )
    
    # Build for reasoning models
    prompt = builder.build_prompt(
        ...,
        prompt_technique='reasoning'
    )
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import json
import math
import re
import hashlib
import logging
from collections import OrderedDict
from typing import Dict, List, Optional, Any, Tuple

import pandas as pd

from energy_anomaly_detection.prompts.prompt_loader import PromptConfigLoader

# Zero-shot profiles that show only the meter readings and ask for the anomalous hours.
# The second version has a description of anomalies and a format of the readings; see its prompt.yaml.
METER_PROFILES = {
    "meter_indices_v1": None,
    "meter_indices_v2": ("plain", "line"),
    "meter_indices_v2_general": ("general", "line"),
    "meter_indices_v2_types": ("types", "line"),
    "meter_indices_v2_short": ("plain", "short"),
    "meter_indices_v2_scaled": ("plain", "scaled"),
    "meter_indices_v2_rows": ("plain", "rows"),
    "meter_indices_v2_time": ("plain", "time"),
    "meter_indices_v2_change": ("plain", "change"),
    "meter_indices_v2_types_time": ("types", "time"),  # The default: best average F1 on windows not used to write the prompts
    "meter_indices_v2_types_time_one_or_several": ("types", "time", "one_or_several"),  # Being compared with the default
}


def short_number(value: float) -> str:
    """Write a reading with four significant digits, and never drop digits before the decimal point."""
    decimals = max(0, 3 - math.floor(math.log10(abs(value)))) if value else 0
    return f"{value:.{decimals}f}".rstrip("0").rstrip(".") if decimals else f"{value:.0f}"


def format_readings(readings: List[float], style: str, start_hour: int = 0) -> str:
    """Write the readings of a window; start_hour is the time of the day of the first one."""
    values = [float(value) for value in readings]
    if style == "scaled":
        highest = max(values) or 1.0
        return ", ".join(f"{hour}:{value / highest * 1000:.0f}" for hour, value in enumerate(values))
    if style in ("line", "short"):
        write = short_number if style == "short" else "{:.10g}".format
        return ", ".join(f"{hour}:{write(value)}" for hour, value in enumerate(values))
    if style == "rows":
        return "\n".join(f"hour {hour}: {value:.10g}" for hour, value in enumerate(values))
    if style == "time":
        rows = [f"{hour} | {(start_hour + hour) // 24 + 1} | {(start_hour + hour) % 24:02d}:00 | {value:.10g}"
                for hour, value in enumerate(values)]
        return "\n".join(["hour | day | time | reading", *rows])
    if style == "change":
        changes = ["-", *(f"{round(new - old, 3):+.10g}" for old, new in zip(values, values[1:]))]
        return "\n".join(["hour | reading | change", *(f"{hour} | {value:.10g} | {change}"
                                                       for hour, (value, change) in enumerate(zip(values, changes)))])
    raise ValueError(f"Unknown format of the readings: {style!r}")


class PromptBuilder:
    """
    Enhanced prompt builder with modular YAML configuration support.
    
    Attributes:
        loader: PromptConfigLoader instance for accessing YAML configs
        logger: Logger instance
        category_templates: Cached category templates
    """
    
    # Prompt cache configuration
    PROMPT_CACHE_SIZE = 1024
    
    def __init__(
        self,
        config_dir: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        use_yaml_templates: bool = True
    ):
        """
        Initialize the PromptBuilder.
        
        Args:
            config_dir: Optional directory containing prompt YAML overrides
            logger: Optional logger
            use_yaml_templates: If True, load from YAML files. If False, use legacy templates.
        """
        self.logger = logger or logging.getLogger(__name__)
        self._prompt_cache: OrderedDict = OrderedDict()
        self._use_yaml = use_yaml_templates
        
        # Initialize loader for YAML configs
        try:
            self.loader = PromptConfigLoader(config_dir=config_dir, logger=self.logger)
            self._yaml_available = True
            self.category_templates = self.loader.get_all_category_templates()
            self.logger.info(f"Loaded prompt config v{self.loader.version}")
        except FileNotFoundError as e:
            self._yaml_available = False
            self.loader = None
            self.category_templates = self._get_legacy_category_templates()
            self.logger.warning(f"YAML configs not found, using legacy templates: {e}")
        
        # Legacy templates as fallback
        self._init_legacy_templates()
    
    def _init_legacy_templates(self):
        """Initialize legacy templates (minimal fallback only - use YAML configs)."""
        # Minimal fallback - canonical templates are in this package's templates/ directory
        self.BASE_PROMPT_TEMPLATE = """Role: Energy anomaly detector.
Task: Classify {window_size} readings for building {building_id} as 0 (normal) or 1 (anomaly).
{time_period}
{feature_context}
Readings: {meter_readings}
Output: {{"building_{building_id}_status": [exactly {window_size} integers 0 or 1]}}"""

        self.CHAIN_OF_THOUGHT_TEMPLATE = """
Role: You are an expert building energy anomaly detection specialist with deep knowledge of energy consumption patterns.

Task: Analyze the given hourly electricity meter readings and identify anomalies using systematic reasoning.

Chain of Thought Analysis:

Step 1: Establish Baseline - Examine overall consumption pattern
Step 2: Identify Candidates - Look for statistical outliers  
Step 3: Apply Context - Validate against building/weather context
Step 4: Final Classification - Mark anomalies with high confidence only
Step 5: Generate Predictions - Create list of {window_size} binary labels

{feature_context}

Building Statistics:
- Reading range: {min_reading} to {max_reading} kWh
- Median: {median_reading} kWh
- Std Dev: {std_reading} kWh

Meter Readings (hourly kWh):
{meter_readings}

Output Format:
- Respond ONLY with JSON: {{"building_{building_id}_status": [0,1,0,...]}}
- List must have exactly {window_size} elements
"""

        self.REASONING_TEMPLATE = """
You are an expert building energy analyst. Analyze the meter readings for anomalies.

IMPORTANT: Think through this step-by-step before giving your final answer.

Building: {building_id}
Window Size: {window_size} hours

{feature_context}

Meter Readings (hourly kWh):
{meter_readings}

Analyze each reading considering:
1. Statistical deviation from the window's baseline
2. Temporal context (hour of day, day of week)
3. Building characteristics and typical usage patterns
4. Environmental factors if available

After your analysis, provide your final answer as JSON:
{{"building_{building_id}_status": [exactly {window_size} values, each 0 or 1]}}
"""
    
    def _get_legacy_category_templates(self) -> Dict[str, str]:
        """Return legacy category templates."""
        return {
            'building_characteristics': """
Building Characteristics:
- Primary use type: {primary_use}
- Building size: {square_feet:.0f} square feet
- Year built: {year_built:.0f}
- Number of floors: {floor_count:.0f}
""",
            'temporal': """
Temporal Context:
- Hours: {start_hour:.0f} to {end_hour:.0f}
- Days: {day_name_start} to {day_name_end}
- Month: {start_month:.0f}
- Holiday: {is_holiday:.0f}
""",
            'environmental': """
Environmental Conditions (Hourly Values for Window):
- Temperature (hourly): [{temperature_values_str}]
- Temperature summary: min={temp_min:.1f}°C, max={temp_max:.1f}°C, mean={temp_mean:.1f}°C
- Wind speed: {wind_min:.1f} to {wind_max:.1f} m/s (mean: {wind_mean:.1f} m/s)
- Cloud coverage: {cloud_min:.0f}% to {cloud_max:.0f}%
""",
            'engineered': """
Engineered Features (GTE):
- Building: {gte_building_id:.3f}
- Hour: {gte_hour:.3f}
- Weekday: {gte_weekday:.3f}
"""
        }
    
    # CACHE MANAGEMENT
    
    def _cache_put(self, key: str, value: str):
        """Add a prompt to the cache."""
        cache = self._prompt_cache
        if key in cache:
            cache.move_to_end(key)
            return
        cache[key] = value
        if len(cache) > self.PROMPT_CACHE_SIZE:
            cache.popitem(last=False)
    
    def _cache_get(self, key: str) -> Optional[str]:
        """Get a prompt from cache."""
        val = self._prompt_cache.get(key)
        if val is not None:
            self._prompt_cache.move_to_end(key)
        return val
    
    def _compute_cache_key(
        self,
        building_id: int,
        meter_readings: List[float],
        selected_categories: List[str],
        window_size: int,
        prompt_technique: str,
        num_few_shot: int = 0,
        include_explanation: bool = True,
        prompt_profile: str = "standard",
        start_hour: int = 0
    ) -> str:
        """Compute a cache key for the prompt."""
        readings_hash = hashlib.sha1(str(meter_readings).encode()).hexdigest()[:16]
        categories_key = ",".join(sorted(selected_categories))
        return f"{building_id}:{readings_hash}:{window_size}:{prompt_technique}:{categories_key}:{num_few_shot}:{include_explanation}:{prompt_profile}:{start_hour}"
    
    # MAIN BUILD METHODS
    
    def build_prompt(
        self,
        building_id: int,
        meter_readings: List[float],
        selected_categories: List[str],
        window_size: int,
        feature_data: Optional[Dict[str, Any]] = None,
        building_anomaly_ratio: float = 0.0,
        prompt_technique: str = "base",
        num_few_shot: int = 0,
        include_explanation: bool = True,
        reasoning_variant: str = "universal",
        prompt_profile: str = "standard",
        start_hour: int = 0
    ) -> str:
        """
        Build a prompt with selected feature categories.
        
        Args:
            building_id: Building identifier
            meter_readings: List of meter readings for the window
            selected_categories: Feature categories to include
            window_size: Window size in hours
            feature_data: Dict with extracted feature values
            building_anomaly_ratio: Building's historical anomaly ratio
            prompt_technique: One of 'base', 'chain_of_thought', 'reasoning', 
                            'multimodal', 'few_shot'
            num_few_shot: Number of few-shot examples (0 for zero-shot)
            include_explanation: Whether to request explanation in output
            reasoning_variant: For reasoning technique: 'universal', 'compact', 'structured'
            start_hour: Time of the day of the first reading, for the profile that shows the time
            
        Returns:
            Formatted prompt string
        """
        if feature_data is None:
            feature_data = {}
        
        # Check cache (include include_explanation in key since prompts differ)
        cache_key = self._compute_cache_key(
            building_id, meter_readings, selected_categories,
            window_size, prompt_technique, num_few_shot, include_explanation,
            prompt_profile, start_hour
        )
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached
        
        # Format meter readings
        formatted_readings = self.format_meter_readings(meter_readings)
        
        # Build feature context
        feature_context = self._build_feature_context(selected_categories, feature_data)
        
        # Calculate statistics for CoT
        stats = self._compute_reading_stats(meter_readings)
        
        # Build few-shot examples if requested
        few_shot_section = ""
        if num_few_shot > 0 and self._yaml_available:
            examples = self.loader.get_few_shot_examples(
                window_size=window_size,
                num_examples=num_few_shot
            )
            few_shot_section = self.loader.format_few_shot_examples(
                examples, 
                include_explanation=include_explanation
            )
        
        # Select and format prompt based on technique
        if prompt_technique == "reasoning":
            prompt = self._build_reasoning_prompt(
                building_id, window_size, formatted_readings,
                feature_context, few_shot_section, reasoning_variant, stats,
                feature_data, meter_readings, building_anomaly_ratio
            )
        elif prompt_technique == "chain_of_thought":
            prompt = self._build_cot_prompt(
                building_id, window_size, formatted_readings,
                feature_context, few_shot_section, feature_data, stats,
                selected_categories=selected_categories
            )
        elif prompt_technique == "multimodal":
            prompt = self._build_multimodal_prompt(
                building_id, window_size, formatted_readings,
                feature_context, few_shot_section, stats,
                feature_data, meter_readings
            )
        elif prompt_technique == "few_shot" or num_few_shot > 0:
            prompt = self._build_few_shot_prompt(
                building_id, window_size, formatted_readings,
                feature_context, few_shot_section, feature_data, num_few_shot
            )
        else:  # base
            if prompt_profile == "meter_indices_v1":
                prompt = self._build_meter_indices_prompt(meter_readings, include_explanation)
            elif prompt_profile in METER_PROFILES:
                prompt = self._build_meter_indices_v2_prompt(meter_readings, prompt_profile, start_hour)
            else:
                prompt = self._build_base_prompt(
                    building_id, window_size, formatted_readings, feature_context, feature_data,
                    include_explanation=include_explanation,
                    meter_readings=meter_readings,
                    selected_categories=selected_categories
                )
        
        # Cache and return
        self._cache_put(cache_key, prompt)
        return prompt

    def _build_meter_indices_prompt(
        self,
        meter_readings: List[float],
        include_explanation: bool,
    ) -> str:
        """Render the isolated meter-only sparse-index experiment prompt."""
        if not self.loader:
            raise RuntimeError("Experimental prompt profiles require the YAML prompt loader")
        profile = self.loader.get_experimental_prompt("meter_indices_v1")
        indexed_readings = ", ".join(
            f"{index}:{float(value):g}" for index, value in enumerate(meter_readings)
        )
        if include_explanation:
            explanation_instruction = (
                'Also include an "explanations" list with one short reason for '
                'each reported index. Do not explain normal readings.'
            )
            output_example = (
                '{"anomaly_indices": [3, 17], "explanations": '
                '[{"index": 3, "reason": "Brief reason"}, '
                '{"index": 17, "reason": "Brief reason"}]}'
            )
        else:
            explanation_instruction = 'Do not include explanations.'
            output_example = '{"anomaly_indices": [3, 17]}'
        return profile["template"].format(
            last_index=max(0, len(meter_readings) - 1),
            indexed_readings=indexed_readings,
            explanation_instruction=explanation_instruction,
            output_example=output_example,
        )
    
    def _meter_indices_v2(self) -> Dict[str, Any]:
        if not self.loader:
            raise RuntimeError("Experimental prompt profiles require the YAML prompt loader")
        return self.loader.get_experimental_prompt("meter_indices_v2")

    @staticmethod
    def _wording(profile: Dict[str, Any], prompt_profile: str) -> Dict[str, str]:
        """Return how the prompt names what it looks for: "anomalous hours" unless the profile says otherwise."""
        return profile["wordings"][(*METER_PROFILES[prompt_profile], "several")[2]]

    def build_system_prompt(self, prompt_profile: str, include_explanation: bool) -> str:
        """Return the rules that go to the model as system prompt, or nothing for profiles that have only one part."""
        if not METER_PROFILES.get(prompt_profile):
            return ""
        profile = self._meter_indices_v2()
        wording = self._wording(profile, prompt_profile)
        description = profile["descriptions"][METER_PROFILES[prompt_profile][0]]
        prompt = profile["system"].format(
            task=wording["task"], hours_word=wording["hours_word"],
            anomaly_description=f"{description}\n",
            explanation_instruction=(
                '- "explanations": for each anomalous hour, its "index" and a short "reason" based on its reading'
                if include_explanation else ""),
        )
        return re.sub(r"\n{3,}", "\n\n", prompt).strip()

    def _build_meter_indices_v2_prompt(self, meter_readings: List[float], prompt_profile: str, start_hour: int) -> str:
        """Render the readings of one window; the rules are in the system prompt."""
        profile, style = self._meter_indices_v2(), METER_PROFILES[prompt_profile][1]
        return profile["user"].format(
            hours=len(meter_readings), last_index=len(meter_readings) - 1,
            format_description=profile["formats"][style], readings=format_readings(meter_readings, style, start_hour),
            question=self._wording(profile, prompt_profile)["question"],
        ).strip()

    def _build_feature_context(
        self,
        selected_categories: List[str],
        feature_data: Dict[str, Any]
    ) -> str:
        """Build feature context from selected categories."""
        context_parts = []
        
        for category in selected_categories:
            template = self.category_templates.get(category, "")
            if template:
                try:
                    # Format template with feature data
                    formatted = template.format(**feature_data)
                    context_parts.append(formatted)
                except KeyError as e:
                    self.logger.warning(f"Missing key for {category}: {e}")
                except Exception as e:
                    self.logger.warning(f"Error formatting {category}: {e}")
        
        return "\n".join(context_parts)
    
    def _build_context_reasoning_hints(
        self,
        selected_categories: List[str],
        feature_data: Dict[str, Any],
        prompt_technique: str = "base"
    ) -> str:
        """
        Build dynamic reasoning hints based on selected feature categories.
        
        When features like 'building_characteristics' or 'environmental' are included,
        this method generates specific guidance telling the LLM to USE that context.
        
        Args:
            selected_categories: List of selected feature categories
            feature_data: Dictionary with feature values for formatting
            prompt_technique: 'base' or 'chain_of_thought' to get appropriate hint style
            
        Returns:
            Formatted reasoning hints string to inject into prompt
        """
        hints = []
        hint_key = "cot_hint" if prompt_technique == "chain_of_thought" else "base_hint"
        
        # Try to load hints from YAML first
        if self._yaml_available and self.loader:
            try:
                yaml_data = self.loader._get_cached("category_templates")
                reasoning_hints = yaml_data.get("reasoning_hints", {})
                
                # Build hints for each selected category
                for category in selected_categories:
                    if category in reasoning_hints:
                        hint_template = reasoning_hints[category].get(hint_key, "")
                        if hint_template:
                            try:
                                formatted_hint = hint_template.format(**feature_data)
                                hints.append(formatted_hint.strip())
                            except KeyError as e:
                                self.logger.debug(f"Missing key for {category} hint: {e}")
                            except Exception as e:
                                self.logger.debug(f"Error formatting {category} hint: {e}")
                
                # Add combined hints if multiple categories are present
                if "building_characteristics" in selected_categories and "environmental" in selected_categories:
                    combined = reasoning_hints.get("combined", {})
                    combined_hint = combined.get("building_and_environmental", "")
                    if combined_hint:
                        try:
                            hints.append(combined_hint.format(**feature_data).strip())
                        except (KeyError, Exception):
                            pass
                            
            except Exception as e:
                self.logger.debug(f"Could not load reasoning hints from YAML: {e}")
        
        # Fallback: Generate basic hints if YAML not available
        if not hints:
            if "building_characteristics" in selected_categories:
                primary_use = feature_data.get("primary_use", "Unknown")
                if prompt_technique == "chain_of_thought":
                    hints.append(f"- BUILDING TYPE: This is a {primary_use} building. Consider typical patterns for this type.")
                else:
                    hints.append(f"Note: This {primary_use} building has specific consumption patterns to consider.")
            
            if "environmental" in selected_categories:
                temp_mean = feature_data.get("temp_mean", 20)
                if prompt_technique == "chain_of_thought":
                    hints.append(f"- WEATHER: Current temperature is ~{temp_mean:.1f}°C. Consider HVAC impact on consumption.")
                else:
                    hints.append(f"Note: Weather conditions (temp ~{temp_mean:.1f}°C) may affect expected consumption.")
        
        return "\n".join(hints) if hints else ""
    
    def _compute_reading_stats(self, readings: List[float]) -> Dict[str, float]:
        """Compute statistics from meter readings."""
        if not readings:
            return {"min": 0, "max": 0, "median": 0, "mean": 0, "std": 0}
        
        sorted_readings = sorted(readings)
        n = len(readings)
        mean_val = sum(readings) / n
        
        return {
            "min": min(readings),
            "max": max(readings),
            "median": sorted_readings[n // 2],
            "mean": mean_val,
            "std": (sum((x - mean_val) ** 2 for x in readings) / n) ** 0.5
        }

    @staticmethod
    def _render_yaml_prompt(prompt_data: Dict[str, Any], values: Dict[str, Any]) -> Optional[str]:
        """Render a prompt entry and its nested YAML components with shared values."""
        render_values = {**prompt_data, **values}
        for key in (
            "examples_header",
            "reasoning_instruction",
            "input_template",
            "new_data_template",
            "pattern_description_template",
            "output_format",
        ):
            component = prompt_data.get(key)
            if isinstance(component, str):
                try:
                    render_values[key] = component.format(**render_values)
                except (KeyError, IndexError, ValueError):
                    return None

        template = prompt_data.get("template")
        if not isinstance(template, str) or not template:
            return None
        try:
            return template.format(**render_values)
        except (KeyError, IndexError, ValueError):
            return None
    
    # PROMPT TYPE BUILDERS
    
    def _build_base_prompt(
        self,
        building_id: int,
        window_size: int,
        formatted_readings: str,
        feature_context: str,
        feature_data: Optional[Dict[str, Any]] = None,
        include_explanation: bool = True,
        meter_readings: Optional[List[float]] = None,
        selected_categories: Optional[List[str]] = None
    ) -> str:
        """Build a base prompt using bundled YAML template data."""
        
        # Build dynamic context-aware reasoning hints for base prompt
        context_hints = ""
        if selected_categories and feature_data:
            context_hints = self._build_context_reasoning_hints(
                selected_categories, feature_data, prompt_technique="base"
            )
        
        # Try to load from YAML first
        if self._yaml_available and self.loader:
            try:
                # Load base_zero_shot from YAML
                yaml_data = self.loader._get_cached("base")
                prompt_config = yaml_data.get("base_zero_shot", {})
                
                if prompt_config and "template" in prompt_config:
                    # Get template components
                    role = prompt_config.get("role", "")
                    task = prompt_config.get("task", "")
                    input_template = prompt_config.get("input_template", "")
                    output_format = prompt_config.get("output_format", "")
                    
                    # Inject context hints into task description
                    if context_hints:
                        task = task.rstrip() + "\n\n    === HOW TO USE PROVIDED CONTEXT ===\n" + context_hints
                    
                    # Use simple list format to save tokens (time context is in header)
                    indexed_readings = formatted_readings
                    
                    # Extract temporal context from feature_data
                    last_index = window_size - 1
                    start_weekday_name = feature_data.get('start_weekday_name', 'Unknown') if feature_data else 'Unknown'
                    start_date = feature_data.get('start_date', '') if feature_data else ''
                    start_hour_range = feature_data.get('start_hour_range', '00:00-01:00') if feature_data else '00:00-01:00'
                    start_day_period = feature_data.get('start_day_period', 'Night') if feature_data else 'Night'
                    end_weekday_name = feature_data.get('end_weekday_name', start_weekday_name) if feature_data else start_weekday_name
                    end_date = feature_data.get('end_date', start_date) if feature_data else start_date
                    end_hour_range = feature_data.get('end_hour_range', '23:00') if feature_data else '23:00'
                    end_day_period = feature_data.get('end_day_period', 'Night') if feature_data else 'Night'
                    days_covered = feature_data.get('days_covered', 1) if feature_data else 1
                    weekend_hours = feature_data.get('weekend_hours', 0) if feature_data else 0
                    
                    # Format the template - include ALL variables used in YAML templates
                    format_vars = {
                        'building_id': building_id,
                        'window_size': window_size,
                        'last_index': last_index,
                        'window_size_plus_one': window_size + 1,  # Used in output format warnings
                        'indexed_readings': indexed_readings,
                        'feature_context': feature_context.strip() if feature_context else "",
                        'start_weekday_name': start_weekday_name,
                        'start_date': start_date,
                        'start_hour_range': start_hour_range,
                        'start_day_period': start_day_period,
                        'end_weekday_name': end_weekday_name,
                        'end_date': end_date,
                        'end_hour_range': end_hour_range,
                        'end_day_period': end_day_period,
                        'days_covered': days_covered,
                        'weekend_hours': weekend_hours,
                        'role': role,
                        'task': task,
                        'input_template': input_template,
                        'output_format': output_format,
                    }
                    
                    # Format input_template first
                    try:
                        formatted_input = input_template.format(**format_vars)
                        format_vars['input_template'] = formatted_input
                    except KeyError:
                        pass
                    
                    # Format output_format
                    try:
                        formatted_output = output_format.format(**format_vars)
                        format_vars['output_format'] = formatted_output
                    except KeyError:
                        pass
                    
                    # Format the main template
                    template = prompt_config.get("template", "")
                    prompt = template.format(**format_vars)
                    
                    self.logger.debug(f"Built base prompt from YAML for building {building_id}")
                    return prompt
                    
            except Exception as e:
                self.logger.warning(f"Failed to build prompt from YAML, falling back to legacy: {e}")
        
        # Fallback to legacy template
        if feature_data:
            time_period = PromptBuilder.format_time_range_header(feature_data, window_size)
        else:
            time_period = f"{window_size} hourly readings"
        
        return self.BASE_PROMPT_TEMPLATE.format(
            building_id=building_id,
            window_size=window_size,
            time_period=time_period,
            feature_context=feature_context.strip() if feature_context else "",
            meter_readings=formatted_readings
        )

    def _build_few_shot_prompt(
        self,
        building_id: int,
        window_size: int,
        formatted_readings: str,
        feature_context: str,
        few_shot_section: str,
        feature_data: Optional[Dict[str, Any]] = None,
        num_examples: int = 0
    ) -> str:
        """
        Build prompt with few-shot examples.
        
        Structure (following research best practices):
        1. Role definition
        2. Task description
        3. Input format specification
        4. Current input data (readings + features with time context)
        5. Few-shot examples (AFTER input, BEFORE output format)
        6. Output format specification
        """
        if self._yaml_available:
            prompt_data = self.loader.get_prompt("base", "few_shot")
            feature_data = feature_data or {}
            start_hour = int(feature_data.get("start_hour", 0))
            end_hour = int(feature_data.get("end_hour", 23))
            values = {
                "building_id": building_id,
                "window_size": window_size,
                "num_examples": num_examples,
                "feature_context": feature_context.strip(),
                "meter_readings": formatted_readings,
                "examples": few_shot_section,
                "start_weekday_name": feature_data.get("start_weekday_name", "Unknown"),
                "end_weekday_name": feature_data.get("end_weekday_name", "Unknown"),
                "start_date": feature_data.get("start_date", "Unknown"),
                "end_date": feature_data.get("end_date", "Unknown"),
                "start_hour_range": feature_data.get("start_hour_range", f"{start_hour:02d}:00"),
                "end_hour_range": feature_data.get("end_hour_range", f"{end_hour:02d}:00"),
            }
            rendered = self._render_yaml_prompt(prompt_data, values)
            if rendered:
                return rendered
        
        # Get time context from feature_data if available
        time_period_str = ""
        if feature_data:
            start_weekday = feature_data.get('start_weekday_name', 'Unknown')
            end_weekday = feature_data.get('end_weekday_name', start_weekday)
            start_hour = int(feature_data.get('start_hour', 0))
            end_hour = int(feature_data.get('end_hour', 23))
            start_date = feature_data.get('start_date', '')
            
            if start_weekday == end_weekday:
                time_period_str = f"\nTime Period: {start_weekday} {start_date}, Hour {start_hour}:00 to Hour {end_hour}:00"
            else:
                time_period_str = f"\nTime Period: {start_weekday} to {end_weekday}, Hour {start_hour}:00 to Hour {end_hour}:00"
        
        # Fallback: Structure examples AFTER input, BEFORE output format
        prompt_parts = []
        
        # 1. Role
        prompt_parts.append(
            "Role: You are an expert in building energy anomaly detection. "
            "Your job is to identify unusual consumption patterns in meter readings."
        )
        
        # 2. Task
        prompt_parts.append(
            f"\nTask: Given exactly {window_size} consecutive hourly meter readings for building {building_id}, "
            "classify each reading as normal (0) or anomalous (1)."
        )
        
        # 3. Input Format Specification
        prompt_parts.append(
            f"\n=== INPUT FORMAT ===\n"
            f"- Building ID: {building_id}\n"
            f"- Window Size: {window_size} consecutive hourly readings (index 0 to {window_size - 1})\n"
            f"- Each reading is in kWh (kilowatt-hours)\n"
            f"- Index 0 = first hour, Index {window_size - 1} = last hour"
        )
        
        # 4. Feature context (if any)
        if feature_context.strip():
            prompt_parts.append(f"\n{feature_context.strip()}")
        
        # 5. Current input data with time context
        if time_period_str:
            prompt_parts.append(f"\n=== METER READINGS ==={time_period_str}\nReadings (hourly kWh, {window_size} values):\n{formatted_readings}")
        else:
            prompt_parts.append(f"\n=== METER READINGS ===\nReadings (hourly kWh, {window_size} values):\n{formatted_readings}")
        
        # 6. Few-shot examples (AFTER input, showing how to analyze)
        if few_shot_section:
            prompt_parts.append(
                "\n\n=== REFERENCE EXAMPLES ===\n"
                "Below are examples showing correct classification patterns:\n"
                f"{few_shot_section}"
            )
        
        # 7. Output format
        prompt_parts.append(
            f"\n\n=== OUTPUT FORMAT ===\n"
            f"- Respond ONLY with a single JSON object (one line, no newlines)\n"
            f"- Keys must be exactly: \"building_{building_id}_status\"\n"
            f"- Value must be a list of exactly {window_size} integers (0 or 1)\n"
            f"- Index 0 corresponds to first reading, Index {window_size - 1} to last reading\n"
            f"- Do NOT include any explanations, text, or formatting outside the JSON object\n"
            f"- If uncertain about a position, return 0 for that position (prefer false-negative over false-positive)\n\n"
            f"Example output: {{\"building_{building_id}_status\": [0, 0, 0, ...{window_size} values total...]}}"
        )
        
        return "\n".join(prompt_parts)
    
    def _build_cot_prompt(
        self,
        building_id: int,
        window_size: int,
        formatted_readings: str,
        feature_context: str,
        few_shot_section: str,
        feature_data: Dict[str, Any],
        stats: Dict[str, float],
        selected_categories: Optional[List[str]] = None
    ) -> str:
        """Build a chain-of-thought prompt using bundled YAML template data."""
        
        # Build dynamic context-aware reasoning hints
        context_hints = ""
        if selected_categories:
            context_hints = self._build_context_reasoning_hints(
                selected_categories, feature_data, prompt_technique="chain_of_thought"
            )
        
        # Try to load from YAML first
        if self._yaml_available and self.loader:
            try:
                # Load cot_zero_shot from YAML
                yaml_data = self.loader._get_cached("chain_of_thought")
                prompt_config = yaml_data.get("cot_zero_shot", {})
                
                if prompt_config and "template" in prompt_config:
                    # Get template components
                    role = prompt_config.get("role", "")
                    task = prompt_config.get("task", "")
                    reasoning_steps = prompt_config.get("reasoning_steps", "")
                    input_template = prompt_config.get("input_template", "")
                    output_format = prompt_config.get("output_format", "")
                    
                    # Inject context-specific reasoning hints into reasoning_steps
                    if context_hints:
                        reasoning_steps = reasoning_steps.rstrip() + "\n\n    === CONTEXT-SPECIFIC ANALYSIS ===\n" + context_hints
                    
                    # Extract temporal context
                    last_index = window_size - 1
                    start_weekday_name = feature_data.get('start_weekday_name', 'Unknown')
                    start_date = feature_data.get('start_date', '')
                    start_hour_range = feature_data.get('start_hour_range', '00:00')
                    start_day_period = feature_data.get('start_day_period', 'Night')
                    end_weekday_name = feature_data.get('end_weekday_name', start_weekday_name)
                    end_date = feature_data.get('end_date', start_date)
                    end_hour_range = feature_data.get('end_hour_range', '23:00')
                    end_day_period = feature_data.get('end_day_period', 'Night')
                    days_covered = feature_data.get('days_covered', 1)
                    weekend_hours = feature_data.get('weekend_hours', 0)
                    building_anomaly_rate = feature_data.get('building_anomaly_rate', 0.05)
                    
                    # Format variables - include ALL variables used in YAML templates
                    format_vars = {
                        'building_id': building_id,
                        'window_size': window_size,
                        'last_index': last_index,
                        'window_size_plus_one': window_size + 1,  # Used in output format warnings
                        'meter_readings': formatted_readings,
                        'feature_context': feature_context.strip() if feature_context else "",
                        'start_weekday_name': start_weekday_name,
                        'start_date': start_date,
                        'start_hour_range': start_hour_range,
                        'start_day_period': start_day_period,
                        'end_weekday_name': end_weekday_name,
                        'end_date': end_date,
                        'end_hour_range': end_hour_range,
                        'end_day_period': end_day_period,
                        'days_covered': days_covered,
                        'weekend_hours': weekend_hours,
                        'min_reading': stats.get("min", 0),
                        'max_reading': stats.get("max", 0),
                        'median_reading': stats.get("median", 0),
                        'mean_reading': stats.get("mean", 0),
                        'std_reading': stats.get("std", 0),
                        'building_anomaly_rate': building_anomaly_rate,
                        'role': role,
                        'task': task,
                        'reasoning_steps': reasoning_steps,
                        'input_template': input_template,
                        'output_format': output_format,
                    }
                    
                    # Format input_template first
                    try:
                        formatted_input = input_template.format(**format_vars)
                        format_vars['input_template'] = formatted_input
                    except KeyError:
                        pass
                    
                    # Format output_format
                    try:
                        formatted_output = output_format.format(**format_vars)
                        format_vars['output_format'] = formatted_output
                    except KeyError:
                        pass
                    
                    # Format the main template
                    template = prompt_config.get("template", "")
                    prompt = template.format(**format_vars)
                    
                    self.logger.debug(f"Built CoT prompt from YAML for building {building_id}")
                    return prompt
                    
            except Exception as e:
                self.logger.warning(f"Failed to build CoT prompt from YAML, falling back to legacy: {e}")
        
        # Fallback to legacy template
        building_context = self._get_building_context(feature_data)
        environmental_context = self._get_environmental_context(feature_data)
        time_context = self._get_time_context(feature_data)
        
        try:
            return self.CHAIN_OF_THOUGHT_TEMPLATE.format(
                building_id=building_id,
                window_size=window_size,
                feature_context=feature_context.strip(),
                meter_readings=formatted_readings,
                min_reading=stats["min"],
                max_reading=stats["max"],
                median_reading=stats["median"],
                std_reading=stats["std"],
                building_context=building_context,
                environmental_context=environmental_context,
                time_context=time_context,
                few_shot_examples=few_shot_section,
                primary_use=feature_data.get('primary_use', 'Unknown'),
                start_hour=feature_data.get('start_hour', 0),
                end_hour=feature_data.get('end_hour', 23),
            )
        except KeyError:
            return self.CHAIN_OF_THOUGHT_TEMPLATE.format(
                building_id=building_id,
                window_size=window_size,
                feature_context=feature_context.strip(),
                meter_readings=formatted_readings,
                min_reading=stats["min"],
                max_reading=stats["max"],
                median_reading=stats["median"],
                std_reading=stats["std"],
            )
    
    def _build_reasoning_prompt(
        self,
        building_id: int,
        window_size: int,
        formatted_readings: str,
        feature_context: str,
        few_shot_section: str,
        variant: str,
        stats: Dict[str, float],
        feature_data: Optional[Dict[str, Any]] = None,
        meter_readings: Optional[List[float]] = None,
        building_anomaly_ratio: float = 0.0,
    ) -> str:
        """Build prompt for reasoning models (universal format)."""
        if self._yaml_available:
            prompt_data = self.loader.get_prompt(
                "reasoning", variant, with_few_shot=bool(few_shot_section)
            )
            feature_data = feature_data or {}
            meter_readings = meter_readings or []
            start_hour = int(feature_data.get("start_hour", 0))
            end_hour = int(feature_data.get("end_hour", 23))
            values = {
                "building_id": building_id,
                "window_size": window_size,
                "primary_use": feature_data.get("primary_use", "Unknown"),
                "start_weekday_name": feature_data.get("start_weekday_name", "Unknown"),
                "end_weekday_name": feature_data.get("end_weekday_name", "Unknown"),
                "start_date": feature_data.get("start_date", "Unknown"),
                "end_date": feature_data.get("end_date", "Unknown"),
                "start_hour_range": feature_data.get("start_hour_range", f"{start_hour:02d}:00"),
                "end_hour_range": feature_data.get("end_hour_range", f"{end_hour:02d}:00"),
                "start_day_period": feature_data.get("start_day_period", "Unknown"),
                "end_day_period": feature_data.get("end_day_period", "Unknown"),
                "weekend_hours": feature_data.get("weekend_hours", 0),
                "feature_context": feature_context.strip(),
                "meter_readings": formatted_readings,
                "indexed_readings": self.format_indexed_readings(meter_readings, feature_data),
                "examples": few_shot_section,
                "building_anomaly_rate": building_anomaly_ratio,
                "min_reading": stats["min"],
                "max_reading": stats["max"],
                "median_reading": stats["median"],
                "mean_reading": stats["mean"],
                "std_reading": stats["std"],
                "threshold_low": stats["median"] - 2 * stats["std"],
                "threshold_high": stats["median"] + 2 * stats["std"],
            }
            rendered = self._render_yaml_prompt(prompt_data, values)
            if rendered:
                return rendered

        return self.REASONING_TEMPLATE.format(
            building_id=building_id,
                window_size=window_size,
                feature_context=feature_context.strip(),
                meter_readings=formatted_readings,
        )
    
    def _build_multimodal_prompt(
        self,
        building_id: int,
        window_size: int,
        formatted_readings: str,
        feature_context: str,
        few_shot_section: str,
        stats: Dict[str, float],
        feature_data: Optional[Dict[str, Any]] = None,
        meter_readings: Optional[List[float]] = None,
    ) -> str:
        """Build prompt for multimodal/visual analysis."""
        if self._yaml_available:
            prompt_data = self.loader.get_prompt(
                "multimodal", "visual", with_few_shot=bool(few_shot_section)
            )
            feature_data = feature_data or {}
            meter_readings = meter_readings or []
            start_hour = int(feature_data.get("start_hour", 0))
            end_hour = int(feature_data.get("end_hour", 23))
            mean = stats["mean"]
            variability = stats["std"] / abs(mean) if mean else 0.0
            delta = meter_readings[-1] - meter_readings[0] if len(meter_readings) > 1 else 0.0
            if abs(delta) <= stats["std"]:
                trend = "relatively stable"
            elif delta > 0:
                trend = "increasing"
            else:
                trend = "decreasing"
            variability_label = "high" if variability >= 0.5 else "moderate" if variability >= 0.2 else "low"
            pattern_description = (
                f"Overall trend: {trend}. Variability: {variability_label} "
                f"(coefficient of variation {variability:.2f}). Pattern type: "
                f"{trend} trend with {variability_label} variability. "
                f"Observed range {stats['min']:.2f} to {stats['max']:.2f}; "
                f"median {stats['median']:.2f}. Review readings that depart sharply from this range."
            )
            values = {
                "building_id": building_id,
                "window_size": window_size,
                "primary_use": feature_data.get("primary_use", "Unknown"),
                "start_weekday_name": feature_data.get("start_weekday_name", "Unknown"),
                "end_weekday_name": feature_data.get("end_weekday_name", "Unknown"),
                "start_hour_range": feature_data.get("start_hour_range", f"{start_hour:02d}:00"),
                "end_hour_range": feature_data.get("end_hour_range", f"{end_hour:02d}:00"),
                "last_index": max(window_size - 1, 0),
                "feature_context": feature_context.strip(),
                "indexed_readings": self.format_indexed_readings(meter_readings, feature_data),
                "meter_readings": formatted_readings,
                "few_shot_examples": few_shot_section,
                "examples": few_shot_section,
                "pattern_description": pattern_description,
                "min_reading": stats["min"],
                "max_reading": stats["max"],
                "median_reading": stats["median"],
                "mean_reading": mean,
                "std_reading": stats["std"],
                "cv": variability,
                "trend_description": trend,
                "variability_description": f"{variability_label} variability",
                "pattern_type": f"{trend} trend with {variability_label} variability",
                "visual_features": pattern_description,
                "anomaly_indicators": "Inspect sharp spikes, drops, and departures from the typical range.",
            }
            rendered = self._render_yaml_prompt(prompt_data, values)
            if rendered:
                return rendered

        return self.BASE_PROMPT_TEMPLATE.format(
            building_id=building_id,
            window_size=window_size,
            time_period=f"{window_size} hourly readings",
            feature_context=feature_context.strip(),
            meter_readings=formatted_readings,
        )
    
    # HELPER METHODS
    
    @staticmethod
    def format_meter_readings(
        readings: List[float],
        max_display: int = 50,
        precision: int = 2
    ) -> str:
        """
        Format meter readings for prompt inclusion.
        
        Args:
            readings: List of meter readings
            max_display: Maximum readings to show before abbreviation
            precision: Decimal precision for values
            
        Returns:
            Formatted string representation
        """
        if len(readings) <= max_display:
            formatted = [f"{x:.{precision}f}" if isinstance(x, float) else str(x) for x in readings]
            return f"[{', '.join(formatted)}]"
        else:
            first_part = readings[:10]
            last_part = readings[-10:]
            first_formatted = [f"{x:.{precision}f}" if isinstance(x, float) else str(x) for x in first_part]
            last_formatted = [f"{x:.{precision}f}" if isinstance(x, float) else str(x) for x in last_part]
            # Use explicit marker instead of ellipsis to prevent model from copying
            return f"[{', '.join(first_formatted)}, <...{len(readings) - 20} values omitted...>, {', '.join(last_formatted)}]"
    
    @staticmethod
    def format_time_range_header(feature_data: Dict[str, Any], window_size: int) -> str:
        """
        Format a compact time-range header for the window (token-efficient).
        
        Example output: "Time Period: Monday 2016-01-01 from 00:00 to 23:00 (24 hourly readings)"
        
        Args:
            feature_data: Dict with temporal features
            window_size: Number of readings in window
            
        Returns:
            Compact time range string in natural language
        """
        start_day = feature_data.get('start_weekday_name', 'Unknown')
        end_day = feature_data.get('end_weekday_name', start_day)
        start_hour = int(feature_data.get('start_hour', 0))
        end_hour = int(feature_data.get('end_hour', 23))
        start_date = feature_data.get('start_date', '')
        
        # Format hours
        start_time = f"{start_hour:02d}:00"
        end_time = f"{end_hour:02d}:00"
        
        # Build compact header in natural language
        if start_day == end_day:
            if start_date:
                return f"Time Period: {start_day} {start_date} from {start_time} to {end_time} ({window_size} hourly readings)"
            return f"Time Period: {start_day} from {start_time} to {end_time} ({window_size} hourly readings)"
        else:
            if start_date:
                return f"Time Period: {start_day} {start_date} {start_time} to {end_day} {end_time} ({window_size} hourly readings)"
            return f"Time Period: {start_day} {start_time} to {end_day} {end_time} ({window_size} hourly readings)"
    
    @staticmethod
    def format_meter_readings_with_time(
        readings: List[float],
        feature_data: Dict[str, Any],
        precision: int = 2
    ) -> str:
        """
        Format meter readings with time context header.
        
        Args:
            readings: List of meter readings
            feature_data: Dict with temporal features (start_weekday_name, start_hour, end_hour, etc.)
            precision: Decimal precision for values
            
        Returns:
            Formatted string with time context header and readings
        """
        # Get temporal context from feature_data
        start_weekday = feature_data.get('start_weekday_name', 'Unknown')
        end_weekday = feature_data.get('end_weekday_name', start_weekday)
        start_hour = int(feature_data.get('start_hour', 0))
        end_hour = int(feature_data.get('end_hour', 23))
        start_date = feature_data.get('start_date', '')
        
        # Build time context header
        window_size = len(readings)
        if start_weekday == end_weekday:
            time_header = f"{start_weekday} {start_date}, Hour {start_hour}:00 to Hour {end_hour}:00 ({window_size} readings)"
        else:
            time_header = f"{start_weekday} to {end_weekday}, Hour {start_hour}:00 to Hour {end_hour}:00 ({window_size} readings)"
        
        # Format readings
        if window_size <= 50:
            formatted = [f"{x:.{precision}f}" if isinstance(x, float) else str(x) for x in readings]
            readings_str = f"[{', '.join(formatted)}]"
        else:
            first_part = readings[:10]
            last_part = readings[-10:]
            first_formatted = [f"{x:.{precision}f}" if isinstance(x, float) else str(x) for x in first_part]
            last_formatted = [f"{x:.{precision}f}" if isinstance(x, float) else str(x) for x in last_part]
            readings_str = f"[{', '.join(first_formatted)}, <...{window_size - 20} values omitted...>, {', '.join(last_formatted)}]"
        
        return f"Time Period: {time_header}\nReadings: {readings_str}"
    
    @staticmethod
    def format_indexed_readings(
        readings: List[float],
        feature_data: Dict[str, Any],
        precision: int = 2
    ) -> str:
        """
        Format meter readings with index-aware day/time context for each reading.
        
        Output format: Index | Day | Hour | kWh
        Example:
          0 | Mon | 00:00 | 45.32
          1 | Mon | 01:00 | 42.18
          ...
        
        Args:
            readings: List of meter readings
            feature_data: Dict with temporal features (timestamps, weekday_names, hours)
            precision: Decimal precision for values
            
        Returns:
            Formatted string with each reading on its own line with day/time context
        """
        window_size = len(readings)
        
        # Get temporal arrays if available
        timestamps = feature_data.get('timestamps', [])
        weekday_names = feature_data.get('weekday_names', [])
        hours = feature_data.get('hours', [])
        
        # If we have full temporal arrays, use them
        if len(weekday_names) == window_size and len(hours) == window_size:
            lines = []
            for i, reading in enumerate(readings):
                day = weekday_names[i][:3] if weekday_names[i] else '???'  # Mon, Tue, etc.
                hour = f"{int(hours[i]):02d}:00" if i < len(hours) else '??:00'
                value = f"{reading:.{precision}f}" if isinstance(reading, float) else str(reading)
                lines.append(f"  {i:3d} | {day} | {hour} | {value}")
            return "\n".join(lines)
        
        # Fallback: use start_hour and start_weekday to compute
        start_weekday = feature_data.get('start_weekday_name', 'Unknown')
        start_hour = int(feature_data.get('start_hour', 0))
        
        # Day names for cycling
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        try:
            start_day_idx = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'].index(start_weekday)
        except ValueError:
            start_day_idx = 0
        
        lines = []
        for i, reading in enumerate(readings):
            # Calculate hour and day for this index
            current_hour = (start_hour + i) % 24
            days_elapsed = (start_hour + i) // 24
            current_day_idx = (start_day_idx + days_elapsed) % 7
            
            day = day_names[current_day_idx]
            hour = f"{current_hour:02d}:00"
            value = f"{reading:.{precision}f}" if isinstance(reading, float) else str(reading)
            lines.append(f"  {i:3d} | {day} | {hour} | {value}")
        
        return "\n".join(lines)
    
    def _get_building_context(self, feature_data: Dict[str, Any]) -> str:
        """Get building context description."""
        primary_use = feature_data.get('primary_use', 'Unknown')
        square_feet = self._coerce_to_number(feature_data.get('square_feet', 0))
        year_built = int(self._coerce_to_number(feature_data.get('year_built', 0)))
        
        if square_feet > 0 and year_built > 0:
            return f"{primary_use} building of {int(square_feet):,} sq ft built in {year_built}"
        elif square_feet > 0:
            return f"{primary_use} building of {int(square_feet):,} sq ft"
        return f"{primary_use} building"
    
    def _get_environmental_context(self, feature_data: Dict[str, Any]) -> str:
        """Get environmental context description with full hourly temperature values."""
        # Try to get full temperature values first
        temp_values = feature_data.get('temperature_values', [])
        temp_values_str = feature_data.get('temperature_values_str', '')
        
        # Get wind summary stats
        wind_min = self._coerce_to_number(feature_data.get('wind_min', 0))
        wind_max = self._coerce_to_number(feature_data.get('wind_max', 0))
        
        if temp_values_str and temp_values_str != 'N/A':
            # Use full hourly values for temperature only
            return f"hourly temperatures: [{temp_values_str}], wind: {wind_min}-{wind_max} m/s"
        
        # Fallback to summary statistics
        temp_min = self._coerce_to_number(feature_data.get('temp_min', 0))
        temp_max = self._coerce_to_number(feature_data.get('temp_max', 0))
        
        if temp_min != temp_max:
            return f"temperature {temp_min}°C to {temp_max}°C, wind {wind_min}-{wind_max} m/s"
        return "stable weather conditions"
    
    def _get_time_context(self, feature_data: Dict[str, Any]) -> str:
        """Get time context description."""
        start_hour = feature_data.get('start_hour', 0)
        end_hour = feature_data.get('end_hour', 23)
        day_type = feature_data.get('day_type', 'weekday')
        return f"{day_type} hours {start_hour}-{end_hour}"
    
    @staticmethod
    def _coerce_to_number(value: Any, default: float = 0.0) -> float:
        """Coerce a value to a numeric scalar."""
        if value is None:
            return default
        
        try:
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, str):
                return float(value)
            if hasattr(value, 'iloc'):  # pandas Series
                return float(value.iloc[0])
            if isinstance(value, (list, tuple)) and value:
                return float(value[0])
            if isinstance(value, dict):
                for v in value.values():
                    if isinstance(v, (int, float)):
                        return float(v)
        except (ValueError, TypeError, IndexError):
            pass
        
        return default
    
    # FEATURE EXTRACTION
    
    @staticmethod
    def extract_feature_data(
        window_data: pd.DataFrame,
        selected_categories: List[str]
    ) -> Dict[str, Any]:
        """
        Extract feature data from window DataFrame for specific categories.
        
        4-Category Structure (57 columns total):
        - building_characteristics: 5 features
        - temporal: 12 features  
        - environmental: 15 features
        - engineered: 21 features (GTE values)
        
        Args:
            window_data: DataFrame with window data
            selected_categories: Categories to extract
            
        Returns:
            Dict with extracted feature values
        """
        feature_data = {}
        DAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        
        def safe_get(col: str, idx: int = 0, default: Any = 0):
            """Safely get a value from the DataFrame."""
            if col in window_data.columns and len(window_data) > idx:
                val = window_data[col].iloc[idx]
                return val if pd.notna(val) else default
            return default
        
        def safe_agg(col: str, agg: str = 'mean', default: float = 0):
            """Safely aggregate a column."""
            if col in window_data.columns:
                try:
                    if agg == 'mean':
                        return window_data[col].mean()
                    elif agg == 'min':
                        return window_data[col].min()
                    elif agg == 'max':
                        return window_data[col].max()
                    elif agg == 'sum':
                        return window_data[col].sum()
                except:
                    pass
            return default
        
        # ALWAYS extract basic temporal info for time period header (regardless of selected categories)
        # FIX: Include start_hour_range, start_day_period, end_hour_range, end_day_period
        # These are needed for the prompt time period header even when no feature categories are selected
        start_hour = safe_get('hour', 0, 0)
        end_hour = safe_get('hour', -1, 23)
        start_weekday = int(safe_get('weekday', 0, 0))
        end_weekday = int(safe_get('weekday', -1, start_weekday))
        
        # Get date range
        start_date = 'Unknown'
        end_date = 'Unknown'
        if 'timestamp' in window_data.columns and len(window_data) > 0:
            try:
                start_date = str(window_data['timestamp'].iloc[0])[:10]
                end_date = str(window_data['timestamp'].iloc[-1])[:10]
            except:
                pass
        
        # Count weekend hours (needed for prompt context)
        weekend_hours = 0
        if 'weekday' in window_data.columns:
            weekend_hours = sum(1 for w in window_data['weekday'] if w >= 5)
        
        # Days covered
        days_covered = 1
        if start_date != 'Unknown' and end_date != 'Unknown' and start_date != end_date:
            try:
                from datetime import datetime
                d1 = datetime.strptime(start_date, '%Y-%m-%d')
                d2 = datetime.strptime(end_date, '%Y-%m-%d')
                days_covered = (d2 - d1).days + 1
            except:
                days_covered = 1
        
        feature_data.update({
            'start_hour': start_hour,
            'end_hour': end_hour,
            'start_weekday': start_weekday,
            'end_weekday': end_weekday,
            'start_weekday_name': DAY_NAMES[start_weekday % 7],
            'end_weekday_name': DAY_NAMES[end_weekday % 7],
            'start_date': start_date,
            'end_date': end_date,
            # CRITICAL: These are needed for prompt time headers - always compute them!
            'start_hour_range': PromptBuilder._get_hour_range(start_hour),
            'end_hour_range': PromptBuilder._get_hour_range(end_hour),
            'start_day_period': PromptBuilder._get_day_period(start_hour),
            'end_day_period': PromptBuilder._get_day_period(end_hour),
            'weekend_hours': weekend_hours,
            'days_covered': days_covered,
        })
        
        for category in selected_categories:
            
            if category == 'building_characteristics':
                feature_data.update({
                    'primary_use': safe_get('primary_use', 0, 'Unknown'),
                    'square_feet': safe_get('square_feet', 0, 0),
                    'year_built': safe_get('year_built', 0, 0),
                    'floor_count': safe_get('floor_count', 0, 0),
                    'site_id': safe_get('site_id', 0, 0),
                })
            
            elif category == 'temporal':
                start_hour = safe_get('hour', 0, 0)
                end_hour = safe_get('hour', -1, 23)
                start_weekday = int(safe_get('weekday', 0, 0))
                end_weekday = int(safe_get('weekday', -1, 6))
                start_month = safe_get('month', 0, 1)
                
                MONTH_NAMES = ['January', 'February', 'March', 'April', 'May', 'June',
                               'July', 'August', 'September', 'October', 'November', 'December']
                
                # Count weekend and holiday hours
                weekend_hours = 0
                holiday_hours = 0
                if 'weekday' in window_data.columns:
                    weekend_hours = sum(1 for w in window_data['weekday'] if w >= 5)
                if 'is_holiday' in window_data.columns:
                    holiday_hours = int(window_data['is_holiday'].sum())
                
                # Get day periods covered
                day_periods_set = set()
                if 'hour' in window_data.columns:
                    for h in window_data['hour']:
                        day_periods_set.add(PromptBuilder._get_day_period(int(h)))
                day_periods_covered = ', '.join(sorted(day_periods_set)) if day_periods_set else 'Unknown'
                
                # Get date range
                start_date = 'Unknown'
                end_date = 'Unknown'
                if 'timestamp' in window_data.columns and len(window_data) > 0:
                    try:
                        start_date = str(window_data['timestamp'].iloc[0])[:10]
                        end_date = str(window_data['timestamp'].iloc[-1])[:10]
                    except:
                        pass
                
                # Get unique weekdays in window
                weekdays_in_window = 'Unknown'
                if 'weekday' in window_data.columns:
                    unique_weekdays = sorted(set(int(w) % 7 for w in window_data['weekday']))
                    weekdays_in_window = ', '.join([DAY_NAMES[w] for w in unique_weekdays])
                
                feature_data.update({
                    'start_hour': start_hour,
                    'end_hour': end_hour,
                    'start_weekday': start_weekday,
                    'end_weekday': end_weekday,
                    # Key names to match YAML template placeholders
                    'start_weekday_name': DAY_NAMES[start_weekday % 7],
                    'end_weekday_name': DAY_NAMES[end_weekday % 7],
                    'start_hour_range': PromptBuilder._get_hour_range(start_hour),
                    'end_hour_range': PromptBuilder._get_hour_range(end_hour),
                    'start_day_period': PromptBuilder._get_day_period(start_hour),
                    'end_day_period': PromptBuilder._get_day_period(end_hour),
                    'start_month': start_month,
                    'start_month_name': MONTH_NAMES[(int(start_month) - 1) % 12],
                    'start_year': safe_get('year', 0, 2016),
                    'is_holiday': safe_get('is_holiday', 0, 0),
                    'is_holiday_str': 'Yes' if safe_get('is_holiday', 0, 0) else 'No',
                    'is_weekend_str': 'Yes' if weekend_hours > 0 else 'No',
                    'weekend_hours_count': weekend_hours,
                    'holiday_hours_count': holiday_hours,
                    'window_size': len(window_data),
                    # Additional keys for YAML template
                    'day_periods_covered': day_periods_covered,
                    'start_date': start_date,
                    'end_date': end_date,
                    'weekdays_in_window': weekdays_in_window,
                    # Pre-computed temporal columns from dataset (if available)
                    'weekday_name': safe_get('weekday_name', 0, DAY_NAMES[start_weekday % 7]),
                    'hour_range': safe_get('hour_range', 0, PromptBuilder._get_hour_range(start_hour)),
                    'day_period': safe_get('day_period', 0, PromptBuilder._get_day_period(start_hour)),
                    'is_weekend': safe_get('is_weekend', 0, 1 if weekend_hours > 0 else 0),
                    # Cyclical encodings
                    'hour_sin': safe_agg('hour_x', 'mean', 0),
                    'hour_cos': safe_agg('hour_y', 'mean', 0),
                    'month_sin': safe_agg('month_x', 'mean', 0),
                    'month_cos': safe_agg('month_y', 'mean', 0),
                    'weekday_sin': safe_agg('weekday_x', 'mean', 0),
                    'weekday_cos': safe_agg('weekday_y', 'mean', 0),
                })
                
                # Add hourly arrays for index-aware formatting
                if 'weekday' in window_data.columns:
                    weekday_names_list = [DAY_NAMES[int(w) % 7] for w in window_data['weekday']]
                    feature_data['weekday_names'] = weekday_names_list
                if 'hour' in window_data.columns:
                    hours_list = [int(h) for h in window_data['hour']]
                    feature_data['hours'] = hours_list
                if 'timestamp' in window_data.columns:
                    timestamps_list = [str(t) for t in window_data['timestamp']]
                    feature_data['timestamps'] = timestamps_list
            
            elif category == 'environmental':
                # Get wind direction mode (most common direction)
                wind_dir_mode = 0
                if 'wind_direction' in window_data.columns:
                    try:
                        wind_dir_mode = float(window_data['wind_direction'].mode().iloc[0])
                    except:
                        wind_dir_mode = safe_agg('wind_direction', 'mean', 0)
                
                # Extract full hourly temperature values for the window
                temperature_values = []
                if 'air_temperature' in window_data.columns:
                    temperature_values = [round(float(t), 1) if pd.notna(t) else 0.0 
                                         for t in window_data['air_temperature'].tolist()]
                
                # TODO: Enable full hourly wind/cloud values later
                # # Extract full hourly wind speed values
                # wind_speed_values = []
                # if 'wind_speed' in window_data.columns:
                #     wind_speed_values = [round(float(w), 1) if pd.notna(w) else 0.0 
                #                         for w in window_data['wind_speed'].tolist()]
                # 
                # # Extract full hourly cloud coverage values
                # cloud_coverage_values = []
                # if 'cloud_coverage' in window_data.columns:
                #     cloud_coverage_values = [round(float(c), 0) if pd.notna(c) else 0.0 
                #                             for c in window_data['cloud_coverage'].tolist()]
                
                # Format temperature as readable string
                temp_values_str = ', '.join(f'{t}°C' for t in temperature_values) if temperature_values else 'N/A'
                # TODO: Enable these when full wind/cloud values are needed
                # wind_values_str = ', '.join(f'{w}' for w in wind_speed_values) if wind_speed_values else 'N/A'
                # cloud_values_str = ', '.join(f'{int(c)}%' for c in cloud_coverage_values) if cloud_coverage_values else 'N/A'
                
                feature_data.update({
                    # Full window temperature values (for detailed analysis)
                    'temperature_values': temperature_values,
                    'temperature_values_str': temp_values_str,
                    # TODO: Uncomment when enabling full wind/cloud arrays
                    # 'wind_speed_values': wind_speed_values,
                    # 'wind_speed_values_str': wind_values_str,
                    # 'cloud_coverage_values': cloud_coverage_values,
                    # 'cloud_coverage_values_str': cloud_values_str,
                    # Summary statistics
                    'temp_min': safe_agg('air_temperature', 'min', 0),
                    'temp_max': safe_agg('air_temperature', 'max', 0),
                    'temp_mean': safe_agg('air_temperature', 'mean', 0),
                    'wind_min': safe_agg('wind_speed', 'min', 0),
                    'wind_max': safe_agg('wind_speed', 'max', 0),
                    'wind_mean': safe_agg('wind_speed', 'mean', 0),
                    'wind_dir': safe_agg('wind_direction', 'mean', 0),
                    'wind_dir_mode': wind_dir_mode,
                    'cloud_min': safe_agg('cloud_coverage', 'min', 0),
                    'cloud_max': safe_agg('cloud_coverage', 'max', 0),
                    'cloud_mean': safe_agg('cloud_coverage', 'mean', 0),
                    'dew_min': safe_agg('dew_temperature', 'min', 0),
                    'dew_max': safe_agg('dew_temperature', 'max', 0),
                    'precip': safe_agg('precip_depth_1_hr', 'sum', 0),
                    'precip_total': safe_agg('precip_depth_1_hr', 'sum', 0),
                    'pressure': safe_agg('sea_level_pressure', 'mean', 0),
                    'pressure_mean': safe_agg('sea_level_pressure', 'mean', 0),
                    # 7-day lag features
                    'temp_lag7_mean': safe_agg('air_temperature_mean_lag7', 'mean', 0),
                    'temp_lag7_max': safe_agg('air_temperature_max_lag7', 'max', 0),
                    'temp_lag7_min': safe_agg('air_temperature_min_lag7', 'min', 0),
                    'temp_lag7_std': safe_agg('air_temperature_std_lag7', 'mean', 0),
                    # 73-day lag features
                    'temp_lag73_mean': safe_agg('air_temperature_mean_lag73', 'mean', 0),
                    'temp_lag73_max': safe_agg('air_temperature_max_lag73', 'max', 0),
                    'temp_lag73_min': safe_agg('air_temperature_min_lag73', 'min', 0),
                    'temp_lag73_std': safe_agg('air_temperature_std_lag73', 'mean', 0),
                })
            
            elif category == 'engineered':
                gte_columns = [
                    'gte_hour', 'gte_weekday', 'gte_month', 'gte_building_id',
                    'gte_primary_use', 'gte_site_id', 'gte_meter',
                    'gte_meter_hour', 'gte_meter_weekday', 'gte_meter_month',
                    'gte_meter_building_id', 'gte_meter_primary_use', 'gte_meter_site_id',
                    'gte_meter_building_id_hour', 'gte_meter_building_id_weekday', 
                    'gte_meter_building_id_month'
                ]
                for col in gte_columns:
                    feature_data[col] = safe_agg(col, 'mean', 0.0)
                
                # Building-specific pattern columns (weekday_hour interaction, etc.)
                building_pattern_columns = [
                    'weekday_hour', 'building_weekday_hour', 'building_weekday',
                    'building_month', 'building_hour', 'building_meter'
                ]
                for col in building_pattern_columns:
                    feature_data[col] = safe_agg(col, 'mean', 0.0)
                
                # Calculate expected consumption range from meter readings
                expected_min = 0.0
                expected_max = 0.0
                if 'meter_reading' in window_data.columns:
                    readings = window_data['meter_reading'].dropna()
                    if len(readings) > 0:
                        mean_reading = readings.mean()
                        std_reading = readings.std() if len(readings) > 1 else 0
                        expected_min = max(0, mean_reading - 2 * std_reading)
                        expected_max = mean_reading + 2 * std_reading
                
                feature_data['expected_min'] = expected_min
                feature_data['expected_max'] = expected_max
        
        return feature_data
    
    @staticmethod
    def _get_hour_range(hour: int) -> str:
        """Convert hour to specific time string (e.g., '11:00' or '22:00').
        
        Changed from bucket format ('6-12') to specific hour format for clarity.
        This helps LLMs understand the exact time window being analyzed.
        """
        return f"{int(hour):02d}:00"
    
    @staticmethod
    def _get_day_period(hour: int) -> str:
        """Convert hour to day period."""
        hour = int(hour)  # Ensure integer for comparison
        if 0 <= hour < 6:
            return "Night"
        elif 6 <= hour < 12:
            return "Morning"
        elif 12 <= hour < 18:
            return "Afternoon"
        else:
            return "Evening"
    
    # RESPONSE PARSING
    
    def parse_response(
        self,
        response: str,
        window_size: int,
        building_id: int,
        extract_reasoning: bool = True
    ) -> Dict[str, Any]:
        """
        Parse LLM response and extract predictions.
        
        Handles multiple response formats:
        - Direct JSON
        - Reasoning model output (<think> tags)
        - Markdown-wrapped JSON
        
        Args:
            response: Raw LLM response
            window_size: Expected number of predictions
            building_id: Building ID for JSON key lookup
            extract_reasoning: Whether to extract reasoning/thinking
            
        Returns:
            Dict with 'predictions', 'reasoning', 'success', 'error'
        """
        result = {
            "predictions": None,
            "reasoning": None,
            "success": False,
            "error": None,
        }
        
        # First, try using the loader's reasoning parser if available
        if self._yaml_available and extract_reasoning:
            parsed = self.loader.parse_reasoning_response(response, extract_thinking=True)
            if parsed.get("parse_success"):
                predictions = parsed.get("predictions")
                if predictions and len(predictions) == window_size:
                    result["predictions"] = predictions
                    result["reasoning"] = parsed.get("thinking")
                    result["success"] = True
                    return result
        
        # Fallback: manual parsing
        # Extract JSON from response
        json_str = self._extract_json(response)
        
        if json_str:
            try:
                data = json.loads(json_str)
                
                # Look for building_X_status key
                expected_key = f"building_{building_id}_status"
                
                if expected_key in data:
                    predictions = data[expected_key]
                else:
                    # Try to find any status key
                    for key, value in data.items():
                        if "_status" in key and isinstance(value, list):
                            predictions = value
                            break
                    else:
                        result["error"] = "No status key found in response"
                        return result
                
                # Validate predictions
                if isinstance(predictions, list):
                    if len(predictions) == window_size:
                        # Ensure all values are 0 or 1
                        predictions = [1 if v else 0 for v in predictions]
                        result["predictions"] = predictions
                        result["success"] = True
                    else:
                        result["error"] = f"Expected {window_size} predictions, got {len(predictions)}"
                else:
                    result["error"] = "Predictions not a list"
                    
            except json.JSONDecodeError as e:
                result["error"] = f"JSON parse error: {e}"
        else:
            result["error"] = "No JSON found in response"
        
        # Extract reasoning if present
        if extract_reasoning:
            result["reasoning"] = self._extract_reasoning(response)
        
        return result
    
    def _extract_json(self, text: str) -> Optional[str]:
        """Extract JSON from text, handling various formats."""
        # Remove code blocks
        text = re.sub(r'```(?:json)?\n?', '', text)
        text = text.replace('```', '')
        
        # Try to find JSON object
        patterns = [
            r'\{[^{}]*"building_\d+_status"\s*:\s*\[[^\]]+\][^{}]*\}',
            r'\{[^{}]*"status"\s*:\s*\[[^\]]+\][^{}]*\}',
            r'\{[^{}]+\}',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                return match.group(0)
        
        return None
    
    def _extract_reasoning(self, text: str) -> Optional[str]:
        """Extract reasoning/thinking from response."""
        # Check for <think> tags
        think_match = re.search(r'<think>(.*?)</think>', text, re.DOTALL | re.IGNORECASE)
        if think_match:
            return think_match.group(1).strip()
        
        # Check for markdown thinking
        md_match = re.search(r'\*\*Thinking[:\*]*\*\*\s*(.*?)(?=\*\*|```|$)', text, re.DOTALL | re.IGNORECASE)
        if md_match:
            return md_match.group(1).strip()
        
        return None
    
    # UTILITY METHODS
    
    def get_available_techniques(self) -> List[str]:
        """Get list of available prompt techniques."""
        if self._yaml_available:
            techniques = self.loader.prompt_techniques
            return [t.get("name") for t in techniques]
        return ["base", "chain_of_thought", "reasoning"]
    
    def get_feature_combinations(self) -> List[Dict[str, Any]]:
        """Get all feature combinations for ablation study."""
        if self._yaml_available:
            return self.loader.feature_combinations
        return [
            {"id": "none", "categories": []},
            {"id": "building", "categories": ["building_characteristics"]},
            {"id": "temporal", "categories": ["temporal"]},
            {"id": "environmental", "categories": ["environmental"]},
            {"id": "engineered", "categories": ["engineered"]},
            {"id": "all", "categories": ["building_characteristics", "temporal", "environmental", "engineered"]},
        ]
    
    def clear_cache(self):
        """Clear the prompt cache."""
        self._prompt_cache.clear()
    
    def reload_config(self):
        """Reload configuration from YAML files."""
        if self.loader:
            self.loader.reload()
            self.category_templates = self.loader.get_all_category_templates()


# CONVENIENCE FUNCTIONS

def create_prompt_builder(config_dir: Optional[str] = None) -> PromptBuilder:
    """Create a new PromptBuilder instance."""
    return PromptBuilder(config_dir=config_dir)


def build_simple_prompt(
    building_id: int,
    meter_readings: List[float],
    window_size: int,
    technique: str = "base"
) -> str:
    """Quick function to build a simple prompt without feature context."""
    builder = PromptBuilder()
    return builder.build_prompt(
        building_id=building_id,
        meter_readings=meter_readings,
        selected_categories=[],
        window_size=window_size,
        prompt_technique=technique
    )
