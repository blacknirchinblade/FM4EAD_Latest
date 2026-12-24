#!/usr/bin/env python3
"""
LLM Experiment Configuration Module
====================================

Centralized configuration for all LLM anomaly detection experiments.
Provides model configurations, feature categories, and experiment parameters.

Author: Ganesh
Affiliation: Edge Intelligence Lab, IISc
Date: January 2026
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum
import json


# ============================================================================
# ENUMS AND CONSTANTS
# ============================================================================

class ModelSize(Enum):
    """Model size categories for ablation analysis"""
    TINY = "tiny"       # < 1GB
    SMALL = "small"     # 1-3GB  
    MEDIUM = "medium"   # 3-6GB
    LARGE = "large"     # 6-15GB
    XLARGE = "xlarge"   # 15-25GB


class FeatureMode(Enum):
    """Feature injection modes for ablation study"""
    NONE = "no_features"           # Only meter readings (baseline)
    MINIMAL = "minimal_features"   # Building meta + temporal only
    STANDARD = "standard_features" # Building + temporal + environmental
    FULL = "all_features"          # All available features


class PromptTechnique(Enum):
    """Prompt engineering techniques"""
    BASE = "base"
    CHAIN_OF_THOUGHT = "chain_of_thought"
    REASONING = "reasoning"        # Universal reasoning prompt for <think> models
    MULTIMODAL = "multimodal"      # Future: Multimodal prompt support
    FEW_SHOT = "few_shot"          # Few-shot examples from YAML config


# ============================================================================
# TEMPERATURE CONFIGURATION
# ============================================================================
# Temperature settings:
# - Base prompts (0.1): Near-deterministic for consistent classification
# - CoT prompts (0.2): Slightly higher to allow reasoning exploration
# - Temperature decreases with retries for more deterministic fallback behavior

TEMPERATURE_BASE = 0.1           # Default temperature for base prompts (classification)
TEMPERATURE_COT = 0.2            # Default temperature for Chain-of-Thought (allows reasoning)
TEMPERATURE_DECAY_PER_RETRY = 0.03  # Gradual decay per retry (5 retries: 0.2 -> 0.05)
TEMPERATURE_MIN = 0.0            # Minimum temperature floor


def get_temperature(prompt_technique: PromptTechnique = PromptTechnique.BASE) -> float:
    """Get recommended temperature based on prompt technique"""
    if prompt_technique == PromptTechnique.CHAIN_OF_THOUGHT:
        return TEMPERATURE_COT
    return TEMPERATURE_BASE


# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

@dataclass
class ModelConfig:
    """Configuration for a single LLM model"""
    name: str
    size_gb: float
    size_category: ModelSize
    is_reasoning: bool
    max_context: int = 8192       # Maximum context window
    recommended_temp: float = TEMPERATURE_BASE  # Recommended temperature (0.2 default)
    notes: str = ""                # Additional notes for documentation
    
    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'size_gb': self.size_gb,
            'size_category': self.size_category.value,
            'is_reasoning': self.is_reasoning,
            'max_context': self.max_context,
            'recommended_temp': self.recommended_temp,
            'notes': self.notes
        }


# Complete model registry with all 15 models
MODEL_REGISTRY: Dict[str, ModelConfig] = {
    # Tiny models (< 1GB)
    'qwen2.5:0.5b': ModelConfig(
        name='qwen2.5:0.5b', size_gb=0.4, size_category=ModelSize.TINY,
        is_reasoning=False, notes="Smallest model, may struggle with exact length arrays"
    ),
    
    # Small models (1-3GB)
    'llama3.2:latest': ModelConfig(
        name='llama3.2:latest', size_gb=2.0, size_category=ModelSize.SMALL,
        is_reasoning=False, notes="Lightweight Llama variant"
    ),
    'phi3:latest': ModelConfig(
        name='phi3:latest', size_gb=2.2, size_category=ModelSize.SMALL,
        is_reasoning=False, notes="Microsoft Phi-3, good at structured output"
    ),
    'gemma3:4b': ModelConfig(
        name='gemma3:4b', size_gb=3.3, size_category=ModelSize.SMALL,
        is_reasoning=False, notes="Google Gemma 3, 4B parameters"
    ),
    
    # Medium models (3-6GB)
    'mistral:latest': ModelConfig(
        name='mistral:latest', size_gb=4.4, size_category=ModelSize.MEDIUM,
        is_reasoning=False, notes="Strong general-purpose model"
    ),
    'llama3:8b': ModelConfig(
        name='llama3:8b', size_gb=4.7, size_category=ModelSize.MEDIUM,
        is_reasoning=False, notes="Standard Llama 3 8B"
    ),
    'llama3:latest': ModelConfig(
        name='llama3:latest', size_gb=4.7, size_category=ModelSize.MEDIUM,
        is_reasoning=False, notes="Latest Llama 3 release"
    ),
    'llama3.1:latest': ModelConfig(
        name='llama3.1:latest', size_gb=4.9, size_category=ModelSize.MEDIUM,
        is_reasoning=False, notes="Llama 3.1 with improvements"
    ),
    'deepseek-r1:8b': ModelConfig(
        name='deepseek-r1:8b', size_gb=5.2, size_category=ModelSize.MEDIUM,
        is_reasoning=True, notes="DeepSeek R1 reasoning model, uses <think> tags"
    ),
    
    # Large models (6-15GB)
    'gemma3:12b': ModelConfig(
        name='gemma3:12b', size_gb=8.1, size_category=ModelSize.LARGE,
        is_reasoning=False, notes="Google Gemma 3, 12B parameters"
    ),
    'phi4-reasoning:14b': ModelConfig(
        name='phi4-reasoning:14b', size_gb=11.0, size_category=ModelSize.LARGE,
        is_reasoning=True, notes="Microsoft Phi-4 reasoning variant"
    ),
    'mistral-small:latest': ModelConfig(
        name='mistral-small:latest', size_gb=14.0, size_category=ModelSize.LARGE,
        is_reasoning=False, notes="Mistral Small (22B params)"
    ),
    
    # XLarge models (15-25GB)
    'gemma3:27b': ModelConfig(
        name='gemma3:27b', size_gb=17.0, size_category=ModelSize.XLARGE,
        is_reasoning=False, notes="Google Gemma 3, 27B parameters"
    ),
    'deepseek-r1:32b': ModelConfig(
        name='deepseek-r1:32b', size_gb=19.0, size_category=ModelSize.XLARGE,
        is_reasoning=True, notes="DeepSeek R1 32B reasoning model"
    ),
    'qwen2.5:32b': ModelConfig(
        name='qwen2.5:32b', size_gb=19.0, size_category=ModelSize.XLARGE,
        is_reasoning=False, notes="Qwen 2.5 32B, strong multilingual"
    ),
}


def get_models_by_size(size_category: ModelSize) -> List[str]:
    """Get all models of a specific size category"""
    return [name for name, config in MODEL_REGISTRY.items() 
            if config.size_category == size_category]


def get_all_model_names() -> List[str]:
    """Get all model names sorted by size"""
    return sorted(MODEL_REGISTRY.keys(), key=lambda x: MODEL_REGISTRY[x].size_gb)


def get_reasoning_models() -> List[str]:
    """Get all reasoning models"""
    return [name for name, config in MODEL_REGISTRY.items() if config.is_reasoning]


# ============================================================================
# FEATURE CONFIGURATION
# ============================================================================

# Complete feature categorization (57 columns total):
# 
# CORE COLUMNS (4) - Not features, used for data management:
#   building_id, timestamp, meter_reading, anomaly
#
# CATEGORY 1: Building Characteristics (5 features)
#   site_id, primary_use*, square_feet, year_built, floor_count
#   *primary_use is categorical string
#
# CATEGORY 2: Temporal Features (12 features)  
#   hour, weekday, month, year, weekday_hour*, 
#   hour_x, hour_y, month_x, month_y, weekday_x, weekday_y, is_holiday
#   *weekday_hour is categorical string
#
# CATEGORY 3: Environmental Features (15 features)
#   air_temperature, cloud_coverage, dew_temperature, precip_depth_1_hr,
#   sea_level_pressure, wind_direction, wind_speed,
#   air_temperature_mean_lag7, air_temperature_max_lag7, 
#   air_temperature_min_lag7, air_temperature_std_lag7,
#   air_temperature_mean_lag73, air_temperature_max_lag73,
#   air_temperature_min_lag73, air_temperature_std_lag73
#
# CATEGORY 4: Engineered Features (21 features)
#   Categorical keys (5): building_weekday_hour*, building_weekday*, 
#                         building_month*, building_hour*, building_meter*
#   GTE values (16): gte_hour, gte_weekday, gte_month, gte_building_id,
#                    gte_primary_use, gte_site_id, gte_meter, gte_meter_hour,
#                    gte_meter_weekday, gte_meter_month, gte_meter_building_id,
#                    gte_meter_primary_use, gte_meter_site_id,
#                    gte_meter_building_id_hour, gte_meter_building_id_weekday,
#                    gte_meter_building_id_month
#   *These are categorical string identifiers used for GTE grouping

# Feature categories for prompt builder - simplified 4 categories + all
FEATURE_CATEGORY_MAPPING = {
    FeatureMode.NONE: [],  # No features - just meter readings (baseline)
    
    FeatureMode.MINIMAL: [
        'building_characteristics',  # Category 1: site_id, primary_use, square_feet, year_built, floor_count
    ],
    
    FeatureMode.STANDARD: [
        'building_characteristics',  # Category 1
        'temporal',                  # Category 2: hour, weekday, month, year, cyclical encodings, is_holiday
        'environmental',             # Category 3: weather + lag features
    ],
    
    FeatureMode.FULL: [
        'building_characteristics',  # Category 1: 5 features
        'temporal',                  # Category 2: 12 features
        'environmental',             # Category 3: 15 features
        'engineered',                # Category 4: 21 features (GTE values)
    ]
}


def get_feature_categories(mode: FeatureMode) -> List[str]:
    """Get feature categories for a given mode"""
    return FEATURE_CATEGORY_MAPPING.get(mode, [])


# ============================================================================
# EXPERIMENT CONFIGURATION
# ============================================================================

@dataclass
class ExperimentConfig:
    """Configuration for a complete experiment run"""
    # Experiment identification
    name: str
    description: str = ""
    
    # Model selection
    models: List[str] = field(default_factory=lambda: get_all_model_names())
    
    # Feature modes to test
    feature_modes: List[FeatureMode] = field(default_factory=lambda: [
        FeatureMode.NONE, FeatureMode.FULL
    ])
    
    # Prompt technique
    prompt_technique: PromptTechnique = PromptTechnique.BASE
    
    # Data configuration
    num_buildings: int = 96
    windows_per_building: int = 10
    window_size: int = 24
    min_anomaly_ratio: float = 0.01  # Minimum anomaly ratio to include window
    random_seed: int = 42
    
    # Execution configuration
    workers_per_model: int = 1
    max_retries: int = 5
    timeout_per_window: int = 300  # seconds
    
    # Output configuration
    save_predictions: bool = True
    save_raw_responses: bool = False
    verbose_logging: bool = True
    
    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'description': self.description,
            'models': self.models,
            'feature_modes': [fm.value for fm in self.feature_modes],
            'prompt_technique': self.prompt_technique.value,
            'num_buildings': self.num_buildings,
            'windows_per_building': self.windows_per_building,
            'window_size': self.window_size,
            'min_anomaly_ratio': self.min_anomaly_ratio,
            'random_seed': self.random_seed,
            'workers_per_model': self.workers_per_model,
            'max_retries': self.max_retries,
            'timeout_per_window': self.timeout_per_window,
            'save_predictions': self.save_predictions,
            'save_raw_responses': self.save_raw_responses,
            'verbose_logging': self.verbose_logging,
        }
    
    def save(self, filepath: str):
        """Save configuration to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'ExperimentConfig':
        """Load configuration from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        return cls(
            name=data['name'],
            description=data.get('description', ''),
            models=data.get('models', get_all_model_names()),
            feature_modes=[FeatureMode(fm) for fm in data.get('feature_modes', ['no_features', 'all_features'])],
            prompt_technique=PromptTechnique(data.get('prompt_technique', 'base')),
            num_buildings=data.get('num_buildings', 96),
            windows_per_building=data.get('windows_per_building', 10),
            window_size=data.get('window_size', 24),
            min_anomaly_ratio=data.get('min_anomaly_ratio', 0.01),
            random_seed=data.get('random_seed', 42),
            workers_per_model=data.get('workers_per_model', 1),
            max_retries=data.get('max_retries', 5),
            timeout_per_window=data.get('timeout_per_window', 300),
            save_predictions=data.get('save_predictions', True),
            save_raw_responses=data.get('save_raw_responses', False),
            verbose_logging=data.get('verbose_logging', True),
        )


# Pre-defined experiment configurations
QUICK_TEST_CONFIG = ExperimentConfig(
    name="quick_test",
    description="Quick validation test with 3 buildings, 3 windows, subset of models",
    models=['llama3:8b', 'mistral:latest', 'deepseek-r1:8b'],
    feature_modes=[FeatureMode.NONE, FeatureMode.FULL],
    num_buildings=3,
    windows_per_building=3,
    min_anomaly_ratio=0.01,
)

MODEL_SCREENING_CONFIG = ExperimentConfig(
    name="model_screening",
    description="Screen all models with limited data to identify top performers",
    models=get_all_model_names(),
    feature_modes=[FeatureMode.NONE, FeatureMode.FULL],
    num_buildings=10,
    windows_per_building=5,
    min_anomaly_ratio=0.02,  # Require some anomalies
)

FULL_ABLATION_CONFIG = ExperimentConfig(
    name="full_ablation",
    description="Full ablation study for paper - 96 buildings, all windows",
    models=get_all_model_names(),
    feature_modes=[FeatureMode.NONE, FeatureMode.FULL],
    num_buildings=96,
    windows_per_building=-1,  # All available windows
    min_anomaly_ratio=0.0,
)


if __name__ == "__main__":
    # Print configuration summary
    print("=" * 80)
    print("LLM Experiment Configuration Summary")
    print("=" * 80)
    
    print(f"\nTotal Models: {len(MODEL_REGISTRY)}")
    for size in ModelSize:
        models = get_models_by_size(size)
        print(f"  {size.value}: {len(models)} models - {models}")
    
    print(f"\nReasoning Models: {get_reasoning_models()}")
    
    print(f"\nFeature Modes:")
    for mode in FeatureMode:
        categories = get_feature_categories(mode)
        print(f"  {mode.value}: {len(categories)} categories - {categories}")
    
    print(f"\nPre-defined Configs:")
    print(f"  - QUICK_TEST_CONFIG: {QUICK_TEST_CONFIG.num_buildings} buildings, {QUICK_TEST_CONFIG.windows_per_building} windows")
    print(f"  - MODEL_SCREENING_CONFIG: {MODEL_SCREENING_CONFIG.num_buildings} buildings, {MODEL_SCREENING_CONFIG.windows_per_building} windows")
    print(f"  - FULL_ABLATION_CONFIG: {FULL_ABLATION_CONFIG.num_buildings} buildings, all windows")
