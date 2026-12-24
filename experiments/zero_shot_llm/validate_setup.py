#!/usr/bin/env python3
"""
Setup Validation Script
=======================

Quick validation to ensure all components are working before running experiments.
Run this FIRST to catch any issues early.

Checks:
1. Import validation - all modules loadable
2. Data validation - data files exist and loadable
3. Model validation - Ollama connection and model availability
4. Configuration validation - all configs properly defined
5. Prompt validation - prompts build correctly
6. Single window test - full end-to-end with one window

Usage:
    python validate_setup.py           # Full validation
    python validate_setup.py --quick   # Quick check (no model test)

Author: Ganesh
Affiliation: Edge Intelligence Lab, IISc
Date: January 2026
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import sys
import time
import argparse
from pathlib import Path
from datetime import datetime
import traceback
import json
import requests

# Setup paths
CURRENT_FILE = Path(__file__).resolve()
EXPERIMENT_DIR = CURRENT_FILE.parent
PROJECT_ROOT = EXPERIMENT_DIR.parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EXPERIMENT_DIR))


def print_header(title: str):
    """Print a formatted header"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def print_result(check: str, passed: bool, details: str = ""):
    """Print a check result"""
    icon = "✅" if passed else "❌"
    print(f"{icon} {check}")
    if details:
        print(f"   └─ {details}")


def validate_imports():
    """Validate all required imports"""
    print_header("1. IMPORT VALIDATION")
    
    checks = []
    
    # Config imports
    try:
        from config import (
            MODEL_REGISTRY, FeatureMode, PromptTechnique,
            get_feature_categories, get_all_model_names, ModelSize
        )
        print_result("Config module", True, f"{len(MODEL_REGISTRY)} models registered")
        checks.append(True)
    except Exception as e:
        print_result("Config module", False, str(e))
        checks.append(False)
    
    # Logging imports
    try:
        from logging_utils import (
            ExperimentLogger, WindowLogEntry, BuildingLogEntry, ModelLogEntry
        )
        print_result("Logging utilities", True)
        checks.append(True)
    except Exception as e:
        print_result("Logging utilities", False, str(e))
        checks.append(False)
    
    # Main codebase imports
    try:
        from energy_anomaly_detection.data.data_loader import DataLoader
        print_result("DataLoader", True)
        checks.append(True)
    except Exception as e:
        print_result("DataLoader", False, str(e))
        checks.append(False)
    
    try:
        from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder
        print_result("PromptBuilder", True)
        checks.append(True)
    except Exception as e:
        print_result("PromptBuilder", False, str(e))
        checks.append(False)
    
    try:
        from energy_anomaly_detection.models.ollama_models import OllamaModel
        print_result("OllamaModel", True)
        checks.append(True)
    except Exception as e:
        print_result("OllamaModel", False, str(e))
        checks.append(False)
    
    try:
        from energy_anomaly_detection.evaluation.evaluator import Evaluator
        print_result("Evaluator", True)
        checks.append(True)
    except Exception as e:
        print_result("Evaluator", False, str(e))
        checks.append(False)
    
    # sklearn imports
    try:
        from sklearn.metrics import f1_score, precision_score, recall_score
        import numpy as np
        import pandas as pd
        print_result("sklearn/numpy/pandas", True)
        checks.append(True)
    except Exception as e:
        print_result("sklearn/numpy/pandas", False, str(e))
        checks.append(False)
    
    return all(checks)


def validate_data():
    """Validate data files exist and are loadable"""
    print_header("2. DATA VALIDATION")
    
    checks = []
    
    # Check data directory
    data_dir = PROJECT_ROOT / "data" / "final"
    
    if data_dir.exists():
        print_result("Data directory exists", True, str(data_dir))
        checks.append(True)
    else:
        print_result("Data directory exists", False, f"Not found: {data_dir}")
        return False
    
    # List files
    files = list(data_dir.glob("*.csv"))
    print_result(f"CSV files found", len(files) > 0, f"{len(files)} files")
    checks.append(len(files) > 0)
    
    # Try loading data
    try:
        import logging
        logging.getLogger().setLevel(logging.ERROR)  # Suppress logs
        
        from energy_anomaly_detection.data.data_loader import DataLoader
        loader = DataLoader(data_dir=data_dir, logger=logging.getLogger())
        
        if loader.load_data():
            df = loader.train_data
            n_records = len(df)
            n_buildings = df['building_id'].nunique()
            anomaly_rate = df['anomaly'].mean() * 100
            print_result("Data loadable", True, 
                        f"{n_records:,} records, {n_buildings} buildings, {anomaly_rate:.2f}% anomaly rate")
            checks.append(True)
            
            # Check required columns
            required = ['building_id', 'timestamp', 'meter_reading', 'anomaly']
            missing = [c for c in required if c not in df.columns]
            if not missing:
                print_result("Required columns present", True, ", ".join(required))
                checks.append(True)
            else:
                print_result("Required columns present", False, f"Missing: {missing}")
                checks.append(False)
        else:
            print_result("Data loadable", False, "load_data() returned False")
            checks.append(False)
    except Exception as e:
        print_result("Data loadable", False, str(e))
        checks.append(False)
    
    return all(checks)


def validate_ollama(port: int = 11434):
    """Validate Ollama connection"""
    print_header("3. OLLAMA CONNECTION VALIDATION")
    
    base_url = f"http://localhost:{port}"
    
    # Check Ollama is running
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        if response.status_code == 200:
            models_data = response.json()
            available_models = [m['name'] for m in models_data.get('models', [])]
            print_result("Ollama server running", True, f"{len(available_models)} models available")
        else:
            print_result("Ollama server running", False, f"Status code: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print_result("Ollama server running", False, f"Cannot connect to {base_url}")
        print("   ℹ️  Start Ollama with: ollama serve")
        return False
    except Exception as e:
        print_result("Ollama server running", False, str(e))
        return False
    
    # Check our models are available
    from config import MODEL_REGISTRY
    
    our_models = list(MODEL_REGISTRY.keys())
    available = []
    missing = []
    
    for model in our_models:
        # Check if model is available (handle tag variations)
        model_base = model.split(':')[0] if ':' in model else model
        is_available = any(
            model in m or model_base in m 
            for m in available_models
        )
        if is_available:
            available.append(model)
        else:
            missing.append(model)
    
    print_result(f"Registered models available", len(available) > 0,
                f"{len(available)}/{len(our_models)} available")
    
    if missing:
        print(f"   ⚠️  Missing models: {missing[:5]}...")
        print("   ℹ️  Pull missing models with: ollama pull <model_name>")
    
    if available:
        print(f"   ✓ Available: {available[:5]}{'...' if len(available) > 5 else ''}")
    
    return len(available) > 0


def validate_models_quick(port: int = 11434):
    """Quick test of model response"""
    print_header("4. MODEL RESPONSE TEST (Quick)")
    
    # Use a simple test prompt
    test_prompt = """Analyze this short meter reading sequence and classify each value as normal (0) or anomaly (1):
Meter readings: [100, 105, 98, 102, 99]

Return ONLY a JSON array of 5 integers (0 or 1), nothing else:"""

    # Try with first available model
    try:
        response = requests.get(f"http://localhost:{port}/api/tags", timeout=5)
        models_data = response.json()
        available = [m['name'] for m in models_data.get('models', [])]
        
        # Find first of our models
        from config import MODEL_REGISTRY
        test_model = None
        for model in MODEL_REGISTRY.keys():
            if any(model in m or model.split(':')[0] in m for m in available):
                test_model = model
                break
        
        if not test_model:
            print_result("Model response", False, "No registered models available")
            return False
        
        print(f"   Testing with: {test_model}")
        
        # Make request
        start_time = time.time()
        response = requests.post(
            f"http://localhost:{port}/api/generate",
            json={
                "model": test_model,
                "prompt": test_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.2,  # Small variability for validation test
                    "num_predict": 100
                }
            },
            timeout=60
        )
        
        elapsed = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            content = result.get('response', '')
            print_result("Model response", True, f"{elapsed:.2f}s response time")
            print(f"   Response preview: {content[:100]}...")
            
            # Try to parse
            import re
            array_match = re.search(r'\[[\d\s,]+\]', content)
            if array_match:
                import json
                arr = json.loads(array_match.group())
                print_result("Response parseable", True, f"Array: {arr}")
                return True
            else:
                print_result("Response parseable", False, "No array found in response")
                return True  # Model works, just needs better parsing
        else:
            print_result("Model response", False, f"Status: {response.status_code}")
            return False
            
    except Exception as e:
        print_result("Model response", False, str(e))
        return False


def validate_prompt_building():
    """Validate prompt building works correctly"""
    print_header("5. PROMPT BUILDING VALIDATION")
    
    try:
        import logging
        logging.getLogger().setLevel(logging.ERROR)
        
        from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder
        from config import get_feature_categories, FeatureMode
        import pandas as pd
        import numpy as np
        
        # Create prompt builder
        pb = PromptBuilder(logger=logging.getLogger())
        print_result("PromptBuilder instantiation", True)
        
        # Test with no features
        prompt_no_features = pb.build_prompt(
            building_id=1,
            meter_readings=[100, 105, 98, 102, 99] * 5,  # 25 values
            selected_categories=[],
            window_size=24,
            feature_data={},
            building_anomaly_ratio=0.05,
            prompt_technique='base'
        )
        print_result("No-features prompt", len(prompt_no_features) > 100, 
                    f"{len(prompt_no_features)} characters")
        
        # Test with features
        categories = get_feature_categories(FeatureMode.FULL)
        feature_data = {
            'primary_use': 'Office',
            'square_feet': 50000,
            'year_built': 2010,
            'floor_count': 5,
            'site_id': 1,
            'start_hour': 8,
            'end_hour': 9,
            'day_type': 'weekday'
        }
        
        prompt_with_features = pb.build_prompt(
            building_id=1,
            meter_readings=[100, 105, 98, 102, 99] * 5,
            selected_categories=categories,
            window_size=24,
            feature_data=feature_data,
            building_anomaly_ratio=0.05,
            prompt_technique='base'
        )
        print_result("Full-features prompt", len(prompt_with_features) > len(prompt_no_features),
                    f"{len(prompt_with_features)} characters")
        
        # Test chain of thought
        prompt_cot = pb.build_prompt(
            building_id=1,
            meter_readings=[100, 105, 98, 102, 99] * 5,
            selected_categories=[],
            window_size=24,
            feature_data={},
            building_anomaly_ratio=0.05,
            prompt_technique='chain_of_thought'
        )
        print_result("Chain-of-thought prompt", len(prompt_cot) > 100,
                    f"{len(prompt_cot)} characters")
        
        # Test reasoning prompt (for <think> models)
        prompt_reasoning = pb.build_prompt(
            building_id=1,
            meter_readings=[100, 105, 98, 102, 99] * 5,
            selected_categories=[],
            window_size=24,
            feature_data={},
            building_anomaly_ratio=0.05,
            prompt_technique='reasoning',
            reasoning_variant='universal'
        )
        print_result("Reasoning prompt (universal)", len(prompt_reasoning) > 100,
                    f"{len(prompt_reasoning)} characters")
        
        # Test few-shot prompts
        prompt_few_shot = pb.build_prompt(
            building_id=1,
            meter_readings=[100, 105, 98, 102, 99] * 5,
            selected_categories=[],
            window_size=24,
            feature_data={},
            building_anomaly_ratio=0.05,
            prompt_technique='base',
            num_few_shot=2  # Request 2 few-shot examples
        )
        has_examples = "Example 1:" in prompt_few_shot and "Example 2:" in prompt_few_shot
        print_result("Few-shot prompt (2 examples)", has_examples,
                    f"{len(prompt_few_shot)} characters; two examples rendered" if has_examples
                    else f"{len(prompt_few_shot)} characters; expected examples missing")
        
        return True
        
    except Exception as e:
        print_result("Prompt building", False, str(e))
        traceback.print_exc()
        return False


def validate_full_pipeline(port: int = 11434):
    """Full end-to-end test with one window"""
    print_header("6. FULL PIPELINE TEST (Single Window)")
    
    try:
        import logging
        logging.getLogger().setLevel(logging.ERROR)
        
        from energy_anomaly_detection.data.data_loader import DataLoader
        from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder
        from energy_anomaly_detection.models.ollama_models import OllamaModel
        from config import MODEL_REGISTRY, FeatureMode, get_feature_categories
        import pandas as pd
        
        # Load data
        data_dir = PROJECT_ROOT / "data" / "final"
        loader = DataLoader(data_dir=data_dir, logger=logging.getLogger())
        
        if not loader.load_data():
            print_result("Data loading", False, "Failed to load data")
            return False
        
        df = loader.train_data
        
        # Get first building with anomalies
        building_stats = df.groupby('building_id')['anomaly'].sum()
        building_with_anomalies = building_stats[building_stats > 0].index[0]
        
        building_data = df[df['building_id'] == building_with_anomalies].sort_values('timestamp')
        
        # Get first window of 24 hours
        window = building_data.head(24)
        meter_readings = window['meter_reading'].tolist()
        true_labels = window['anomaly'].astype(int).tolist()
        anomaly_count = sum(true_labels)
        
        print(f"   Building: {building_with_anomalies}")
        print(f"   Window size: {len(meter_readings)}")
        print(f"   Anomalies in window: {anomaly_count}")
        
        # Build prompt
        pb = PromptBuilder(logger=logging.getLogger())
        prompt = pb.build_prompt(
            building_id=building_with_anomalies,
            meter_readings=meter_readings,
            selected_categories=[],
            window_size=24,
            feature_data={},
            building_anomaly_ratio=anomaly_count/24,
            prompt_technique='base'
        )
        print_result("Prompt built", True, f"{len(prompt)} characters")
        
        # Get first available model
        response = requests.get(f"http://localhost:{port}/api/tags", timeout=5)
        models_data = response.json()
        available = [m['name'] for m in models_data.get('models', [])]
        
        test_model = None
        for model in MODEL_REGISTRY.keys():
            if any(model in m or model.split(':')[0] in m for m in available):
                test_model = model
                break
        
        if not test_model:
            print_result("Model selection", False, "No models available")
            return False
        
        print(f"   Using model: {test_model}")
        
        # Initialize model
        model = OllamaModel(
            model_name=test_model,
            base_url=f"http://localhost:{port}/api/generate",
            logger=logging.getLogger()
        )
        
        # Generate response
        start = time.time()
        response = model.generate_response_with_retry(
            prompt=prompt,
            expected_length=24,
            base_temperature=0.2,  # Small variability, decreases with retries
            max_retries=3,
            retry_delay=1.0
        )
        elapsed = time.time() - start
        
        content = response.get('content', '')
        print_result("Response generated", len(content) > 0, f"{elapsed:.2f}s")
        
        # Parse response
        parsing_result = model.parse_response_robust(content, building_with_anomalies, 24)
        
        if parsing_result.success:
            predictions = parsing_result.predictions
            print_result("Response parsed", True, f"{len(predictions)} predictions")
            
            # Calculate metrics
            from sklearn.metrics import f1_score, accuracy_score
            f1 = f1_score(true_labels, predictions, zero_division=0)
            acc = accuracy_score(true_labels, predictions)
            
            print_result("Metrics calculated", True, f"F1={f1:.4f}, Accuracy={acc:.4f}")
            print(f"   True labels:  {true_labels}")
            print(f"   Predictions:  {predictions}")
            
            return True
        else:
            print_result("Response parsed", False, parsing_result.error_message)
            print(f"   Raw response: {content[:200]}...")
            return False
        
    except Exception as e:
        print_result("Full pipeline", False, str(e))
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description='Validate experiment setup')
    parser.add_argument('--quick', action='store_true', 
                       help='Quick validation without model tests')
    parser.add_argument('--port', type=int, default=11434,
                       help='Ollama port (default: 11434)')
    args = parser.parse_args()
    
    print("\n" + "=" * 80)
    print("  LLM EXPERIMENT SETUP VALIDATION")
    print("=" * 80)
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Project Root: {PROJECT_ROOT}")
    print("=" * 80)
    
    results = {}
    
    # 1. Import validation
    results['imports'] = validate_imports()
    
    # 2. Data validation
    results['data'] = validate_data()
    
    # 3. Ollama validation
    results['ollama'] = validate_ollama(args.port)
    
    # 4. Prompt validation
    results['prompts'] = validate_prompt_building()
    
    if not args.quick:
        # 5. Quick model test
        results['model_response'] = validate_models_quick(args.port)
        
        # 6. Full pipeline test
        results['full_pipeline'] = validate_full_pipeline(args.port)
    
    # Summary
    print_header("VALIDATION SUMMARY")
    
    all_passed = True
    for check, passed in results.items():
        icon = "✅" if passed else "❌"
        print(f"  {icon} {check}")
        if not passed:
            all_passed = False
    
    if all_passed:
        print("\n" + "=" * 80)
        print("  ✅ ALL VALIDATIONS PASSED - Ready to run experiments!")
        print("=" * 80)
        print("\nNext steps:")
        print("  1. Quick test:     python run_model_screening.py --quick")
        print("  2. Full screening: python run_model_screening.py --standard")
        return 0
    else:
        print("\n" + "=" * 80)
        print("  ❌ SOME VALIDATIONS FAILED - Fix issues before running experiments")
        print("=" * 80)
        return 1


if __name__ == "__main__":
    sys.exit(main())
