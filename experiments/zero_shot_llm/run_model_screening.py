#!/usr/bin/env python3
"""
LLM Model Screening Test
========================

Screen all available models on a subset of data to identify top performers.
This is the FIRST step before running full ablation studies.

Key Features:
- Tests all 15 models with limited data (fast iteration)
- Uses windows with actual anomalies (meaningful F1 scores)
- Tests both no-features and all-features modes
- Produces ranked comparison for model selection
- Comprehensive logging for paper documentation

Usage:
    # Quick validation (3 buildings, 3 windows per building)
    python run_model_screening.py --quick
    
    # Standard screening (10 buildings, 5 windows)
    python run_model_screening.py
    
    # Custom configuration
    python run_model_screening.py --buildings 20 --windows 10 --models llama3:8b mistral:latest
    
    # Test specific models only
    python run_model_screening.py --models llama3:8b deepseek-r1:8b --buildings 5

Author: Ganesh
Affiliation: Edge Intelligence Lab, IISc
Date: January 2026
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import argparse
import sys
import time
import json
import random
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix
)

# Setup paths - find project root dynamically
CURRENT_FILE = Path(__file__).resolve()
EXPERIMENT_DIR = CURRENT_FILE.parent
PROJECT_ROOT = EXPERIMENT_DIR.parent.parent

# Add both project root and experiment dir to path
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EXPERIMENT_DIR))

# Import our modules - config and logging from this directory
from config import (
    MODEL_REGISTRY, FeatureMode, PromptTechnique,
    get_feature_categories, get_all_model_names,
    QUICK_TEST_CONFIG, MODEL_SCREENING_CONFIG
)
from logging_utils import (
    ExperimentLogger, WindowLogEntry, BuildingLogEntry, ModelLogEntry
)

# Import from main codebase
from energy_anomaly_detection.data.data_loader import DataLoader
from energy_anomaly_detection.models.ollama_models import OllamaModel
from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def select_windows_with_anomalies(
    building_data: pd.DataFrame,
    window_size: int,
    num_windows: int,
    min_anomaly_ratio: float = 0.01,
    seed: int = 42
) -> List[Dict]:
    """
    Select windows that contain anomalies for meaningful evaluation.
    
    Strategy:
    1. First, find all windows with anomalies above threshold
    2. If not enough, relax threshold progressively
    3. Return diverse set of windows
    """
    random.seed(seed)
    windows = []
    
    # Create all possible windows
    data_sorted = building_data.sort_values('timestamp')
    all_windows = []
    
    for i in range(0, len(data_sorted) - window_size + 1, window_size):
        window_data = data_sorted.iloc[i:i+window_size]
        if len(window_data) == window_size:
            anomaly_ratio = window_data['anomaly'].mean()
            all_windows.append({
                'start_idx': i,
                'readings': window_data['meter_reading'].tolist(),
                'labels': window_data['anomaly'].astype(int).tolist(),
                'anomaly_ratio': anomaly_ratio,
                'anomaly_count': int(window_data['anomaly'].sum()),
                'timestamp_start': str(window_data['timestamp'].iloc[0]),
                'timestamp_end': str(window_data['timestamp'].iloc[-1]),
                'window_data': window_data  # Keep for feature extraction
            })
    
    if not all_windows:
        return []
    
    # Sort by anomaly ratio (prefer windows with anomalies)
    windows_with_anomalies = [w for w in all_windows if w['anomaly_ratio'] >= min_anomaly_ratio]
    windows_without_anomalies = [w for w in all_windows if w['anomaly_ratio'] < min_anomaly_ratio]
    
    # Select windows: prefer those with anomalies, but include some without for balance
    selected = []
    
    # Take windows with anomalies first
    if windows_with_anomalies:
        random.shuffle(windows_with_anomalies)
        selected.extend(windows_with_anomalies[:min(num_windows, len(windows_with_anomalies))])
    
    # Fill remaining with windows without anomalies
    remaining = num_windows - len(selected)
    if remaining > 0 and windows_without_anomalies:
        random.shuffle(windows_without_anomalies)
        selected.extend(windows_without_anomalies[:remaining])
    
    return selected[:num_windows]


def calculate_metrics(true_labels: List[int], predictions: List[int]) -> Dict:
    """Calculate all relevant metrics"""
    if not true_labels or not predictions:
        return {
            'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'accuracy': 0.0,
            'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0
        }
    
    f1 = f1_score(true_labels, predictions, zero_division=0)
    precision = precision_score(true_labels, predictions, zero_division=0)
    recall = recall_score(true_labels, predictions, zero_division=0)
    accuracy = accuracy_score(true_labels, predictions)
    
    cm = confusion_matrix(true_labels, predictions, labels=[0, 1])
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
    
    return {
        'f1': float(f1),
        'precision': float(precision),
        'recall': float(recall),
        'accuracy': float(accuracy),
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn)
    }


# ============================================================================
# MAIN SCREENING FUNCTION
# ============================================================================

def run_model_screening(
    models: List[str],
    feature_modes: List[FeatureMode],
    num_buildings: int,
    windows_per_building: int,
    window_size: int = 24,
    min_anomaly_ratio: float = 0.01,
    prompt_technique: PromptTechnique = PromptTechnique.BASE,
    output_dir: Optional[Path] = None,
    seed: int = 42,
    port: int = 11434,
    max_retries: int = 5,
    num_few_shot: int = 0,
    reasoning_variant: str = "universal"
) -> Dict:
    """
    Run model screening test on all specified models.
    
    Args:
        models: List of model names to test
        feature_modes: List of feature modes to test
        num_buildings: Number of buildings to test
        windows_per_building: Windows per building
        window_size: Size of each window (hours)
        min_anomaly_ratio: Minimum anomaly ratio for window selection
        prompt_technique: Prompt technique to use
        output_dir: Output directory
        seed: Random seed
        port: Ollama port
        max_retries: Max retries per window
        num_few_shot: Number of few-shot examples (0=zero-shot)
        reasoning_variant: Reasoning prompt variant ('universal', 'compact', 'structured')
    
    Returns:
        Dictionary with complete screening results
    """
    # Setup output directory
    if output_dir is None:
        output_dir = Path(__file__).parent / "results"
    output_dir = Path(output_dir)
    
    # Initialize logger
    experiment_name = f"model_screening_{num_buildings}b_{windows_per_building}w"
    logger = ExperimentLogger(
        experiment_name=experiment_name,
        output_dir=output_dir,
        console_level=20,  # INFO
        file_level=10      # DEBUG
    )
    
    # Log experiment configuration
    config = {
        'models': models,
        'feature_modes': [fm.value for fm in feature_modes],
        'num_buildings': num_buildings,
        'windows_per_building': windows_per_building,
        'window_size': window_size,
        'min_anomaly_ratio': min_anomaly_ratio,
        'prompt_technique': prompt_technique.value,
        'seed': seed,
        'port': port,
        'max_retries': max_retries
    }
    logger.experiment_start(config)
    
    # Load data
    logger.logger.info("\n📂 Loading data...")
    data_dir = PROJECT_ROOT / "data" / "final"
    data_loader = DataLoader(data_dir=data_dir, logger=logger.logger)
    
    if not data_loader.load_data():
        logger.error("Failed to load data")
        return {'error': 'Failed to load data'}
    
    train_data = data_loader.train_data
    logger.logger.info("   Loaded %d records, %d buildings", len(train_data), train_data['building_id'].nunique())
    
    # Select buildings with sufficient anomalies
    logger.logger.info("\n🏢 Selecting buildings with anomalies...")
    building_stats = train_data.groupby('building_id').agg({
        'anomaly': ['mean', 'sum', 'count']
    })
    building_stats.columns = ['anomaly_ratio', 'anomaly_count', 'record_count']
    building_stats = building_stats.reset_index()
    
    # Filter buildings with some anomalies
    buildings_with_anomalies = building_stats[building_stats['anomaly_count'] > 0]
    logger.logger.info("   Buildings with anomalies: %d/%d", len(buildings_with_anomalies), len(building_stats))
    
    # Select buildings randomly from those with anomalies
    random.seed(seed)
    if len(buildings_with_anomalies) < num_buildings:
        logger.warning(f"Only {len(buildings_with_anomalies)} buildings with anomalies, using all")
        selected_buildings = buildings_with_anomalies['building_id'].tolist()
    else:
        selected_buildings = random.sample(buildings_with_anomalies['building_id'].tolist(), num_buildings)
    
    logger.logger.info("   Selected %d buildings: %s", len(selected_buildings), selected_buildings[:10])
    
    # Prepare windows for each building
    logger.logger.info("\n🪟 Preparing windows for each building...")
    building_windows = {}
    for bid in selected_buildings:
        bdata = train_data[train_data['building_id'] == bid]
        windows = select_windows_with_anomalies(
            bdata, window_size, windows_per_building, min_anomaly_ratio, seed + bid
        )
        if windows:
            building_windows[bid] = windows
            anomaly_windows = sum(1 for w in windows if w['anomaly_count'] > 0)
            logger.logger.debug("   Building %d: %d windows (%d with anomalies)", bid, len(windows), anomaly_windows)
    
    logger.logger.info("   Prepared windows for %d buildings", len(building_windows))
    total_anomaly_windows = sum(
        sum(1 for w in windows if w['anomaly_count'] > 0) 
        for windows in building_windows.values()
    )
    logger.logger.info("   Total windows with anomalies: %d", total_anomaly_windows)
    
    # Initialize prompt builder
    prompt_builder = PromptBuilder(logger=logger.logger)
    
    # Run tests for each model and feature mode
    all_results = []
    total_tests = len(models) * len(feature_modes)
    test_count = 0
    
    for model_name in models:
        # Validate model exists
        if model_name not in MODEL_REGISTRY:
            logger.warning(f"Model {model_name} not in registry, skipping")
            continue
        
        model_config = MODEL_REGISTRY[model_name]
        
        for feature_mode in feature_modes:
            test_count += 1
            logger.logger.info("\n" + "=" * 100)
            logger.logger.info("Test %d/%d: %s with %s", test_count, total_tests, model_name, feature_mode.value)
            logger.logger.info("=" * 100)
            
            # Log model start
            logger.model_start(
                model_name=model_name,
                model_config=model_config.to_dict(),
                feature_mode=feature_mode.value,
                num_buildings=len(building_windows)
            )
            
            # Initialize model
            base_url = f"http://localhost:{port}/api/generate"
            model = OllamaModel(model_name=model_name, base_url=base_url, logger=logger.logger)
            
            # Get feature categories for this mode
            selected_categories = get_feature_categories(feature_mode)
            logger.logger.info("   Feature categories: %s", selected_categories if selected_categories else "None (baseline)")
            
            # Track results
            model_start_time = time.time()
            all_true_labels = []
            all_predictions = []
            building_results = []
            total_windows = 0
            successful_windows = 0
            
            # Process each building
            for b_idx, (building_id, windows) in enumerate(building_windows.items()):
                logger.building_start(
                    building_id=building_id,
                    num_windows=len(windows),
                    anomaly_ratio=sum(w['anomaly_ratio'] for w in windows) / len(windows)
                )
                
                building_true = []
                building_pred = []
                building_inference_time = 0
                window_results = []
                
                for w_idx, window in enumerate(windows):
                    total_windows += 1
                    
                    # Extract feature data if needed
                    if selected_categories:
                        feature_data = prompt_builder.extract_feature_data(
                            window['window_data'],
                            selected_categories
                        )
                    else:
                        feature_data = {}
                    
                    # Build prompt
                    prompt = prompt_builder.build_prompt(
                        building_id=building_id,
                        meter_readings=window['readings'],
                        selected_categories=selected_categories,
                        window_size=window_size,
                        feature_data=feature_data,
                        building_anomaly_ratio=window['anomaly_ratio'],
                        prompt_technique=prompt_technique.value,
                        num_few_shot=num_few_shot,  # Few-shot examples from YAML
                        reasoning_variant=reasoning_variant  # Reasoning prompt variant
                    )
                    
                    # Generate response
                    inference_start = time.time()
                    response = model.generate_response_with_retry(
                        prompt=prompt,
                        expected_length=window_size,
                        base_temperature=0.2,  # Small variability, decreases with retries
                        max_retries=max_retries,
                        retry_delay=1.0
                    )
                    inference_time = time.time() - inference_start
                    building_inference_time += inference_time
                    
                    # Parse response
                    parsing_result = model.parse_response_robust(
                        response.get('content', ''),
                        building_id=building_id,
                        expected_length=window_size
                    )
                    
                    # Create window log entry
                    window_log = WindowLogEntry(
                        building_id=building_id,
                        window_index=w_idx + 1,
                        timestamp_start=window['timestamp_start'],
                        timestamp_end=window['timestamp_end'],
                        true_labels=window['labels'],
                        true_anomaly_count=window['anomaly_count'],
                        true_anomaly_ratio=window['anomaly_ratio'],
                        inference_time_seconds=inference_time,
                        retry_count=response.get('retry_count', 0),
                        prompt_tokens=response.get('prompt_tokens', 0),
                        completion_tokens=response.get('completion_tokens', 0)
                    )
                    
                    if parsing_result.success and parsing_result.predictions:
                        successful_windows += 1
                        predictions = parsing_result.predictions
                        
                        # Calculate metrics
                        metrics = calculate_metrics(window['labels'], predictions)
                        
                        window_log.predictions = predictions
                        window_log.predicted_anomaly_count = sum(predictions)
                        window_log.f1_score = metrics['f1']
                        window_log.precision = metrics['precision']
                        window_log.recall = metrics['recall']
                        window_log.accuracy = metrics['accuracy']
                        window_log.tp = metrics['tp']
                        window_log.fp = metrics['fp']
                        window_log.tn = metrics['tn']
                        window_log.fn = metrics['fn']
                        window_log.success = True
                        
                        # Accumulate
                        building_true.extend(window['labels'])
                        building_pred.extend(predictions)
                        all_true_labels.extend(window['labels'])
                        all_predictions.extend(predictions)
                    else:
                        window_log.success = False
                        window_log.error_message = parsing_result.error_message
                    
                    logger.window_result(window_log)
                    window_results.append(asdict(window_log))
                
                # Building summary
                if building_pred:
                    building_metrics = calculate_metrics(building_true, building_pred)
                else:
                    building_metrics = {'f1': 0, 'precision': 0, 'recall': 0, 'accuracy': 0, 'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
                
                building_log = BuildingLogEntry(
                    building_id=building_id,
                    model_name=model_name,
                    feature_mode=feature_mode.value,
                    num_windows=len(windows),
                    successful_windows=len([w for w in window_results if w['success']]),
                    failed_windows=len([w for w in window_results if not w['success']]),
                    mean_f1=building_metrics['f1'],
                    mean_precision=building_metrics['precision'],
                    mean_recall=building_metrics['recall'],
                    mean_accuracy=building_metrics['accuracy'],
                    total_inference_time=building_inference_time,
                    total_tp=building_metrics['tp'],
                    total_fp=building_metrics['fp'],
                    total_tn=building_metrics['tn'],
                    total_fn=building_metrics['fn'],
                    window_results=window_results
                )
                logger.building_complete(building_log)
                building_results.append(asdict(building_log))
                
                # Progress update every 5 buildings
                if (b_idx + 1) % 5 == 0 or b_idx == len(building_windows) - 1:
                    elapsed = time.time() - model_start_time
                    if all_predictions:
                        current_f1 = f1_score(all_true_labels, all_predictions, zero_division=0)
                    else:
                        current_f1 = 0.0
                    logger.model_progress(model_name, b_idx + 1, len(building_windows), current_f1, elapsed)
            
            # Model summary
            model_duration = time.time() - model_start_time
            
            if all_predictions:
                overall_metrics = calculate_metrics(all_true_labels, all_predictions)
                building_f1s = [r['mean_f1'] for r in building_results if r['successful_windows'] > 0]
            else:
                overall_metrics = {'f1': 0, 'precision': 0, 'recall': 0, 'accuracy': 0, 'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
                building_f1s = []
            
            model_log = ModelLogEntry(
                model_name=model_name,
                model_size_gb=model_config.size_gb,
                model_size_category=model_config.size_category.value,
                is_reasoning_model=model_config.is_reasoning,
                feature_mode=feature_mode.value,
                start_time=datetime.fromtimestamp(model_start_time).isoformat(),
                end_time=datetime.now().isoformat(),
                total_duration_seconds=model_duration,
                total_buildings=len(building_windows),
                successful_buildings=len([r for r in building_results if r['successful_windows'] > 0]),
                total_windows=total_windows,
                successful_windows=successful_windows,
                overall_f1=overall_metrics['f1'],
                overall_precision=overall_metrics['precision'],
                overall_recall=overall_metrics['recall'],
                overall_accuracy=overall_metrics['accuracy'],
                mean_building_f1=float(np.mean(building_f1s)) if building_f1s else 0.0,
                std_building_f1=float(np.std(building_f1s)) if building_f1s else 0.0,
                min_building_f1=float(min(building_f1s)) if building_f1s else 0.0,
                max_building_f1=float(max(building_f1s)) if building_f1s else 0.0,
                median_building_f1=float(np.median(building_f1s)) if building_f1s else 0.0,
                total_tp=overall_metrics['tp'],
                total_fp=overall_metrics['fp'],
                total_tn=overall_metrics['tn'],
                total_fn=overall_metrics['fn'],
                building_results=building_results
            )
            logger.model_complete(model_log)
            all_results.append(model_log)
    
    # Final summary
    summary = {
        'total_models': len(models),
        'total_tests': len(all_results),
        'models_tested': [r.model_name for r in all_results],
        'best_f1': max(r.overall_f1 for r in all_results) if all_results else 0,
        'best_model': max(all_results, key=lambda r: r.overall_f1).model_name if all_results else 'N/A'
    }
    logger.experiment_end(summary)
    
    # Print ranked results
    print("\n" + "=" * 100)
    print("📊 MODEL RANKING BY F1 SCORE")
    print("=" * 100)
    
    # Create ranking dataframe
    ranking_data = []
    for r in all_results:
        ranking_data.append({
            'Model': r.model_name,
            'Features': r.feature_mode,
            'Size (GB)': r.model_size_gb,
            'F1': r.overall_f1,
            'Precision': r.overall_precision,
            'Recall': r.overall_recall,
            'Success Rate': f"{r.successful_windows}/{r.total_windows}",
            'Time (s)': r.total_duration_seconds
        })
    
    df_ranking = pd.DataFrame(ranking_data)
    df_ranking = df_ranking.sort_values('F1', ascending=False)
    
    print(df_ranking.to_string(index=False))
    
    # Save ranking
    ranking_file = logger.get_run_directory() / "model_ranking.csv"
    df_ranking.to_csv(ranking_file, index=False)
    print(f"\n✓ Ranking saved to: {ranking_file}")
    
    return {
        'results': [asdict(r) for r in all_results],
        'ranking': df_ranking.to_dict('records'),
        'output_dir': str(logger.get_run_directory())
    }


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='LLM Model Screening Test',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Quick test (3 buildings, 3 windows)
    python run_model_screening.py --quick
    
    # Standard screening
    python run_model_screening.py --buildings 10 --windows 5
    
    # Test specific models
    python run_model_screening.py --models llama3:8b mistral:latest deepseek-r1:8b
    
    # Full screening all models
    python run_model_screening.py --buildings 20 --windows 10 --all-models
        """
    )
    
    # Mode selection
    parser.add_argument('--quick', action='store_true', 
                       help='Quick validation test (3 buildings, 3 windows, 3 models)')
    parser.add_argument('--standard', action='store_true',
                       help='Standard screening (10 buildings, 5 windows, all models)')
    
    # Custom configuration
    parser.add_argument('--buildings', type=int, default=10,
                       help='Number of buildings to test (default: 10)')
    parser.add_argument('--windows', type=int, default=5,
                       help='Windows per building (default: 5)')
    parser.add_argument('--window-size', type=int, default=24,
                       help='Window size in hours (default: 24)')
    parser.add_argument('--min-anomaly-ratio', type=float, default=0.01,
                       help='Minimum anomaly ratio for window selection (default: 0.01)')
    
    # Model selection
    parser.add_argument('--models', nargs='+', default=None,
                       help='Specific models to test')
    parser.add_argument('--all-models', action='store_true',
                       help='Test all 15 models')
    
    # Feature modes
    parser.add_argument('--feature-modes', nargs='+', default=['none', 'full'],
                       choices=['none', 'minimal', 'standard', 'full'],
                       help='Feature modes to test (default: none full)')
    
    # Other options
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--port', type=int, default=11434,
                       help='Ollama port (default: 11434)')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory')
    parser.add_argument('--max-retries', type=int, default=5,
                       help='Max retries per window (default: 5)')
    
    # NEW: Few-shot and reasoning parameters (from modular YAML prompts)
    parser.add_argument('--num-few-shot', type=int, default=0,
                       help='Number of few-shot examples to include (0=zero-shot, 1-5 recommended)')
    parser.add_argument('--reasoning-variant', type=str, default='universal',
                       choices=['universal', 'compact', 'structured'],
                       help='Reasoning prompt variant (default: universal)')
    parser.add_argument('--prompt-technique', type=str, default='base',
                       choices=['base', 'chain_of_thought', 'reasoning', 'few_shot'],
                       help='Prompt technique to use (default: base)')
    
    args = parser.parse_args()
    
    # Determine configuration
    if args.quick:
        # Quick test config
        models = ['llama3:8b', 'mistral:latest', 'deepseek-r1:8b']
        num_buildings = 3
        windows_per_building = 3
        print("🚀 Running QUICK test mode")
    elif args.standard:
        # Standard screening config
        models = get_all_model_names()
        num_buildings = 10
        windows_per_building = 5
        print("🚀 Running STANDARD screening mode")
    else:
        # Custom config
        if args.models:
            models = args.models
        elif args.all_models:
            models = get_all_model_names()
        else:
            models = ['llama3:8b', 'mistral:latest', 'deepseek-r1:8b', 'phi4-reasoning:14b', 'gemma3:12b']
        num_buildings = args.buildings
        windows_per_building = args.windows
        print(f"🚀 Running CUSTOM screening: {len(models)} models, {num_buildings} buildings, {windows_per_building} windows")
    
    # Parse feature modes
    mode_mapping = {
        'none': FeatureMode.NONE,
        'minimal': FeatureMode.MINIMAL,
        'standard': FeatureMode.STANDARD,
        'full': FeatureMode.FULL
    }
    feature_modes = [mode_mapping[m] for m in args.feature_modes]
    
    # Parse prompt technique
    technique_mapping = {
        'base': PromptTechnique.BASE,
        'chain_of_thought': PromptTechnique.CHAIN_OF_THOUGHT,
        'reasoning': PromptTechnique.REASONING if hasattr(PromptTechnique, 'REASONING') else PromptTechnique.BASE,
        'few_shot': PromptTechnique.BASE  # few_shot uses num_few_shot param
    }
    prompt_technique = technique_mapping.get(args.prompt_technique, PromptTechnique.BASE)
    
    # Run screening
    results = run_model_screening(
        models=models,
        feature_modes=feature_modes,
        num_buildings=num_buildings,
        windows_per_building=windows_per_building,
        window_size=args.window_size,
        min_anomaly_ratio=args.min_anomaly_ratio,
        prompt_technique=prompt_technique,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        seed=args.seed,
        port=args.port,
        max_retries=args.max_retries,
        num_few_shot=args.num_few_shot,  # Few-shot examples
        reasoning_variant=args.reasoning_variant  # Reasoning variant
    )
    
    # Final output
    print("\n" + "=" * 100)
    print("✅ SCREENING COMPLETE")
    print("=" * 100)
    print(f"Output directory: {results['output_dir']}")
    
    if results.get('ranking'):
        top_models = [r['Model'] for r in results['ranking'][:5]]
        print(f"Top 5 models by F1: {top_models}")
    
    return results


if __name__ == "__main__":
    main()
