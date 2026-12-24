"""
Utility functions for experiment setup and execution
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import logging
from pathlib import Path
from typing import List, Dict, Union, Optional
import pandas as pd


def parse_building_ids(building_id_str: str, data_loader, logger: logging.Logger) -> Union[str, List[int]]:
    """
    Parse building ID parameter into appropriate format
    
    Args:
        building_id_str: String containing building ID(s): "all", "1", or "1,5,10"
        data_loader: DataLoader instance with loaded data
        logger: Logger instance
        
    Returns:
        Either "all" string or list of integer building IDs
    """
    if building_id_str.lower() == 'all':
        logger.info("📍 Selected: ALL buildings in dataset")
        return 'all'
    elif ',' in building_id_str:
        building_ids = [int(bid.strip()) for bid in building_id_str.split(',') if bid.strip()]
        logger.info(f"📍 Selected: {len(building_ids)} specific buildings: {building_ids}")
        
        # Validate all building IDs exist
        available_buildings = set(data_loader.train_data['building_id'].unique())
        invalid_buildings = [bid for bid in building_ids if bid not in available_buildings]
        
        if invalid_buildings:
            logger.warning(f"⚠️  Invalid building IDs (not in dataset): {invalid_buildings}")
            building_ids = [bid for bid in building_ids if bid in available_buildings]
            logger.info(f"📍 Valid buildings after filtering: {building_ids}")
        
        return building_ids
    else:
        try:
            building_id = int(building_id_str)
            logger.info(f"📍 Selected: SINGLE building: {building_id}")
            
            # Validate building exists
            if building_id not in data_loader.train_data['building_id'].unique():
                logger.error(f"❌ Building {building_id} not found in dataset")
                raise ValueError(f"Building {building_id} not in dataset")
            
            return building_id
        except ValueError as e:
            logger.error(f"❌ Invalid building_id parameter: {building_id_str}")
            raise


def create_models_config(model_names: List[str], temperature: float = 0.1, 
                        max_retries: int = 5) -> Dict[str, Dict]:
    """
    Create standardized model configuration
    
    Args:
        model_names: List of model names
        temperature: Generation temperature
        max_retries: Maximum retry attempts
        
    Returns:
        Dictionary mapping model names to their configuration dictionaries
    """
    models_config = {}
    
    for model_name in model_names:
        config = {
            'name': model_name,
            'temperature': temperature,
            'max_retries': max_retries,
            'type': _infer_model_type(model_name)
        }
        models_config[model_name] = config
    
    return models_config


def _infer_model_type(model_name: str) -> str:
    """Infer model type from model name"""
    model_lower = model_name.lower()
    
    if 'gpt' in model_lower:
        return 'openai_api'
    elif 'deepseek' in model_lower:
        return 'deepseek_api'
    elif 'llama' in model_lower or 'mistral' in model_lower or 'phi' in model_lower:
        return 'ollama'
    else:
        return 'unknown'


def validate_and_preprocess_data(data_loader, logger: logging.Logger) -> bool:
    """
    Validate data integrity and perform necessary preprocessing
    
    Args:
        data_loader: DataLoader instance
        logger: Logger instance
        
    Returns:
        bool: True if validation passed, False otherwise
    """
    logger.info("\n" + "="*80)
    logger.info("🔍 VALIDATING DATA INTEGRITY")
    logger.info("="*80)
    
    df = data_loader.train_data
    
    # Check for required columns
    required_columns = ['building_id', 'timestamp', 'meter_reading', 'anomaly']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        logger.error(f"❌ Missing required columns: {missing_columns}")
        return False
    
    logger.info(f"✅ All required columns present: {required_columns}")
    
    # Check for missing values
    missing_counts = df[required_columns].isnull().sum()
    total_missing = missing_counts.sum()
    
    if total_missing > 0:
        logger.warning(f"⚠️  Missing values detected:")
        for col, count in missing_counts[missing_counts > 0].items():
            pct = (count / len(df)) * 100
            logger.warning(f"    • {col}: {count:,} ({pct:.2f}%)")
        
        logger.info("🔧 Attempting to handle missing values...")
        # Handle missing values if preprocessing logic exists
        # For now, just log
    else:
        logger.info(f"✅ No missing values in required columns")
    
    # Check anomaly label distribution
    anomaly_counts = df['anomaly'].value_counts()
    total_records = len(df)
    
    logger.info("\n📊 ANOMALY DISTRIBUTION:")
    logger.info(f"  • Normal (0): {anomaly_counts.get(0, 0):,} ({(anomaly_counts.get(0, 0)/total_records)*100:.2f}%)")
    logger.info(f"  • Anomaly (1): {anomaly_counts.get(1, 0):,} ({(anomaly_counts.get(1, 0)/total_records)*100:.2f}%)")
    
    anomaly_rate = (anomaly_counts.get(1, 0) / total_records) * 100
    
    if anomaly_rate < 0.1:
        logger.warning(f"⚠️  Very low anomaly rate ({anomaly_rate:.4f}%). Check data labeling.")
    elif anomaly_rate > 50:
        logger.warning(f"⚠️  Very high anomaly rate ({anomaly_rate:.2f}%). Check data labeling.")
    else:
        logger.info(f"✅ Anomaly rate is reasonable: {anomaly_rate:.2f}%")
    
    # Check temporal continuity
    logger.info("\n📅 TEMPORAL COVERAGE:")
    logger.info(f"  • Start date: {df['timestamp'].min()}")
    logger.info(f"  • End date: {df['timestamp'].max()}")
    logger.info(f"  • Date range: {(df['timestamp'].max() - df['timestamp'].min()).days} days")
    
    # Check buildings
    n_buildings = df['building_id'].nunique()
    logger.info(f"\n🏢 BUILDINGS:")
    logger.info(f"  • Unique buildings: {n_buildings}")
    logger.info(f"  • Building IDs: {sorted(df['building_id'].unique())[:10]}{'...' if n_buildings > 10 else ''}")
    
    # Check meter readings
    logger.info(f"\n📈 METER READINGS:")
    logger.info(f"  • Min: {df['meter_reading'].min():.2f}")
    logger.info(f"  • Max: {df['meter_reading'].max():.2f}")
    logger.info(f"  • Mean: {df['meter_reading'].mean():.2f}")
    logger.info(f"  • Median: {df['meter_reading'].median():.2f}")
    
    # Check for negative values
    negative_readings = (df['meter_reading'] < 0).sum()
    if negative_readings > 0:
        logger.warning(f"⚠️  Found {negative_readings} negative meter readings")
    else:
        logger.info(f"✅ No negative meter readings")
    
    logger.info("\n" + "="*80)
    logger.info("✅ DATA VALIDATION COMPLETE")
    logger.info("="*80)
    
    return True


def perform_data_exploration(data_loader, logger: logging.Logger):
    """
    Perform comprehensive exploratory data analysis
    
    Args:
        data_loader: DataLoader instance
        logger: Logger instance
    """
    logger.info("\n" + "="*80)
    logger.info("📊 EXPLORATORY DATA ANALYSIS")
    logger.info("="*80)
    
    df = data_loader.train_data
    
    # Basic statistics
    logger.info("\n📋 DATASET OVERVIEW:")
    logger.info(f"  • Total records: {len(df):,}")
    logger.info(f"  • Total columns: {len(df.columns)}")
    logger.info(f"  • Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Per-building statistics
    logger.info("\n🏢 PER-BUILDING STATISTICS:")
    building_stats = df.groupby('building_id').agg({
        'meter_reading': ['count', 'mean', 'std', 'min', 'max'],
        'anomaly': 'mean'
    }).round(4)
    
    logger.info(f"\n{building_stats.head(10).to_string()}")
    
    if len(building_stats) > 10:
        logger.info(f"\n... ({len(building_stats) - 10} more buildings)")
    
    # Temporal patterns
    logger.info("\n📅 TEMPORAL PATTERNS:")
    
    if 'timestamp' in df.columns:
        df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
        df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek
        
        hourly_anomaly_rate = df.groupby('hour')['anomaly'].mean()
        logger.info("\n  ⏰ Anomaly Rate by Hour:")
        for hour, rate in hourly_anomaly_rate.items():
            logger.info(f"    {hour:02d}:00 - {rate*100:.2f}%")
        
        daily_anomaly_rate = df.groupby('day_of_week')['anomaly'].mean()
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        logger.info("\n  📆 Anomaly Rate by Day:")
        for day_idx, rate in daily_anomaly_rate.items():
            logger.info(f"    {days[int(day_idx)]} - {rate*100:.2f}%")
    
    # Feature availability
    logger.info("\n🔍 AVAILABLE FEATURES:")
    feature_categories = {
        'core': ['building_id', 'timestamp', 'meter_reading', 'anomaly'],
        'weather': [col for col in df.columns if any(w in col.lower() for w in ['temp', 'wind', 'precip', 'cloud', 'humidity'])],
        'temporal': [col for col in df.columns if any(t in col.lower() for t in ['hour', 'day', 'week', 'month', 'year'])],
        'building': [col for col in df.columns if any(b in col.lower() for b in ['site', 'primary_use', 'square', 'floor', 'year_built'])],
        'engineered': [col for col in df.columns if any(e in col.lower() for e in ['gte', 'lag', 'rolling', 'diff'])]
    }
    
    for category, cols in feature_categories.items():
        if cols:
            logger.info(f"\n  • {category.upper()}: {len(cols)} features")
            logger.info(f"    {cols[:5]}{'...' if len(cols) > 5 else ''}")
    
    logger.info("\n" + "="*80)
    logger.info("✅ EXPLORATORY DATA ANALYSIS COMPLETE")
    logger.info("="*80)
