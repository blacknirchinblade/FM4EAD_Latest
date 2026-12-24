#!/usr/bin/env python3
"""
Create a compact dataset from the cleaned building energy CSV
Extracts only essential columns: building_id, timestamp, meter_reading, anomaly
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def create_unified_dataset(
    source_file: str | Path | None = None,
    output_file: str | Path | None = None
):
    """
    Create unified dataset with only essential columns
    Uses cleaned train_features (no missing values, imputed data)

    Args:
        source_file: Path to cleaned train_features.csv
        output_file: Output dataset.csv path
    """
    logger.info("="*80)
    logger.info("Creating Unified Dataset for Deep Learning & Statistical Models")
    logger.info("="*80)

    # Read source data
    source_file = Path(source_file) if source_file else PROJECT_ROOT / 'data' / 'final' / 'train_features_cleaned.csv'
    output_file = Path(output_file) if output_file else PROJECT_ROOT / 'data' / 'derived' / 'dataset.csv'
    output_file.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"\n📂 Reading source data: {source_file}")
    df = pd.read_csv(source_file)
    logger.info(f"   • Total rows: {len(df):,}")
    logger.info(f"   • Total columns: {len(df.columns)}")
    logger.info(f"   • Unique buildings: {df['building_id'].nunique()}")

    # Extract essential columns
    logger.info("\n🔍 Extracting essential columns...")
    essential_cols = ['building_id', 'timestamp', 'meter_reading', 'anomaly']

    # Check if all required columns exist
    missing_cols = [col for col in essential_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    dataset = df[essential_cols].copy()

    # Convert timestamp to datetime
    logger.info("\n⏰ Processing timestamps...")
    dataset['timestamp'] = pd.to_datetime(dataset['timestamp'])

    # Sort by building_id and timestamp
    logger.info("📊 Sorting data by building_id and timestamp...")
    dataset = dataset.sort_values(['building_id', 'timestamp']).reset_index(drop=True)

    # Data statistics
    logger.info("\n📈 Dataset Statistics:")
    logger.info(f"   • Total records: {len(dataset):,}")
    logger.info(f"   • Unique buildings: {dataset['building_id'].nunique()}")
    logger.info(f"   • Date range: {dataset['timestamp'].min()} to {dataset['timestamp'].max()}")
    logger.info(f"   • Total days: {(dataset['timestamp'].max() - dataset['timestamp'].min()).days + 1}")

    # Anomaly statistics
    anomaly_count = dataset['anomaly'].sum()
    anomaly_pct = (anomaly_count / len(dataset)) * 100
    logger.info(f"   • Total anomalies: {anomaly_count:,} ({anomaly_pct:.2f}%)")
    logger.info(f"   • Normal records: {len(dataset) - anomaly_count:,} ({100-anomaly_pct:.2f}%)")

    # Check for missing values
    logger.info("\n🔍 Checking data quality...")
    missing_values = dataset.isnull().sum()
    if missing_values.any():
        logger.warning("   ⚠️  Missing values detected:")
        for col, count in missing_values[missing_values > 0].items():
            logger.warning(f"      - {col}: {count:,} ({count/len(dataset)*100:.2f}%)")
    else:
        logger.info("   ✅ No missing values detected")

    # Per-building statistics
    logger.info("\n🏢 Per-Building Statistics:")
    building_stats = dataset.groupby('building_id').agg({
        'timestamp': 'count',
        'anomaly': 'sum'
    }).rename(columns={'timestamp': 'total_records', 'anomaly': 'anomaly_count'})
    building_stats['anomaly_pct'] = (building_stats['anomaly_count'] / building_stats['total_records']) * 100

    logger.info(f"   • Avg records per building: {building_stats['total_records'].mean():.0f}")
    logger.info(f"   • Min records: {building_stats['total_records'].min()}")
    logger.info(f"   • Max records: {building_stats['total_records'].max()}")
    logger.info(f"   • Avg anomaly rate: {building_stats['anomaly_pct'].mean():.2f}%")

    # Save dataset
    logger.info(f"\n💾 Saving unified dataset: {output_file}")
    dataset.to_csv(output_file, index=False)

    file_size_mb = Path(output_file).stat().st_size / (1024 * 1024)
    logger.info(f"   • File size: {file_size_mb:.2f} MB")

    logger.info("\n✅ Dataset creation complete!")
    logger.info("="*80)

    return dataset


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Create a compact building energy anomaly dataset.')
    parser.add_argument('--source', type=Path, default=PROJECT_ROOT / 'data' / 'final' / 'train_features_cleaned.csv', help='Input cleaned CSV.')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / 'data' / 'derived' / 'dataset.csv', help='Output CSV path.')
    args = parser.parse_args()
    create_unified_dataset(source_file=args.source, output_file=args.output)
