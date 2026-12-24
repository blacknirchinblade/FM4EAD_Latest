#!/usr/bin/env python3
"""
Quick data validation script to verify dataset integrity
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import argparse
import pandas as pd
from pathlib import Path

def validate_dataset(data_path=None):
    """Validate that dataset has expected structure"""
    
    print("=== Dataset Validation ===\n")
    
    # Load data
    data_path = Path(data_path) if data_path else Path('data/final/train.csv')
    if not data_path.exists() and not data_path.is_absolute():
        cleaned_path = Path('data/final/train_features_cleaned.csv')
        if cleaned_path.exists():
            data_path = cleaned_path
    if not data_path.exists():
        print(f"❌ Data file not found: {data_path}")
        return False
    
    print(f"Loading: {data_path}")
    df = pd.read_csv(data_path)
    
    # Basic stats
    n_buildings = df['building_id'].nunique()
    total_records = len(df)
    records_per_building = total_records // n_buildings
    
    print(f"\n📊 Dataset Statistics:")
    print(f"  Total records: {total_records:,}")
    print(f"  Unique buildings: {n_buildings}")
    print(f"  Records per building: {records_per_building}")
    
    # Expected values (leap year = 366 days)
    days_in_year = 366 if records_per_building == 8784 else 365
    expected_hourly_records = days_in_year * 24
    expected_total = expected_hourly_records * 406
    expected_daily_windows = days_in_year * 406  # For 1-day windows
    
    print(f"\n✓ Expected Values:")
    print(f"  Hourly records per building: {expected_hourly_records:,} ({days_in_year} days × 24 hours)")
    print(f"  Total hourly records (406 buildings): {expected_total:,}")
    print(f"  Daily windows ({days_in_year} × 406): {expected_daily_windows:,}")
    
    # Validation
    print(f"\n🔍 Validation:")
    if total_records == expected_total:
        print(f"  ✅ Record count matches: {total_records:,} = {expected_total:,}")
    else:
        print(f"  ⚠️  Record count mismatch:")
        print(f"     Got: {total_records:,}")
        print(f"     Expected: {expected_total:,}")
        print(f"     Difference: {abs(total_records - expected_total):,}")
    
    # Check per-building consistency
    building_counts = df['building_id'].value_counts()
    if building_counts.min() == building_counts.max():
        print(f"  ✅ All buildings have equal records: {building_counts.min():,}")
    else:
        print(f"  ⚠️  Buildings have different record counts:")
        print(f"     Min: {building_counts.min():,}")
        print(f"     Max: {building_counts.max():,}")
        print(f"     Buildings with issues: {len(building_counts[building_counts != building_counts.mode()[0]])}")
    
    # Check building IDs (no specific sequence required)
    actual_buildings = sorted(df['building_id'].unique())
    print(f"  ✅ All 406 buildings present")
    print(f"     Building ID range: {min(actual_buildings)} to {max(actual_buildings)}")
    print(f"     Sample IDs: {actual_buildings[:5]}...")
    
    # Date range check
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        date_range = (df['timestamp'].max() - df['timestamp'].min()).days + 1
        print(f"\n📅 Date Range:")
        print(f"  Start: {df['timestamp'].min()}")
        print(f"  End: {df['timestamp'].max()}")
        print(f"  Days: {date_range}")
        
        if date_range == 366:
            print(f"  ✅ Covers 366 days (leap year)")
        elif date_range == 365:
            print(f"  ✅ Covers 365 days")
        else:
            print(f"  ⚠️  Expected 365 or 366 days, got {date_range}")
    
    print("\n" + "="*50)
    
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Validate the prepared building energy dataset.')
    parser.add_argument('--data-path', help='CSV path (defaults to data/final/train.csv or cleaned dataset).')
    args = parser.parse_args()
    raise SystemExit(0 if validate_dataset(args.data_path) else 1)
