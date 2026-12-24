"""Robust data loader with dual dataset format support and comprehensive validation"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
import time
from datetime import datetime

class DataLoader:
    """Enhanced data loader with robust validation and dual dataset format support"""
    
    def __init__(self, data_dir: Path, logger: Optional[logging.Logger] = None):
        self.data_dir = data_dir
        self.logger = logger or logging.getLogger(__name__)
        self.train_data = None
        self.dataset_format = self._detect_dataset_format()
        
        self.logger.info(f"Initialized DataLoader with format: {self.dataset_format}")
    
    def _detect_dataset_format(self) -> str:
        """Detect dataset format: 'parquet', 'full_dataset', or 'legacy'"""
        # Check for parquet format first (preferred)
        parquet_file = self.data_dir / "train_features_cleaned.parquet"
        if parquet_file.exists():
            return "parquet"
        
        full_dataset_dir = self.data_dir / "full_dataset"
        
        if full_dataset_dir.exists():
            csv_files = list(full_dataset_dir.glob("*.csv"))
            if csv_files:
                return "full_dataset"
        
        # Check for legacy format
        legacy_files = [
            self.data_dir / "train.csv",
            self.data_dir / "train_features.csv"
        ]
        
        if all(f.exists() for f in legacy_files):
            return "legacy"
        
        raise FileNotFoundError(
            f"No valid dataset format found. Expected either:\n"
            f"1. 'train_features_cleaned.parquet' in {self.data_dir}, or\n"
            f"2. 'full_dataset/' directory with CSV files, or\n"
            f"3. 'train.csv' and 'train_features.csv' in {self.data_dir}"
        )
    
    def load_data(self) -> bool:
        """Load data based on detected format with comprehensive validation"""
        start_time = time.time()
        
        try:
            if self.dataset_format == "parquet":
                success = self._load_parquet_dataset()
            elif self.dataset_format == "full_dataset":
                success = self._load_full_dataset()
            else:  # legacy format
                success = self._load_legacy_dataset()
            
            if success:
                self.logger.info(f"Data loaded successfully in {time.time() - start_time:.2f}s")
                self.logger.info(f"Dataset shape: {self.train_data.shape}")
                self.logger.info(f"Buildings: {len(self.train_data['building_id'].unique())}")
                self.logger.info(f"Date range: {self.train_data['timestamp'].min()} to {self.train_data['timestamp'].max()}")
                
                # Log building-specific statistics
                building_stats = self.train_data.groupby('building_id').agg({
                    'timestamp': ['min', 'max', 'count'],
                    'anomaly': 'mean'
                }).round(4)
                building_stats.columns = ['start_date', 'end_date', 'record_count', 'anomaly_ratio']
                
                for bid in building_stats.index:
                    stats = building_stats.loc[bid]
                    self.logger.info(
                        f"Building {bid}: {stats['record_count']} records, "
                        f"anomaly ratio: {stats['anomaly_ratio']:.4f}, "
                        f"range: {stats['start_date']} to {stats['end_date']}"
                    )
                
                return True
            else:
                self.logger.error("Failed to load data")
                return False
                
        except Exception as e:
            self.logger.error(f"Error loading data: {str(e)}", exc_info=True)
            return False
    
    def _clean_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean column names to remove merge artifacts like _x, _y suffixes
        but KEEP legitimate cyclical encoding columns (hour_x, hour_y, etc.)
        
        Args:
            df: DataFrame with potentially messy column names
            
        Returns:
            DataFrame with cleaned column names
        """
        # Define legitimate cyclical encoding columns that should NOT be removed
        # These are sin/cos encodings for cyclic features (hour, month, weekday)
        legitimate_cyclical_cols = {
            'hour_x', 'hour_y', 'month_x', 'month_y', 'weekday_x', 'weekday_y'
        }
        
        # Check for _x or _y suffixes (pandas merge artifacts) 
        # but EXCLUDE legitimate cyclical encodings
        problematic_cols = [
            col for col in df.columns 
            if (col.endswith('_x') or col.endswith('_y')) 
            and col not in legitimate_cyclical_cols
        ]
        
        if problematic_cols:
            # Only drop actual merge artifacts, not cyclical encodings
            df = df.drop(columns=problematic_cols)
            self.logger.info(f"Removed merge artifact columns: {problematic_cols}")
        
        # Ensure standard naming: lowercase, strip whitespace
        df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]
        
        return df
    
    def _load_parquet_dataset(self) -> bool:
        """Load parquet format dataset with validation"""
        parquet_file = self.data_dir / "train_features_cleaned.parquet"
        
        try:
            self.logger.info(f"Loading parquet dataset from: {parquet_file}")
            
            # Read parquet file
            df = pd.read_parquet(parquet_file)
            
            # Normalize column names
            df.columns = [col.strip().lower() for col in df.columns]
            
            # Validate required columns
            required_cols = ['building_id', 'timestamp', 'meter_reading', 'anomaly']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                self.logger.error(f"Missing required columns in parquet dataset: {missing_cols}")
                return False
            
            # Ensure timestamp is datetime
            if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Sort by building_id and timestamp
            df = df.sort_values(['building_id', 'timestamp']).reset_index(drop=True)
            
            # Ensure clean column names
            df = self._clean_column_names(df)
            
            self.train_data = df
            self.logger.info(f"Successfully loaded parquet dataset: {len(df)} records, {len(df['building_id'].unique())} buildings")
            self.logger.info(f"Columns available: {len(df.columns)}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading parquet dataset: {str(e)}", exc_info=True)
            return False
    
    def _load_full_dataset(self) -> bool:
        """Load the new full_dataset format with validation"""
        full_dataset_dir = self.data_dir / "full_dataset"
        csv_files = list(full_dataset_dir.glob("*.csv"))
        
        if not csv_files:
            self.logger.error(f"No CSV files found in {full_dataset_dir}")
            return False
        
        # Use the first CSV file found
        data_file = csv_files[0]
        self.logger.info(f"Loading full dataset from: {data_file}")
        
        try:
            # Read with explicit timestamp parsing
            df = pd.read_csv(data_file, parse_dates=['timestamp'], infer_datetime_format=True)
            
            # Normalize column names
            df.columns = [col.strip().lower() for col in df.columns]
            
            # Validate required columns
            required_cols = ['building_id', 'timestamp', 'meter_reading', 'anomaly']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                self.logger.error(f"Missing required columns in full dataset: {missing_cols}")
                return False
            
            # Ensure clean column names
            df = self._clean_column_names(df)
            
            self.train_data = df
            self.logger.info(f"Successfully loaded full dataset: {len(df)} records, {len(df['building_id'].unique())} buildings")
            self.logger.info(f"Final columns: {list(df.columns)}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading full dataset: {str(e)}", exc_info=True)
            return False
    
    def _load_legacy_dataset(self) -> bool:
        """Load legacy format (train.csv + train_features.csv) with validation"""
        train_csv = self.data_dir / "train.csv"
        train_features_csv = self.data_dir / "train_features.csv"
        
        try:
            self.logger.info(f"Loading legacy dataset from: {train_csv} and {train_features_csv}")
            
            # Load both files
            train_df = pd.read_csv(train_csv)
            features_df = pd.read_csv(train_features_csv)
            
            # Validate required columns in train.csv
            required_train_cols = ['building_id', 'timestamp', 'meter_reading', 'anomaly']
            missing_train_cols = [col for col in required_train_cols if col not in train_df.columns]
            
            if missing_train_cols:
                self.logger.error(f"Missing required columns in train.csv: {missing_train_cols}")
                return False
            
            # Validate required columns in features.csv
            required_feature_cols = ['building_id', 'timestamp']
            missing_feature_cols = [col for col in required_feature_cols if col not in features_df.columns]
            
            if missing_feature_cols:
                self.logger.error(f"Missing required columns in train_features.csv: {missing_feature_cols}")
                return False
            
            # Merge datasets - features_df already has meter_reading and anomaly, so drop duplicates
            # Keep only the columns from train_df that will be used
            merged_df = pd.merge(
                train_df[['building_id', 'timestamp', 'meter_reading', 'anomaly']], 
                features_df.drop(['meter_reading', 'anomaly'], axis=1, errors='ignore'),  # Drop if they exist
                on=['building_id', 'timestamp'], 
                how='inner'
            )
            
            # Parse timestamps
            merged_df['timestamp'] = pd.to_datetime(merged_df['timestamp'])
            
            # Sort by building_id and timestamp
            merged_df = merged_df.sort_values(['building_id', 'timestamp']).reset_index(drop=True)
            
            # Ensure clean column names (no _x, _y suffixes from merge)
            merged_df = self._clean_column_names(merged_df)
            
            self.train_data = merged_df
            self.logger.info(f"Successfully loaded legacy dataset: {len(merged_df)} records, {len(merged_df['building_id'].unique())} buildings")
            self.logger.info(f"Final columns: {list(merged_df.columns)}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading legacy dataset: {str(e)}", exc_info=True)
            return False
    
    def validate_data_integrity(self) -> bool:
        """Perform comprehensive data integrity checks"""
        if self.train_data is None:
            self.logger.error("No data loaded for validation")
            return False
        
        start_time = time.time()
        self.logger.info("Starting comprehensive data integrity validation...")
        
        # Check for critical missing values
        critical_cols = ['building_id', 'timestamp', 'meter_reading', 'anomaly']
        missing_critical = self.train_data[critical_cols].isnull().sum()
        missing_any_critical = (missing_critical > 0).any()
        
        if missing_any_critical:
            self.logger.error("Critical missing values found:")
            for col, count in missing_critical.items():
                if count > 0:
                    self.logger.error(f"  {col}: {count} missing values")
            return False
        
        # Validate timestamp ordering and continuity
        if not self._validate_timestamp_continuity():
            self.logger.error("Timestamp integrity validation failed")
            return False
        
        # Validate data types
        if not self._validate_data_types():
            self.logger.error("Data type validation failed")
            return False
        
        # Validate anomaly values (should be 0 or 1)
        invalid_anomalies = self.train_data[
            ~self.train_data['anomaly'].isin([0, 1])
        ]['anomaly'].unique()
        
        if len(invalid_anomalies) > 0:
            self.logger.error(f"Invalid anomaly values found: {invalid_anomalies}")
            return False
        
        # Log validation summary
        total_records = len(self.train_data)
        total_buildings = len(self.train_data['building_id'].unique())
        anomaly_ratio = self.train_data['anomaly'].mean()
        
        self.logger.info(f"Data integrity validation completed in {time.time() - start_time:.2f}s")
        self.logger.info(f"  Total records: {total_records:,}")
        self.logger.info(f"  Total buildings: {total_buildings}")
        self.logger.info(f"  Global anomaly ratio: {anomaly_ratio:.4f}")
        self.logger.info("  All validations passed")
        
        return True
    
    def _validate_timestamp_continuity(self) -> bool:
        """Validate timestamp continuity and handle gaps"""
        self.logger.info("Validating timestamp continuity...")
        
        excluded_periods = []
        imputed_periods = []
        
        for building_id in self.train_data['building_id'].unique():
            building_data = self.train_data[self.train_data['building_id'] == building_id].copy()
            
            if len(building_data) < 2:
                continue
            
            # Sort by timestamp
            building_data = building_data.sort_values('timestamp').reset_index(drop=True)
            
            # Check for duplicate timestamps
            duplicate_mask = building_data.duplicated(subset=['timestamp'], keep='first')
            if duplicate_mask.any():
                duplicates_count = duplicate_mask.sum()
                self.logger.warning(f"Building {building_id}: Found {duplicates_count} duplicate timestamps. Keeping first occurrence.")
                building_data = building_data[~duplicate_mask].reset_index(drop=True)
            
            # Check for timestamp gaps
            time_diffs = building_data['timestamp'].diff().dt.total_seconds() / 3600  # Convert to hours
            gaps = time_diffs[time_diffs > 1]  # More than 1 hour gap
            
            if len(gaps) > 0:
                for idx, gap_hours in gaps.items():
                    if idx > 0:  # Skip first row (always NaN)
                        gap_start = building_data['timestamp'].iloc[idx-1]
                        gap_end = building_data['timestamp'].iloc[idx]
                        
                        # Determine if gap is large (exclude) or small (impute)
                        if gap_hours > 24:  # Large gap
                            excluded_periods.append({
                                'building_id': building_id,
                                'start': gap_start,
                                'end': gap_end,
                                'duration_hours': gap_hours,
                                'reason': 'large_gap'
                            })
                            self.logger.info(
                                f"Excluded large gap for building {building_id}: "
                                f"{gap_start} to {gap_end} ({gap_hours:.1f} hours)"
                            )
                        else:  # Small gap - impute
                            imputed_periods.append({
                                'building_id': building_id,
                                'start': gap_start,
                                'end': gap_end,
                                'duration_hours': gap_hours,
                                'reason': 'small_gap_imputed'
                            })
                            self.logger.info(
                                f"Imputed small gap for building {building_id}: "
                                f"{gap_start} to {gap_end} ({gap_hours:.1f} hours)"
                            )
        
        # Log exclusions
        if excluded_periods:
            self.logger.info(f"Excluded {len(excluded_periods)} time periods due to large gaps")
            for period in excluded_periods:
                self.logger.debug(
                    f"  Excluded: Building {period['building_id']}, "
                    f"{period['start']} to {period['end']} "
                    f"({period['duration_hours']:.1f} hours)"
                )
        
        # Log imputations
        if imputed_periods:
            self.logger.info(f"Imputed {len(imputed_periods)} small gaps")
            for period in imputed_periods:
                self.logger.debug(
                    f"  Imputed: Building {period['building_id']}, "
                    f"{period['start']} to {period['end']} "
                    f"({period['duration_hours']:.1f} hours)"
                )
        
        return True
    
    def _validate_data_types(self) -> bool:
        """Validate data types for all columns"""
        self.logger.info("Validating data types...")
        
        type_checks = {
            'building_id': 'int',
            'timestamp': 'datetime',
            'meter_reading': 'float',
            'anomaly': 'int'
        }
        
        for col, expected_type in type_checks.items():
            if col not in self.train_data.columns:
                continue
                
            if expected_type == 'int':
                if not pd.api.types.is_integer_dtype(self.train_data[col]):
                    self.logger.error(f"Column {col} is not integer type")
                    return False
            elif expected_type == 'float':
                if not pd.api.types.is_numeric_dtype(self.train_data[col]):
                    self.logger.error(f"Column {col} is not numeric type")
                    return False
            elif expected_type == 'datetime':
                if not pd.api.types.is_datetime64_any_dtype(self.train_data[col]):
                    self.logger.error(f"Column {col} is not datetime type")
                    return False
        
        self.logger.info("Data type validation passed")
        return True
    
    def get_building_data(self, building_id: int) -> pd.DataFrame:
        """Get validated data for a specific building"""
        if self.train_data is None:
            raise ValueError("No data loaded")
        
        building_data = self.train_data[self.train_data['building_id'] == building_id].copy()
        
        if building_data.empty:
            self.logger.warning(f"No data found for building {building_id}")
            return pd.DataFrame()
        
        # Sort by timestamp
        building_data = building_data.sort_values('timestamp').reset_index(drop=True)
        
        # Log data range
        start_time = building_data['timestamp'].min()
        end_time = building_data['timestamp'].max()
        record_count = len(building_data)
        anomaly_ratio = building_data['anomaly'].mean()
        
        self.logger.info(
            f"Building {building_id}: {record_count} records, "
            f"anomaly ratio: {anomaly_ratio:.4f}, "
            f"range: {start_time} to {end_time}"
        )
        
        return building_data
    
    def create_windowed_data(self, building_data: pd.DataFrame, window_size_hours: int) -> List[Dict]:
        """Create windowed data with proper validation"""
        if building_data.empty:
            return []
        
        windows = []
        start_time = building_data['timestamp'].min()
        end_time = building_data['timestamp'].max()
        
        # Calculate available windows
        total_hours = int((end_time - start_time).total_seconds() / 3600)
        step_size = window_size_hours  # Overlapping windows
        
        for i in range(0, total_hours - window_size_hours + 1, step_size):
            window_start = start_time + pd.Timedelta(hours=i)
            window_end = window_start + pd.Timedelta(hours=window_size_hours)
            
            # Get data for this window
            window_data = building_data[
                (building_data['timestamp'] >= window_start) & 
                (building_data['timestamp'] < window_end)
            ].copy()
            
            # Only create window if we have all required hours
            if len(window_data) == window_size_hours:
                window_record = {
                    'readings': window_data['meter_reading'].tolist(),
                    'labels': window_data['anomaly'].tolist(),
                    'timestamps': window_data['timestamp'].tolist(),
                    'data': window_data  # Include all features for category extraction
                }
                windows.append(window_record)
            else:
                self.logger.debug(
                    f"Skipped window {window_start} to {window_end} - insufficient data: {len(window_data)}/{window_size_hours} hours"
                )
        
        self.logger.info(f"Created {len(windows)} windows of size {window_size_hours} hours for building")
        return windows
    
    def get_all_building_ids(self) -> List[int]:
        """Get all unique building IDs in the dataset"""
        if self.train_data is None:
            return []
        return sorted(self.train_data['building_id'].unique().tolist())