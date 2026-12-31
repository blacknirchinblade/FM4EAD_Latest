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
    
