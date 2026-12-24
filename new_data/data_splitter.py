#!/usr/bin/env python3
"""
Flexible data splitting strategies for time-series anomaly detection
Supports: Temporal, Building-based, and Hybrid splits with K-Fold cross-validation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict
from sklearn.model_selection import KFold, StratifiedKFold
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataSplitter:
    """
    Flexible data splitter supporting multiple strategies for time-series anomaly detection
    """
    
    def __init__(self, dataset_path: str = 'dataset.csv'):
        """
        Initialize data splitter
        
        Args:
            dataset_path: Path to unified dataset.csv
        """
        logger.info(f"📂 Loading dataset: {dataset_path}")
        self.df = pd.read_csv(dataset_path)
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        self.df = self.df.sort_values(['building_id', 'timestamp']).reset_index(drop=True)
        
        logger.info(f"   • Total records: {len(self.df):,}")
        logger.info(f"   • Buildings: {self.df['building_id'].nunique()}")
        logger.info(f"   • Date range: {self.df['timestamp'].min()} to {self.df['timestamp'].max()}")
        logger.info(f"   • Anomaly rate: {self.df['anomaly'].mean()*100:.2f}%")
    
    
    def temporal_split(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        output_dir: str = 'splits/temporal'
    ) -> Dict[str, pd.DataFrame]:
        """
        Temporal split: Split by time, keeping all buildings in each set
        
        Args:
            train_ratio: Proportion for training (e.g., 0.7 = first 70% of time)
            val_ratio: Proportion for validation
            test_ratio: Proportion for testing
            output_dir: Directory to save splits
            
        Returns:
            Dictionary with 'train', 'val', 'test' DataFrames
        """
        logger.info("\n" + "="*80)
        logger.info("STRATEGY 1: TEMPORAL SPLIT")
        logger.info("="*80)
        
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.001, "Ratios must sum to 1.0"
        
        # Get time boundaries
        min_time = self.df['timestamp'].min()
        max_time = self.df['timestamp'].max()
        total_duration = (max_time - min_time).total_seconds()
        
        train_end = min_time + pd.Timedelta(seconds=total_duration * train_ratio)
        val_end = train_end + pd.Timedelta(seconds=total_duration * val_ratio)
        
        logger.info(f"\n⏰ Time boundaries:")
        logger.info(f"   • Train: {min_time} to {train_end}")
        logger.info(f"   • Val:   {train_end} to {val_end}")
        logger.info(f"   • Test:  {val_end} to {max_time}")
        
        # Split data
        train_df = self.df[self.df['timestamp'] < train_end].copy()
        val_df = self.df[(self.df['timestamp'] >= train_end) & (self.df['timestamp'] < val_end)].copy()
        test_df = self.df[self.df['timestamp'] >= val_end].copy()
        
        # Statistics
        self._print_split_stats('TRAIN', train_df)
        self._print_split_stats('VAL', val_df)
        self._print_split_stats('TEST', test_df)
        
        # Save splits
        splits = {'train': train_df, 'val': val_df, 'test': test_df}
        self._save_splits(splits, output_dir)
        
        return splits
    
    
    def temporal_kfold(
        self,
        n_splits: int = 5,
        output_dir: str = 'splits/temporal_kfold'
    ) -> List[Dict[str, pd.DataFrame]]:
        """
        Temporal K-Fold: Split time into K sequential folds
        
        Args:
            n_splits: Number of folds
            output_dir: Directory to save splits
            
        Returns:
            List of fold dictionaries, each with 'train' and 'test' DataFrames
        """
        logger.info("\n" + "="*80)
        logger.info(f"STRATEGY 1b: TEMPORAL K-FOLD (K={n_splits})")
        logger.info("="*80)
        
        # Sort by time
        df_sorted = self.df.sort_values('timestamp').reset_index(drop=True)
        
        # Create time-based folds
        fold_size = len(df_sorted) // n_splits
        folds = []
        
        for fold_idx in range(n_splits):
            logger.info(f"\n📁 Fold {fold_idx + 1}/{n_splits}")
            
            # Test set: fold_idx * fold_size to (fold_idx+1) * fold_size
            test_start = fold_idx * fold_size
            test_end = test_start + fold_size if fold_idx < n_splits - 1 else len(df_sorted)
            
            # Train set: all data before test set
            train_df = df_sorted.iloc[:test_start].copy()
            test_df = df_sorted.iloc[test_start:test_end].copy()
            
            if len(train_df) == 0:
                logger.warning(f"   ⚠️  Fold {fold_idx + 1} has no training data, skipping...")
                continue
            
            self._print_split_stats(f'TRAIN (Fold {fold_idx+1})', train_df)
            self._print_split_stats(f'TEST (Fold {fold_idx+1})', test_df)
            
            folds.append({'train': train_df, 'test': test_df})
            
            # Save fold
            fold_dir = Path(output_dir) / f'fold_{fold_idx+1}'
            self._save_splits({'train': train_df, 'test': test_df}, str(fold_dir))
        
        logger.info(f"\n✅ Created {len(folds)} folds")
        return folds
    
    
    def building_split(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        stratify: bool = True,
        output_dir: str = 'splits/building'
    ) -> Dict[str, pd.DataFrame]:
        """
        Building split with temporal awareness: Split by buildings + maintain temporal ordering
        
        Maintains temporal ordering:
        - Train buildings: First 85% of time (train) 
        - Val buildings: First 85% of time (val on different buildings)
        - Test buildings: Last 15% of time (future prediction on new buildings)
        
        Args:
            train_ratio: Proportion of buildings for training
            val_ratio: Proportion of buildings for validation
            test_ratio: Proportion of buildings for testing
            stratify: Whether to stratify by anomaly rate
            output_dir: Directory to save splits
            
        Returns:
            Dictionary with 'train', 'val', 'test' DataFrames
        """
        logger.info("\n" + "="*80)
        logger.info("STRATEGY 2: BUILDING SPLIT (Temporal-Aware)")
        logger.info("="*80)
        
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.001, "Ratios must sum to 1.0"
        
        # Get unique buildings
        buildings = self.df['building_id'].unique()
        n_buildings = len(buildings)
        
        if stratify:
            logger.info("   • Using stratified split (by anomaly rate)")
            # Calculate anomaly rate per building
            building_anomaly_rates = self.df.groupby('building_id')['anomaly'].mean().to_dict()
            # Create anomaly rate bins for stratification
            anomaly_bins = pd.qcut(
                [building_anomaly_rates[b] for b in buildings],
                q=min(5, n_buildings // 10),  # 5 bins or fewer if not enough buildings
                labels=False,
                duplicates='drop'
            )
        else:
            logger.info("   • Using random split")
            np.random.shuffle(buildings)
            anomaly_bins = None
        
        # Split buildings
        n_train = int(n_buildings * train_ratio)
        n_val = int(n_buildings * val_ratio)
        
        if stratify and anomaly_bins is not None:
            # Stratified split
            from sklearn.model_selection import train_test_split
            train_buildings, temp_buildings, _, temp_bins = train_test_split(
                buildings, anomaly_bins, train_size=train_ratio, stratify=anomaly_bins, random_state=42
            )
            val_buildings, test_buildings = train_test_split(
                temp_buildings, train_size=val_ratio/(val_ratio+test_ratio), stratify=temp_bins, random_state=42
            )
        else:
            # Random split
            train_buildings = buildings[:n_train]
            val_buildings = buildings[n_train:n_train + n_val]
            test_buildings = buildings[n_train + n_val:]
        
        logger.info(f"\n🏢 Building distribution:")
        logger.info(f"   • Train: {len(train_buildings)} buildings")
        logger.info(f"   • Val:   {len(val_buildings)} buildings")
        logger.info(f"   • Test:  {len(test_buildings)} buildings")
        
        # Get data for each building set
        train_df_full = self.df[self.df['building_id'].isin(train_buildings)].copy()
        val_df_full = self.df[self.df['building_id'].isin(val_buildings)].copy()
        test_df_full = self.df[self.df['building_id'].isin(test_buildings)].copy()
        
        # Apply temporal split to maintain time-series integrity
        # Train buildings: use first 85% of time
        train_min = train_df_full['timestamp'].min()
        train_max = train_df_full['timestamp'].max()
        train_duration = (train_max - train_min).total_seconds()
        train_end = train_min + pd.Timedelta(seconds=train_duration * 0.85)
        train_df = train_df_full[train_df_full['timestamp'] < train_end].copy()
        
        # Val buildings: use first 85% of time
        val_min = val_df_full['timestamp'].min()
        val_max = val_df_full['timestamp'].max()
        val_duration = (val_max - val_min).total_seconds()
        val_end = val_min + pd.Timedelta(seconds=val_duration * 0.85)
        val_df = val_df_full[val_df_full['timestamp'] < val_end].copy()
        
        # Test buildings: use last 15% of time (future prediction)
        test_min = test_df_full['timestamp'].min()
        test_max = test_df_full['timestamp'].max()
        test_duration = (test_max - test_min).total_seconds()
        test_start = test_max - pd.Timedelta(seconds=test_duration * 0.15)
        test_df = test_df_full[test_df_full['timestamp'] >= test_start].copy()
        
        logger.info(f"\n⏰ Temporal distribution:")
        logger.info(f"   • Train: First 85% of time ({train_df['timestamp'].min()} to {train_df['timestamp'].max()})")
        logger.info(f"   • Val:   First 85% of time ({val_df['timestamp'].min()} to {val_df['timestamp'].max()})")
        logger.info(f"   • Test:  Last 15% of time ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})")
        
        # Statistics
        self._print_split_stats('TRAIN', train_df)
        self._print_split_stats('VAL', val_df)
        self._print_split_stats('TEST', test_df)
        
        # Save splits
        splits = {'train': train_df, 'val': val_df, 'test': test_df}
        self._save_splits(splits, output_dir)
        
        return splits
    
    
    def hybrid_split(
        self,
        building_train_ratio: float = 0.7,
        time_train_ratio: float = 0.7,
        time_val_ratio: float = 0.15,
        time_test_ratio: float = 0.15,
        output_dir: str = 'splits/hybrid'
    ) -> Dict[str, pd.DataFrame]:
        """
        Hybrid split: Split by both buildings AND time
        
        Train: 70% buildings × 70% time (earliest)
        Val:   70% buildings × 15% time (middle)
        Test:  30% buildings × 15% time (latest)
        
        Args:
            building_train_ratio: Proportion of buildings for train+val
            time_train_ratio: Proportion of time for training
            time_val_ratio: Proportion of time for validation
            time_test_ratio: Proportion of time for testing
            output_dir: Directory to save splits
            
        Returns:
            Dictionary with 'train', 'val', 'test' DataFrames
        """
        logger.info("\n" + "="*80)
        logger.info("STRATEGY 3: HYBRID SPLIT (Buildings + Time)")
        logger.info("="*80)
        
        # Split buildings
        buildings = self.df['building_id'].unique()
        n_buildings = len(buildings)
        n_train_buildings = int(n_buildings * building_train_ratio)
        
        np.random.seed(42)
        np.random.shuffle(buildings)
        train_val_buildings = buildings[:n_train_buildings]
        test_buildings = buildings[n_train_buildings:]
        
        logger.info(f"\n🏢 Building distribution:")
        logger.info(f"   • Train+Val buildings: {len(train_val_buildings)}")
        logger.info(f"   • Test buildings: {len(test_buildings)}")
        
        # Get train+val data
        train_val_df = self.df[self.df['building_id'].isin(train_val_buildings)].copy()
        
        # Split train+val by time
        min_time = train_val_df['timestamp'].min()
        max_time = train_val_df['timestamp'].max()
        total_duration = (max_time - min_time).total_seconds()
        
        train_end = min_time + pd.Timedelta(seconds=total_duration * time_train_ratio)
        val_end = train_end + pd.Timedelta(seconds=total_duration * time_val_ratio)
        
        train_df = train_val_df[train_val_df['timestamp'] < train_end].copy()
        val_df = train_val_df[(train_val_df['timestamp'] >= train_end) & (train_val_df['timestamp'] < val_end)].copy()
        
        # Test set: different buildings, latest time period
        test_df_full = self.df[self.df['building_id'].isin(test_buildings)].copy()
        test_min_time = test_df_full['timestamp'].min()
        test_max_time = test_df_full['timestamp'].max()
        test_duration = (test_max_time - test_min_time).total_seconds()
        test_start = test_max_time - pd.Timedelta(seconds=test_duration * time_test_ratio)
        test_df = test_df_full[test_df_full['timestamp'] >= test_start].copy()
        
        logger.info(f"\n⏰ Time distribution:")
        logger.info(f"   • Train: {train_df['timestamp'].min()} to {train_df['timestamp'].max()}")
        logger.info(f"   • Val:   {val_df['timestamp'].min()} to {val_df['timestamp'].max()}")
        logger.info(f"   • Test:  {test_df['timestamp'].min()} to {test_df['timestamp'].max()}")
        
        # Statistics
        self._print_split_stats('TRAIN', train_df)
        self._print_split_stats('VAL', val_df)
        self._print_split_stats('TEST', test_df)
        
        # Save splits
        splits = {'train': train_df, 'val': val_df, 'test': test_df}
        self._save_splits(splits, output_dir)
        
        return splits
    
    
    def hybrid_kfold(
        self,
        n_splits: int = 5,
        building_ratio: float = 0.8,
        output_dir: str = 'splits/hybrid_kfold'
    ) -> List[Dict[str, pd.DataFrame]]:
        """
        Hybrid K-Fold: Split buildings into K folds, use temporal split within each fold
        
        Maintains temporal ordering:
        - Train buildings: First 85% of time (train) + Last 15% of time (val)
        - Test buildings: Last 15% of time (temporal test)
        
        Args:
            n_splits: Number of folds
            building_ratio: Proportion of buildings for each training fold
            output_dir: Directory to save splits
            
        Returns:
            List of fold dictionaries
        """
        logger.info("\n" + "="*80)
        logger.info(f"STRATEGY 3b: HYBRID K-FOLD (K={n_splits})")
        logger.info("="*80)
        
        # Get unique buildings
        buildings = self.df['building_id'].unique()
        np.random.seed(42)
        np.random.shuffle(buildings)
        
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        folds = []
        
        for fold_idx, (train_building_idx, test_building_idx) in enumerate(kf.split(buildings)):
            logger.info(f"\n📁 Fold {fold_idx + 1}/{n_splits}")
            
            train_buildings = buildings[train_building_idx]
            test_buildings = buildings[test_building_idx]
            
            logger.info(f"   • Train buildings: {len(train_buildings)}")
            logger.info(f"   • Test buildings: {len(test_buildings)}")
            
            # Get data for each set
            train_val_df = self.df[self.df['building_id'].isin(train_buildings)].copy()
            test_df_full = self.df[self.df['building_id'].isin(test_buildings)].copy()
            
            # Temporal split for train/val (first 85% vs last 15% of time)
            min_time = train_val_df['timestamp'].min()
            max_time = train_val_df['timestamp'].max()
            total_duration = (max_time - min_time).total_seconds()
            train_end = min_time + pd.Timedelta(seconds=total_duration * 0.85)  # 85% train, 15% val
            
            train_df = train_val_df[train_val_df['timestamp'] < train_end].copy()
            val_df = train_val_df[train_val_df['timestamp'] >= train_end].copy()
            
            # Temporal split for test (use last 15% of time for test buildings too)
            test_min_time = test_df_full['timestamp'].min()
            test_max_time = test_df_full['timestamp'].max()
            test_duration = (test_max_time - test_min_time).total_seconds()
            test_start = test_max_time - pd.Timedelta(seconds=test_duration * 0.15)
            test_df = test_df_full[test_df_full['timestamp'] >= test_start].copy()
            
            self._print_split_stats(f'TRAIN (Fold {fold_idx+1})', train_df)
            self._print_split_stats(f'VAL (Fold {fold_idx+1})', val_df)
            self._print_split_stats(f'TEST (Fold {fold_idx+1})', test_df)
            
            folds.append({'train': train_df, 'val': val_df, 'test': test_df})
            
            # Save fold
            fold_dir = Path(output_dir) / f'fold_{fold_idx+1}'
            self._save_splits({'train': train_df, 'val': val_df, 'test': test_df}, str(fold_dir))
        
        logger.info(f"\n✅ Created {len(folds)} folds")
        return folds
    
    
    def _print_split_stats(self, name: str, df: pd.DataFrame):
        """Print statistics for a data split"""
        anomaly_count = df['anomaly'].sum()
        anomaly_pct = (anomaly_count / len(df)) * 100 if len(df) > 0 else 0
        
        logger.info(f"\n📊 {name} Statistics:")
        logger.info(f"   • Records: {len(df):,}")
        logger.info(f"   • Buildings: {df['building_id'].nunique()}")
        logger.info(f"   • Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        logger.info(f"   • Anomalies: {anomaly_count:,} ({anomaly_pct:.2f}%)")
        logger.info(f"   • Normal: {len(df) - anomaly_count:,} ({100-anomaly_pct:.2f}%)")
    
    
    def _save_splits(self, splits: Dict[str, pd.DataFrame], output_dir: str):
        """Save data splits to CSV files"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"\n💾 Saving splits to: {output_dir}")
        for split_name, split_df in splits.items():
            filepath = output_path / f'{split_name}.csv'
            split_df.to_csv(filepath, index=False)
            file_size_mb = filepath.stat().st_size / (1024 * 1024)
            logger.info(f"   • {split_name}.csv: {len(split_df):,} records ({file_size_mb:.2f} MB)")


if __name__ == '__main__':
    # Example usage
    splitter = DataSplitter('dataset.csv')
    
    # Strategy 1: Temporal split
    splitter.temporal_split()
    splitter.temporal_kfold(n_splits=5)
    
    # Strategy 2: Building split
    splitter.building_split(stratify=True)
    
    # Strategy 3: Hybrid split
    splitter.hybrid_split()
    splitter.hybrid_kfold(n_splits=5)
