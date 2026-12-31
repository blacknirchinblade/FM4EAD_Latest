"""
Temporal Filter Module
======================

Provides temporal filtering functionality for time series data.
Filters data based on time windows (last N months, last N percent, etc.)
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple
import logging
from datetime import datetime


class TemporalFilter:
    """
    Static class for temporal filtering of time series data.
    
    Provides methods to filter data based on:
    - Last N months of data
    - Last N percent of data
    - Custom date ranges
    """
    
    @staticmethod
    def apply_temporal_filter(
        df: pd.DataFrame,
        last_months: Optional[int] = None,
        last_percent: Optional[float] = None,
        timestamp_col: str = 'timestamp',
        logger: Optional[logging.Logger] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Apply temporal filtering to a DataFrame.
        
        Args:
            df: Input DataFrame with timestamp column
            last_months: Filter to last N months (mutually exclusive with last_percent)
            last_percent: Filter to last N percent of data (0-100)
            timestamp_col: Name of the timestamp column
            logger: Optional logger
            
        Returns:
            Tuple of (filtered DataFrame, metadata dict)
        """
        logger = logger or logging.getLogger(__name__)
        
        # Ensure timestamp column is datetime
        if timestamp_col in df.columns:
            df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        
        original_count = len(df)
        min_date = df[timestamp_col].min()
        max_date = df[timestamp_col].max()
        
        metadata = {
            'original_count': original_count,
            'original_date_range': {
                'start': min_date.isoformat() if pd.notna(min_date) else None,
                'end': max_date.isoformat() if pd.notna(max_date) else None,
            },
            'filter_type': 'full_data_100_percent',
            'last_months': last_months,
            'last_percent': last_percent,
            'filtered_count': original_count,
            'retention_percent': 100.0,
            'filtered_date_range': None,
        }
        
        if last_months is not None and last_months > 0:
            # Filter to last N months
            cutoff_date = max_date - pd.DateOffset(months=last_months)
            filtered_df = df[df[timestamp_col] >= cutoff_date].copy()
            
            metadata['filter_type'] = f'last_{last_months}_months'
            metadata['filtered_count'] = len(filtered_df)
            metadata['retention_percent'] = (len(filtered_df) / original_count) * 100
            metadata['cutoff_date'] = cutoff_date.isoformat()
            metadata['filtered_date_range'] = {
                'start': filtered_df[timestamp_col].min().isoformat(),
                'end': filtered_df[timestamp_col].max().isoformat(),
            }
            
            logger.info(
                f"Temporal filter applied: last {last_months} months, "
                f"retained {len(filtered_df):,}/{original_count:,} records "
                f"({metadata['retention_percent']:.1f}%)"
            )
            
            return filtered_df, metadata
        
        elif last_percent is not None and 0 < last_percent < 100:
            # Filter to last N percent of data
            # Sort by timestamp and take last N%
            df_sorted = df.sort_values(timestamp_col)
            n_keep = int(len(df_sorted) * (last_percent / 100))
            filtered_df = df_sorted.tail(n_keep).copy()
            
            metadata['filter_type'] = f'last_{last_percent:.0f}_percent'
            metadata['filtered_count'] = len(filtered_df)
            metadata['retention_percent'] = (len(filtered_df) / original_count) * 100
            metadata['filtered_date_range'] = {
                'start': filtered_df[timestamp_col].min().isoformat(),
                'end': filtered_df[timestamp_col].max().isoformat(),
            }
            
            logger.info(
                f"Temporal filter applied: last {last_percent}%, "
                f"retained {len(filtered_df):,}/{original_count:,} records"
            )
            
            return filtered_df, metadata
        
        # No filtering applied
        logger.info(f"No temporal filter applied, using full data ({original_count:,} records)")
        return df.copy(), metadata
    
    @staticmethod
    def get_temporal_context_string(metadata: Dict[str, Any]) -> str:
        """
        Generate a human-readable string describing the temporal context.
        
        Args:
            metadata: Metadata dict from apply_temporal_filter
            
        Returns:
            Human-readable description string
        """
        filter_type = metadata.get('filter_type', 'full_data_100_percent')
        retention = metadata.get('retention_percent', 100.0)
        
        if filter_type == 'full_data_100_percent':
            return "Full dataset (100%)"
        
        date_range = metadata.get('filtered_date_range', {})
        start = date_range.get('start', 'Unknown')
        end = date_range.get('end', 'Unknown')
        
        # Parse filter type
        if 'months' in filter_type:
            months = metadata.get('last_months', 0)
            return f"Last {months} months ({retention:.1f}% of data, {start} to {end})"
        elif 'percent' in filter_type:
            percent = metadata.get('last_percent', 100)
            return f"Last {percent:.0f}% of data ({start} to {end})"
        
        return f"{filter_type} ({retention:.1f}% retained)"
    
