"""
Enhanced logging utilities for comprehensive experiment tracking
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import logging
import time
import psutil
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from pathlib import Path
import json


class EnhancedExperimentLogger:
    """
    Comprehensive experiment logger with advanced tracking capabilities
    """
    
    def __init__(self, logger: logging.Logger, results_dir: Path):
        self.logger = logger
        self.results_dir = results_dir
        self.start_time = datetime.now()
        
        # Tracking dictionaries
        self.window_timings = []
        self.error_counts = {}
        self.retry_stats = {}
        self.api_call_stats = {'success': 0, 'failure': 0, 'total': 0}
        self.memory_snapshots = []
        self.building_progress = {}
        
    def log_data_validation(self, validation_results: Dict[str, Any]):
        """
        Log comprehensive data validation results
        
        Args:
            validation_results: Dict with validation metrics
        """
        self.logger.info("\n" + "="*80)
        self.logger.info("📊 DATA VALIDATION RESULTS")
        self.logger.info("="*80)
        
        total_records = validation_results.get('total_records', 0)
        n_buildings = validation_results.get('n_buildings', 0)
        records_per_building = validation_results.get('records_per_building', 0)
        
        self.logger.info(f"  Total records: {total_records:,}")
        self.logger.info(f"  Unique buildings: {n_buildings}")
        self.logger.info(f"  Records per building: {records_per_building:,}")
        
        # Expected vs actual
        expected_hourly = 8784 * n_buildings  # 366 days * 24 hours * buildings
        expected_daily_windows = 365 * n_buildings
        
        if total_records == expected_hourly:
            self.logger.info(f"  ✅ Record count matches expected (hourly): {expected_hourly:,}")
        else:
            diff = abs(total_records - expected_hourly)
            self.logger.warning(f"  ⚠️  Record count mismatch: {diff:,} records difference")
        
        self.logger.info(f"  Expected daily windows (365 * {n_buildings}): {expected_daily_windows:,}")
        
        # Per-building consistency
        if validation_results.get('consistent_buildings', True):
            self.logger.info(f"  ✅ All buildings have consistent record counts")
        else:
            inconsistent = validation_results.get('inconsistent_building_ids', [])
            self.logger.warning(f"  ⚠️  Inconsistent buildings: {inconsistent[:10]}")
        
        # Missing buildings
        missing = validation_results.get('missing_buildings', [])
        if not missing:
            self.logger.info(f"  ✅ All expected buildings present")
        else:
            self.logger.error(f"  ❌ Missing buildings: {missing}")
        
        self.logger.info("="*80 + "\n")
    
    def log_experiment_progress(self, current: int, total: int, 
                               building_id: int, elapsed: float):
        """
        Log detailed experiment progress with ETA
        
        Args:
            current: Current window/item number
            total: Total windows/items
            building_id: Current building being processed
            elapsed: Elapsed time in seconds
        """
        pct = (current / total * 100) if total > 0 else 0
        
        # Calculate ETA
        if current > 0:
            avg_time_per_item = elapsed / current
            remaining = total - current
            eta_seconds = avg_time_per_item * remaining
            eta = str(timedelta(seconds=int(eta_seconds)))
        else:
            eta = "calculating..."
        
        # Log progress
        self.logger.info(
            f"🔄 Building {building_id}: {current}/{total} ({pct:.1f}%) | "
            f"Elapsed: {elapsed:.1f}s | ETA: {eta}"
        )
        
        # Track building progress
        self.building_progress[building_id] = {
            'progress': pct,
            'completed': current,
            'total': total,
            'eta_seconds': eta_seconds if current > 0 else 0
        }
    
    def log_window_processing(self, building_id: int, window_idx: int, 
                             duration: float, success: bool, 
                             retry_count: int = 0, error_msg: str = ""):
        """
        Log individual window processing details
        
        Args:
            building_id: Building ID
            window_idx: Window index
            duration: Processing time in seconds
            success: Whether processing succeeded
            retry_count: Number of retries attempted
            error_msg: Error message if failed
        """
        # Track timing
        self.window_timings.append({
            'building_id': building_id,
            'window_idx': window_idx,
            'duration': duration,
            'success': success,
            'retry_count': retry_count,
            'timestamp': datetime.now().isoformat()
        })
        
        status = "✅ SUCCESS" if success else "❌ FAILED"
        retry_info = f" (retries: {retry_count})" if retry_count > 0 else ""
        
        self.logger.debug(
            f"{status} Building {building_id} Window {window_idx}: "
            f"{duration:.2f}s{retry_info}"
        )
        
        if not success:
            self.logger.error(f"  Error: {error_msg}")
            
            # Track error types
            error_type = self._categorize_error(error_msg)
            self.error_counts[error_type] = self.error_counts.get(error_type, 0) + 1
    
    def log_api_call(self, model_name: str, success: bool, 
                    response_time: float, error_msg: str = ""):
        """
        Log LLM API call statistics
        
        Args:
            model_name: Name of the model
            success: Whether call succeeded
            response_time: Response time in seconds
            error_msg: Error message if failed
        """
        self.api_call_stats['total'] += 1
        
        if success:
            self.api_call_stats['success'] += 1
            self.logger.debug(
                f"API Call [{model_name}]: SUCCESS in {response_time:.2f}s"
            )
        else:
            self.api_call_stats['failure'] += 1
            self.logger.warning(
                f"API Call [{model_name}]: FAILED after {response_time:.2f}s - {error_msg}"
            )
        
        # Log success rate periodically
        if self.api_call_stats['total'] % 10 == 0:
            success_rate = (self.api_call_stats['success'] / 
                          self.api_call_stats['total'] * 100)
            self.logger.info(
                f"📞 API Success Rate: {success_rate:.1f}% "
                f"({self.api_call_stats['success']}/{self.api_call_stats['total']})"
            )
    
    def log_memory_usage(self, context: str = ""):
        """
        Log current memory usage
        
        Args:
            context: Context description
        """
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / 1024 / 1024
        cpu_percent = process.cpu_percent(interval=0.1)
        
        snapshot = {
            'timestamp': datetime.now().isoformat(),
            'context': context,
            'memory_mb': memory_mb,
            'cpu_percent': cpu_percent
        }
        self.memory_snapshots.append(snapshot)
        
        self.logger.debug(
            f"💾 Memory: {memory_mb:.1f} MB | CPU: {cpu_percent:.1f}%"
            f"{' - ' + context if context else ''}"
        )
        
        # Warn if memory is high
        if memory_mb > 4096:  # > 4GB
            self.logger.warning(
                f"⚠️  High memory usage: {memory_mb:.1f} MB"
            )
    
    def log_retry_attempt(self, building_id: int, window_idx: int, 
                         attempt: int, max_attempts: int, reason: str):
        """
        Log retry attempt with reason
        
        Args:
            building_id: Building ID
            window_idx: Window index
            attempt: Current attempt number
            max_attempts: Maximum attempts allowed
            reason: Reason for retry
        """
        key = f"{building_id}_{window_idx}"
        if key not in self.retry_stats:
            self.retry_stats[key] = []
        
        self.retry_stats[key].append({
            'attempt': attempt,
            'reason': reason,
            'timestamp': datetime.now().isoformat()
        })
        
        self.logger.warning(
            f"🔄 Retry {attempt}/{max_attempts} - Building {building_id} "
            f"Window {window_idx}: {reason}"
        )
    
    def log_experiment_summary(self):
        """
        Log comprehensive experiment summary at the end
        """
        duration = datetime.now() - self.start_time
        
        self.logger.info("\n" + "="*80)
        self.logger.info("📋 EXPERIMENT SUMMARY")
        self.logger.info("="*80)
        
        # Duration
        self.logger.info(f"\n⏱️  Duration: {duration}")
        self.logger.info(f"  Total seconds: {duration.total_seconds():.2f}s")
        
        # Window statistics
        if self.window_timings:
            total_windows = len(self.window_timings)
            successful_windows = sum(1 for w in self.window_timings if w['success'])
            avg_duration = sum(w['duration'] for w in self.window_timings) / total_windows
            
            self.logger.info(f"\n📊 Window Processing:")
            self.logger.info(f"  Total windows: {total_windows}")
            self.logger.info(f"  Successful: {successful_windows} ({successful_windows/total_windows*100:.1f}%)")
            self.logger.info(f"  Failed: {total_windows - successful_windows}")
            self.logger.info(f"  Average duration: {avg_duration:.2f}s")
        
        # API statistics
        if self.api_call_stats['total'] > 0:
            success_rate = (self.api_call_stats['success'] / 
                          self.api_call_stats['total'] * 100)
            self.logger.info(f"\n📞 API Call Statistics:")
            self.logger.info(f"  Total calls: {self.api_call_stats['total']}")
            self.logger.info(f"  Successful: {self.api_call_stats['success']}")
            self.logger.info(f"  Failed: {self.api_call_stats['failure']}")
            self.logger.info(f"  Success rate: {success_rate:.1f}%")
        
        # Error summary
        if self.error_counts:
            self.logger.info(f"\n❌ Error Summary:")
            for error_type, count in sorted(self.error_counts.items(), 
                                          key=lambda x: x[1], reverse=True):
                self.logger.info(f"  {error_type}: {count}")
        
        # Retry summary
        if self.retry_stats:
            total_retries = sum(len(attempts) for attempts in self.retry_stats.values())
            self.logger.info(f"\n🔄 Retry Summary:")
            self.logger.info(f"  Windows requiring retries: {len(self.retry_stats)}")
            self.logger.info(f"  Total retry attempts: {total_retries}")
        
        # Memory summary
        if self.memory_snapshots:
            avg_memory = sum(s['memory_mb'] for s in self.memory_snapshots) / len(self.memory_snapshots)
            max_memory = max(s['memory_mb'] for s in self.memory_snapshots)
            self.logger.info(f"\n💾 Memory Usage:")
            self.logger.info(f"  Average: {avg_memory:.1f} MB")
            self.logger.info(f"  Peak: {max_memory:.1f} MB")
        
        self.logger.info("\n" + "="*80 + "\n")
        
        # Save detailed logs to JSON
        self._save_detailed_logs()
    
    def _categorize_error(self, error_msg: str) -> str:
        """Categorize error message into type"""
        error_msg_lower = error_msg.lower()
        
        if 'json' in error_msg_lower or 'parse' in error_msg_lower:
            return 'PARSING_ERROR'
        elif 'timeout' in error_msg_lower:
            return 'TIMEOUT_ERROR'
        elif 'api' in error_msg_lower or 'connection' in error_msg_lower:
            return 'API_ERROR'
        elif 'length' in error_msg_lower or 'mismatch' in error_msg_lower:
            return 'LENGTH_MISMATCH'
        elif 'memory' in error_msg_lower:
            return 'MEMORY_ERROR'
        else:
            return 'UNKNOWN_ERROR'
    
    def _save_detailed_logs(self):
        """Save detailed logs to JSON file"""
        logs_dir = self.results_dir / "logs"
        logs_dir.mkdir(exist_ok=True, parents=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = logs_dir / f"detailed_logs_{timestamp}.json"
        
        detailed_logs = {
            'experiment_duration_seconds': (datetime.now() - self.start_time).total_seconds(),
            'window_timings': self.window_timings,
            'error_counts': self.error_counts,
            'retry_stats': self.retry_stats,
            'api_call_stats': self.api_call_stats,
            'memory_snapshots': self.memory_snapshots,
            'building_progress': self.building_progress
        }
        
        with open(log_file, 'w') as f:
            json.dump(detailed_logs, f, indent=2)
        
        self.logger.info(f"📝 Detailed logs saved to: {log_file}")
