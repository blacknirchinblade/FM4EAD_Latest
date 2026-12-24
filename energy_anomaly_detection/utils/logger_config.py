"""
Enhanced logger configuration for experiments with detailed tracking
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


def setup_experiment_logger(
    results_dir: Path,
    experiment_name: str,
    log_level: str = 'INFO'
) -> logging.Logger:
    """
    Setup comprehensive logging for experiments with file and console output
    
    Args:
        results_dir: Directory to store log files
        experiment_name: Name of the experiment for log file naming
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(experiment_name)
    logger.setLevel(getattr(logging, log_level))
    
    # Remove existing handlers to avoid duplicates
    logger.handlers = []
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    simple_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler (INFO and above, simple format)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)
    
    # File handler for detailed logs (all levels)
    log_dir = results_dir / "logs"
    log_dir.mkdir(exist_ok=True, parents=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{experiment_name}_{timestamp}.log"
    
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)  # Capture everything in file
    file_handler.setFormatter(detailed_formatter)
    logger.addHandler(file_handler)
    
    # File handler for errors only
    error_log_file = log_dir / f"{experiment_name}_{timestamp}_errors.log"
    error_handler = logging.FileHandler(error_log_file, mode='w', encoding='utf-8')
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(detailed_formatter)
    logger.addHandler(error_handler)
    
    logger.info(f"Logging initialized")
    logger.info(f"  • Main log: {log_file.resolve()}")
    logger.info(f"  • Error log: {error_log_file.resolve()}")
    logger.info(f"  • Log level: {log_level}")
    
    return logger


class ExperimentLogger:
    """
    Enhanced logger with experiment-specific tracking capabilities
    """
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.experiment_start_time = datetime.now()
        self.metrics_log = []
        self.timing_log = []
    
    def log_experiment_start(self, config: dict):
        """Log experiment start with configuration"""
        self.logger.info("="*80)
        self.logger.info("🚀 EXPERIMENT STARTED")
        self.logger.info("="*80)
        self.logger.info(f"Start time: {self.experiment_start_time.isoformat()}")
        self.logger.info(f"Configuration: {config}")
    
    def log_experiment_end(self):
        """Log experiment end with duration"""
        end_time = datetime.now()
        duration = end_time - self.experiment_start_time
        
        self.logger.info("="*80)
        self.logger.info("✅ EXPERIMENT COMPLETED")
        self.logger.info("="*80)
        self.logger.info(f"End time: {end_time.isoformat()}")
        self.logger.info(f"Total duration: {duration}")
        self.logger.info(f"Total duration (seconds): {duration.total_seconds():.2f}")
    
    def log_metrics(self, metrics: dict, context: str = ""):
        """Log metrics with optional context"""
        self.metrics_log.append({
            'timestamp': datetime.now().isoformat(),
            'context': context,
            'metrics': metrics
        })
        
        self.logger.info(f"\n📊 METRICS{' - ' + context if context else ''}:")
        for key, value in metrics.items():
            if isinstance(value, float):
                self.logger.info(f"  • {key}: {value:.4f}")
            else:
                self.logger.info(f"  • {key}: {value}")
    
    def log_timing(self, operation: str, duration: float):
        """Log operation timing"""
        self.timing_log.append({
            'timestamp': datetime.now().isoformat(),
            'operation': operation,
            'duration_seconds': duration
        })
        
        self.logger.debug(f"⏱️  {operation}: {duration:.2f}s")
    
    def log_progress(self, current: int, total: int, message: str = ""):
        """Log progress with percentage"""
        pct = (current / total) * 100 if total > 0 else 0
        self.logger.info(f"📈 Progress: {current}/{total} ({pct:.1f}%){' - ' + message if message else ''}")
    
    def log_warning_with_count(self, message: str, warning_type: str = "GENERAL"):
        """Log warning and track count by type"""
        if not hasattr(self, '_warning_counts'):
            self._warning_counts = {}
        
        self._warning_counts[warning_type] = self._warning_counts.get(warning_type, 0) + 1
        self.logger.warning(f"⚠️  [{warning_type}] {message}")
    
    def log_error_with_recovery(self, error: Exception, recovery_action: str = ""):
        """Log error with recovery action"""
        self.logger.error(f"❌ Error: {str(error)}")
        if recovery_action:
            self.logger.info(f"🔧 Recovery action: {recovery_action}")
    
    def get_summary_stats(self) -> dict:
        """Get summary statistics from logged data"""
        return {
            'total_metrics_logged': len(self.metrics_log),
            'total_timings_logged': len(self.timing_log),
            'warning_counts': getattr(self, '_warning_counts', {}),
            'experiment_duration': (datetime.now() - self.experiment_start_time).total_seconds()
        }
