"""
Enhanced logger configuration for experiments with detailed tracking
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import logging
import sys
from pathlib import Path
from datetime import datetime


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
    
