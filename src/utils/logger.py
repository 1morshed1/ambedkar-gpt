"""
Logging configuration for the Ambedkar RAG CLI system.
Uses Loguru for enhanced logging with colors and file output.
"""

import sys
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

# Try to import loguru, fall back to standard logging if not available
try:
    from loguru import logger
    LOGURU_AVAILABLE = True
except ImportError:
    import logging
    LOGURU_AVAILABLE = False
    logger = logging.getLogger(__name__)


def setup_logging(
    log_level: str = "INFO",
    log_to_file: bool = True,
    log_file_path: Optional[str] = None,
    rotation: str = "10 MB",
    retention: str = "30 days",
    format_string: Optional[str] = None
) -> None:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_to_file: Whether to log to file
        log_file_path: Path to log file (default: ./logs/app_{date}.log)
        rotation: When to rotate log files (e.g., "10 MB", "1 day")
        retention: How long to keep log files (e.g., "30 days", "10 files")
        format_string: Custom log format string
    """
    
    if LOGURU_AVAILABLE:
        # Remove default handler
        logger.remove()
        
        # Default format string
        if format_string is None:
            format_string = (
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                "<level>{message}</level>"
            )
        
        # Add console handler
        logger.add(
            sys.stderr,
            level=log_level,
            format=format_string,
            colorize=True,
            backtrace=True,
            diagnose=True
        )
        
        # Add file handler if enabled
        if log_to_file:
            if log_file_path is None:
                # Create logs directory if it doesn't exist
                log_dir = Path("./logs")
                log_dir.mkdir(exist_ok=True)
                
                # Generate log file name with timestamp
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                log_file_path = log_dir / f"ambedkar_rag_{timestamp}.log"
            
            logger.add(
                str(log_file_path),
                level=log_level,
                format=format_string,
                rotation=rotation,
                retention=retention,
                compression="zip",
                backtrace=True,
                diagnose=True
            )
        
        logger.info(f"Loguru logging configured with level: {log_level}")
        
    else:
        # Fallback to standard logging
        logging.basicConfig(
            level=getattr(logging, log_level),
            format='%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[
                logging.StreamHandler(sys.stderr)
            ]
        )
        
        if log_to_file:
            if log_file_path is None:
                log_dir = Path("./logs")
                log_dir.mkdir(exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                log_file_path = log_dir / f"ambedkar_rag_{timestamp}.log"
            
            file_handler = logging.FileHandler(log_file_path)
            file_handler.setFormatter(
                logging.Formatter(
                    '%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S'
                )
            )
            logging.getLogger().addHandler(file_handler)
        
        logger.info(f"Standard logging configured with level: {log_level}")


def get_logger(name: Optional[str] = None):
    """
    Get a logger instance.
    
    Args:
        name: Logger name (usually __name__)
    
    Returns:
        Logger instance
    """
    if LOGURU_AVAILABLE:
        return logger
    else:
        import logging
        return logging.getLogger(name)


# Context manager for timing operations
class Timer:
    """Context manager for timing code blocks."""
    
    def __init__(self, operation_name: str):
        self.operation_name = operation_name
        self.start_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        logger.info(f"Starting: {self.operation_name}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        end_time = datetime.now()
        duration = end_time - self.start_time
        logger.info(f"Completed: {self.operation_name} (Duration: {duration.total_seconds():.2f}s)")
        if exc_type:
            logger.error(f"Operation {self.operation_name} failed with error: {exc_val}")


# Decorator for logging function calls
def log_function_call(level: str = "DEBUG"):
    """
    Decorator to log function calls with arguments and return values.
    
    Args:
        level: Log level for the function call logging
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            logger.log(level, f"Calling {func.__name__} with args={args}, kwargs={kwargs}")
            try:
                result = func(*args, **kwargs)
                logger.log(level, f"Function {func.__name__} returned: {result}")
                return result
            except Exception as e:
                logger.error(f"Function {func.__name__} raised exception: {e}")
                raise
        return wrapper
    return decorator


# Helper function for structured logging
def log_structured(event: str, **kwargs):
    """
    Log structured data for better analytics.
    
    Args:
        event: Event name (e.g., "embedding_created", "question_answered")
        **kwargs: Additional structured data
    """
    structured_msg = f"[{event}]"
    for key, value in kwargs.items():
        structured_msg += f" {key}={value}"
    
    logger.info(structured_msg)


# Initialize logging with default settings on import
setup_logging(
    log_level=os.getenv("LOG_LEVEL", "INFO"),
    log_to_file=os.getenv("LOG_TO_FILE", "true").lower() == "true"
)


if __name__ == "__main__":
    # Test logging functionality
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    
    # Test timer
    with Timer("Test operation"):
        import time
        time.sleep(0.5)
    
    # Test structured logging
    log_structured(
        "test_event",
        user="test_user",
        operation="logging_test",
        duration_ms=100
    )