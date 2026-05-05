"""
Utility module for Customer Churn Prediction System.

Provides:
- Configuration loading
- Logging setup
- File handling
- Validation helpers
"""

from __future__ import annotations

import os
import json
import logging
from typing import Any, Dict

import yaml


# =========================
# CONFIGURATION
# =========================
def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Load YAML configuration file.

    Args:
        config_path (str): Path to config.yaml

    Returns:
        Dict[str, Any]: Configuration dictionary

    Raises:
        FileNotFoundError: If config file is missing
        ValueError: If YAML is invalid
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        with open(config_path, "r") as file:
            config = yaml.safe_load(file)
        return config
    except yaml.YAMLError as e:
        raise ValueError(f"Error parsing YAML config: {e}") from e


# =========================
# LOGGING SETUP
# =========================
def setup_logging(log_file: str, level: str = "INFO") -> None:
    """
    Setup application logging.

    Updated to support UTF-8 encoding to prevent Unicode errors
    when using emojis or special characters in logs.

    Args:
        log_file (str): Path to log file
        level (str): Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    numeric_level = getattr(logging, level.upper(), logging.INFO)

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),  # ✅ FIX APPLIED
            logging.StreamHandler()
        ],
    )


# =========================
# FILE UTILITIES
# =========================
def ensure_directory(path: str) -> None:
    """
    Ensure directory exists.

    Args:
        path (str): Directory path
    """
    os.makedirs(path, exist_ok=True)


def save_json(data: Dict[str, Any], path: str) -> None:
    """
    Save dictionary as JSON.

    Args:
        data (Dict[str, Any]): Data to save
        path (str): File path
    """
    ensure_directory(os.path.dirname(path))

    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def load_json(path: str) -> Dict[str, Any]:
    """
    Load JSON file.

    Args:
        path (str): File path

    Returns:
        Dict[str, Any]: Loaded JSON data
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"JSON file not found: {path}")

    with open(path, "r") as f:
        return json.load(f)


# =========================
# VALIDATION UTILITIES
# =========================
def validate_dataframe(df, required_columns: list[str]) -> None:
    """
    Validate DataFrame contains required columns.

    Args:
        df (pd.DataFrame): Input DataFrame
        required_columns (list[str]): Expected columns

    Raises:
        ValueError: If missing columns
    """
    missing_cols = [col for col in required_columns if col not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")


def validate_not_empty(df) -> None:
    """
    Ensure DataFrame is not empty.

    Args:
        df (pd.DataFrame): Input DataFrame

    Raises:
        ValueError: If empty
    """
    if df.empty:
        raise ValueError("DataFrame is empty. Cannot proceed.")


# =========================
# ENVIRONMENT HELPERS
# =========================
def get_env_variable(name: str, default: Any = None) -> Any:
    """
    Get environment variable safely.

    Args:
        name (str): Variable name
        default (Any): Default value if not found

    Returns:
        Any: Environment variable value
    """
    return os.getenv(name, default)
