"""
Config module for environment variable management and future extensibility.
"""

import os
from typing import Optional

def get_env_var(key: str, default: Optional[str] = None) -> str:
    """
    Get environment variable with optional default.
    Args:
        key: Environment variable name.
        default: Default value if not set.
    Returns:
        str: Value of environment variable or default.
    """
    value = os.getenv(key)
    if value is None:
        if default is not None:
            return default
        raise ValueError(f"Environment variable '{key}' not set.")
    return value

# Example usage:
# GROQ_API_KEY = get_env_var("GROQ_API_KEY")
# OPENAI_API_KEY = get_env_var("OPENAI_API_KEY")
