"""
Environment variable loader for GAM LangGraph.
"""
import os
from pathlib import Path


def load_env():
    """Load environment variables from .env file if it exists."""
    # Prefer project-root .env, but also allow running from repo root (cwd).
    env_candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for env_file in env_candidates:
        if not env_file.exists():
            continue
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    # Do not overwrite existing env vars.
                    if key and key not in os.environ:
                        os.environ[key] = value
        break
