"""
Configuration Loader — Reads agent prompts from YAML config.
"""
import os
import yaml

_CONFIG_CACHE = None
_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "agent_prompts.yaml",
)


def _load_all() -> dict:
    """Load and cache the full agent config."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is None:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            _CONFIG_CACHE = yaml.safe_load(f)
    return _CONFIG_CACHE


def load_agent_config(agent_name: str) -> dict:
    """Load config for a specific agent by name."""
    all_cfg = _load_all()
    if agent_name not in all_cfg:
        raise ValueError(
            f"Agent '{agent_name}' not found in config. "
            f"Available: {list(all_cfg.keys())}"
        )
    return all_cfg[agent_name]


def reload_config():
    """Force reload config from disk (after edits)."""
    global _CONFIG_CACHE
    _CONFIG_CACHE = None
    return _load_all()
