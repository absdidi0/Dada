import os
import json
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from dotenv import load_dotenv


def load_config(config_path: str = None) -> Dict:
    if config_path is None:
        config_path = Path(__file__).parent.parent / "config" / "settings.py"
    
    with open(config_path, 'r') as f:
        content = f.read()
    
    config = {}
    exec(content, config)
    
    return {k: v for k, v in config.items() if not k.startswith('_')}


def load_json(filepath: str) -> Dict:
    with open(filepath, 'r') as f:
        return json.load(f)


def save_json(data: Dict, filepath: str):
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_yaml(filepath: str) -> Dict:
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)


def save_yaml(data: Dict, filepath: str):
    with open(filepath, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b != 0 else default


def clamp(value: float, min_value: float, max_value: float) -> float:
    return max(min_value, min(value, max_value))


def round_price(price: float, digits: int = 2) -> float:
    return round(price, digits)


def calculate_percentage_change(old_value: float, new_value: float) -> float:
    if old_value == 0:
        return 0
    return (new_value - old_value) / old_value


def format_currency(amount: float, currency: str = 'USD') -> str:
    return f"{currency} {amount:,.2f}"


def format_percentage(value: float) -> str:
    return f"{value * 100:.2f}%"


def retry(func, max_attempts: int = 3, delay: float = 1.0):
    import time
    
    for attempt in range(max_attempts):
        try:
            return func()
        except Exception as e:
            if attempt == max_attempts - 1:
                raise
            time.sleep(delay)


def batch_items(items: list, batch_size: int) -> list:
    return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]


def get_project_root() -> Path:
    return Path(__file__).parent.parent


def get_env(key: str, default: Any = None) -> Any:
    return os.getenv(key, default)
