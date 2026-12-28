import json
import os
from typing import Dict, List, Optional
import requests

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(dotenv_path: str = ".env") -> bool:
        """Lightweight fallback .env loader when python-dotenv is not installed."""
        if not os.path.exists(dotenv_path):
            return False
        with open(dotenv_path, "r", encoding="utf-8") as env_file:
            for raw_line in env_file:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
        return True


load_dotenv()

API_URL = os.getenv("HF_API_URL", "https://huggingface.co/api/models")
RAW_DATA_PATH = os.path.join("data", "raw_models.json")

DEFAULT_TASK_CATEGORIES = [
    "text-generation",
    "text2text-generation",
    "image-text-to-text",
    "sentence-similarity",
]


def _build_auth_headers() -> Dict[str, str]:
    """Builds optional Bearer authentication headers from the HF_API_TOKEN .env variable."""
    token = (os.getenv("HF_API_TOKEN") or "").strip()
    if token and token != "your_huggingface_api_token_here":
        return {"Authorization": f"Bearer {token}"}
    return {}


def fetch_models_from_api(
    limit_per_category: int = 100,
    categories: Optional[List[str]] = None,
    limit: Optional[int] = None,
) -> list:
    """Extracts open-source LLM metadata across multiple task categories from the Hugging Face API."""
    if categories is None:
        categories = DEFAULT_TASK_CATEGORIES

    if limit is not None:
        limit_per_category = max(1, limit // len(categories))

    headers = _build_auth_headers()
    auth_mode = "authenticated (.env token)" if headers else "public (no token set in .env)"

    all_raw_data = []
    total_expected = limit_per_category * len(categories)
    print(
        f"[EXTRACT] Requesting top {limit_per_category} models across"
        f" {len(categories)} categories (~{total_expected} total) [{auth_mode}]..."
    )

    for category in categories:
        print(f"  -> Fetching category: '{category}' (limit={limit_per_category})...")
        params = {
            "filter": category,
            "sort": "downloads",
            "direction": "-1",
            "limit": limit_per_category,
            "full": "true",
        }

        response = requests.get(API_URL, params=params, headers=headers, timeout=30)
        response.raise_for_status()

        category_data = response.json()

        for item in category_data:
            if isinstance(item, dict) and not item.get("pipeline_tag"):
                item["pipeline_tag"] = category

        all_raw_data.extend(category_data)
        print(f"     Retrieved {len(category_data)} models for '{category}'.")

    os.makedirs("data", exist_ok=True)
    with open(RAW_DATA_PATH, "w", encoding="utf-8") as file:
        json.dump(all_raw_data, file, indent=2)

    print(
        f"[EXTRACT] Successfully extracted {len(all_raw_data)} total records"
        f" across {len(categories)} categories and saved to '{RAW_DATA_PATH}'."
    )
    return all_raw_data


if __name__ == "__main__":
    fetch_models_from_api(limit_per_category=100)