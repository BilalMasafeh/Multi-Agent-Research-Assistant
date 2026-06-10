import json
import re
from typing import Any, Dict, List


def extract_json_object(text: str) -> Dict[str, Any]:
    """
    Extract the first JSON object from an LLM response.
    """
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}

    try:
        return json.loads(match.group(0))
    except Exception:
        return {}


def extract_json_array(text: str) -> List[Dict[str, Any]]:
    """
    Extract the first JSON array from an LLM response.
    """
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        return []
    except Exception:
        pass

    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []

    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, list) else []
    except Exception:
        return []