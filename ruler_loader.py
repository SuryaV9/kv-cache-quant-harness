"""Optional RULER test-vector loader.

Loads a small, diverse subset of RULER prompts (open-source benchmark)
for use as stressed conditions inside kvstress.

Requires: pip install datasets
"""

from typing import List, Dict

try:
    from datasets import load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False


# Categories that usually surface failures fastest under quantization / long context
PREFERRED_CATEGORIES = [
    "niah_multikey",
    "niah_multivalue",
    "niah_multiquery",
    "vt",           # variable tracking
    "qa_2",         # HotpotQA-style
]


def load_ruler_subset(max_samples: int = 8, context_hint: str = "4096") -> List[Dict]:
    """
    Return a small list of RULER prompts suitable for stress testing.
    Falls back to empty list if datasets is not installed or download fails.
    """
    if not HAS_DATASETS:
        print("datasets library not installed — RULER loader skipped")
        return []

    try:
        ds = load_dataset("tonychenxyz/ruler-full", "plain", split="validation")
    except Exception as e:
        print(f"Could not load RULER dataset: {e}")
        return []

    selected = []
    for cat in PREFERRED_CATEGORIES:
        subset = ds.filter(lambda x, c=cat: c in x.get("category", "") and context_hint in x.get("category", ""))
        for row in subset.select(range(min(2, len(subset)))):
            selected.append({
                "id": f"ruler_{row.get('category', 'unknown')}",
                "category": "ruler",
                "prompt": row.get("prompt", ""),
                "expected": row.get("answer", row.get("outputs", "")),
                "source": "RULER (Hsieh et al., 2024)",
            })
            if len(selected) >= max_samples:
                return selected
    return selected


def get_ruler_prompts(max_samples: int = 8) -> List[Dict]:
    return load_ruler_subset(max_samples=max_samples)
