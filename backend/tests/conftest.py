import os
from pathlib import Path

import pytest

# Keep test records out of the real database. Set before the app reads its settings.
os.environ["MONGODB_DATABASE"] = "mental_wellness_test"

ARTIFACTS = Path(__file__).resolve().parents[2] / "ml" / "artifacts"
TRAINED = any((ARTIFACTS / "text_emotion" / "model").glob("*.safetensors"))

NEEDS_TRAINED_MODELS = {
    "test_text_emotion",
    "test_multimodal",
    "test_crisis",
    "test_integration_text_to_intervention_flow",
    "test_integration_multimodal_flow",
}


def pytest_collection_modifyitems(items):
    if TRAINED:
        return
    skip = pytest.mark.skip(reason="Train the models first: see the training steps in README.md")
    for item in items:
        if item.name in NEEDS_TRAINED_MODELS:
            item.add_marker(skip)
