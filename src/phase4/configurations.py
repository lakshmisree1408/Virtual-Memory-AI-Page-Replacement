"""Validated Stage 4 access to the frozen Stage 3 schemas."""
from src.phase3.config import CONFIGURATIONS, FeatureConfiguration, get_configuration

CANDIDATES = ("E1", "E2", "E3")
BASELINE = "E0"
SEED = 42
EPOCHS = 12
FRAMES = (4, 8, 16, 32, 64)


def validate_configurations() -> None:
    expected = {"E0": (6, 7), "E1": (7, 8), "E2": (6, 8), "E3": (7, 9)}
    for key, dimensions in expected.items():
        config = get_configuration(key)
        if (config.event_dimension, config.query_dimension) != dimensions:
            raise ValueError(f"Invalid dimensions for {key}")
        if config.schema_version != "phase3.features.v1":
            raise ValueError(f"Unsupported schema for {key}")
