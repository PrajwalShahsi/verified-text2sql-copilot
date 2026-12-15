"""Shared pytest fixtures for Verified Text-to-SQL Copilot tests."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_demo_warehouse import build_demo_warehouse
from src.guardrails import SQLGuardrail
from src.semantic_layer import SemanticLayer


@pytest.fixture(scope="session")
def semantic_layer() -> SemanticLayer:
    return SemanticLayer.from_yaml(PROJECT_ROOT / "semantic_layer.yaml")


@pytest.fixture(scope="session")
def guardrail(semantic_layer: SemanticLayer) -> SQLGuardrail:
    return SQLGuardrail(semantic_layer=semantic_layer, default_limit=1000)


@pytest.fixture(scope="session")
def demo_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_dir = tmp_path_factory.mktemp("demo_wh")
    db_file = db_dir / "test_demo_warehouse.duckdb"
    build_demo_warehouse(output_path=db_file, seed=42)
    return db_file
