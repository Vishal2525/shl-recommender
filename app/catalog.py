"""Loads and indexes the scraped SHL catalog. In-memory, read at startup."""
import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog.json"

TEST_TYPE_LABELS = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


@dataclass
class Assessment:
    name: str
    url: str
    test_type: list[str] = field(default_factory=list)
    remote_testing: bool = False
    adaptive_irt: bool = False
    description: str = ""

    @property
    def primary_test_type(self) -> str:
        return self.test_type[0] if self.test_type else ""

    def as_text(self) -> str:
        """Flat text blob used for keyword retrieval."""
        type_labels = " ".join(TEST_TYPE_LABELS.get(t, t) for t in self.test_type)
        return f"{self.name} {self.description} {type_labels}"


def load_catalog(path: Path = DEFAULT_CATALOG_PATH) -> list[Assessment]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [Assessment(**item) for item in raw]
