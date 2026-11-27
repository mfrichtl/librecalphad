"""Check maintained workflow links without freezing their prose or migration history."""

from pathlib import Path
import re

import pytest


@pytest.mark.parametrize("relative", [
    "README.md", "AGENTS.md", "docs/candidate-fitting.md",
    "docs/heat-capacity-benchmarks.md",
    "docs/energy-baselines.md",
    "docs/unary-reference-state-export.md",
])
def test_workflow_documentation_local_links_exist(relative):
    repository = Path(__file__).resolve().parents[2]
    path = repository / relative
    text = path.read_text()
    assert len(re.findall(r"^```", text, flags=re.MULTILINE)) % 2 == 0
    prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    for target in re.findall(r"\]\(([^)]+)\)", prose):
        if target.startswith(("http://", "https://", "#")):
            continue
        assert (path.parent / target.split("#", 1)[0]).is_file(), (relative, target)
