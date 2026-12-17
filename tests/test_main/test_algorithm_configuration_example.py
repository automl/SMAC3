from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


def test_algorithm_configuration_example(tmp_path: Path) -> None:
    example = Path(__file__).resolve().parents[2] / "examples/1_basics/11_algorithm_configuration.py"
    result = subprocess.run(
        [sys.executable, str(example)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    costs = re.findall(r"mean simulated latency: (\d+\.\d+) ms", result.stdout)
    assert len(costs) == 2
    default, incumbent = map(float, costs)
    assert default == 451.0
    assert 0 < incumbent < default
