import py_compile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent.parent / "scripts"


@pytest.mark.parametrize("name", ["export_ncnn.py", "benchmark.py"])
def test_script_compiles(name):
    py_compile.compile(str(SCRIPTS / name), doraise=True)
