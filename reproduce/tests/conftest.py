import os
from pathlib import Path

import pytest

os.environ["KERAS_BACKEND"] = "torch"  # before keras is first imported
os.environ["SMOKE"] = "1"  # small settings; files go under /tmp only


@pytest.fixture(scope="module")
def nb(request):
    """The test module's notebook script, executed up to its '# ## Run' cell (the library part), as a namespace."""
    src = Path(__file__).resolve().parents[1] / request.module.NOTEBOOK
    code = src.read_text().split("\n# ## Run\n")[0]
    ns = {"__name__": src.stem}
    exec(compile(code, str(src), "exec"), ns)
    return ns
