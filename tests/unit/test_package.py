import re

import qumind


def test_package_exposes_version() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", qumind.__version__)
