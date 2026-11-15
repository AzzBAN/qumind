import inspect
import re

from qumind.core import errors
from qumind.core.errors import ConfigurationError, QumindError


def _all_error_classes() -> list[type[QumindError]]:
    return [
        c
        for _, c in inspect.getmembers(errors, inspect.isclass)
        if issubclass(c, QumindError) and c is not QumindError
    ]


def test_error_codes_are_unique_snake_case() -> None:
    codes = [c.code for c in _all_error_classes()]

    assert len(codes) == len(set(codes))
    assert all(re.fullmatch(r"[a-z][a-z0-9]*(_[a-z0-9]+)*", code) for code in codes)


def test_error_carries_client_safe_message_and_data() -> None:
    err = ConfigurationError("Bad setup", data={"field": "x"})

    assert err.code == "configuration_error"
    assert err.message == "Bad setup"
    assert err.data == {"field": "x"}
    assert str(err) == "Bad setup"


def test_error_uses_default_message_when_none_given() -> None:
    assert errors.NotFoundError().message == "Resource not found"
