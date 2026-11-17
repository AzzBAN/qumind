"""Suite registry. Add a suite by importing it here; the mapping is read-only at runtime."""

from collections.abc import Mapping
from types import MappingProxyType

from evals.suite import Suite
from evals.suites.full import FULL
from evals.suites.smoke import SMOKE

SUITES: Mapping[str, Suite] = MappingProxyType({suite.name: suite for suite in (SMOKE, FULL)})
