import logging

import pytest

from stcp.logging_utils import configure_logging, get_logger


def test_configure_sets_level():
    configure_logging("DEBUG")
    assert logging.getLogger().level == logging.DEBUG
    configure_logging("INFO")


def test_invalid_level_raises():
    with pytest.raises(ValueError):
        configure_logging("LOUD")


def test_get_logger_name():
    assert get_logger("stcp.test").name == "stcp.test"
