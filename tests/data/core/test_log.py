import logging

from pathssl.data.core.log import LOGGER_NAME, setup_logging


def test_setup_logging_is_idempotent(tmp_path):
    setup_logging(tmp_path / "logs" / "x.log")
    setup_logging(tmp_path / "logs" / "x.log")
    logger = logging.getLogger(LOGGER_NAME)
    assert len([h for h in logger.handlers if getattr(h, "_pathssl_data", False)]) == 2
    logger.info("hello")
    assert "hello" in (tmp_path / "logs" / "x.log").read_text()
