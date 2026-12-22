import json
import logging

import privaud
from privaud.logs import JsonLineFormatter, get_structured_logger, log_structured_event


def test_package_imports_and_has_version() -> None:
    assert isinstance(privaud.__version__, str)


def test_structured_logger_emits_json_with_fields() -> None:
    lg = get_structured_logger("privaud.test")
    r = logging.LogRecord("privaud.test", logging.INFO, __file__, 1, "run_started", None, None)
    r.seed = 3
    d = json.loads(JsonLineFormatter().format(r))
    assert d["event"] == "run_started"
    assert d["seed"] == 3
    assert d["level"] == "INFO"
    log_structured_event(lg, "noop", seed=0)
