import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

_RESERVED = frozenset(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class JsonLineFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for k, v in record.__dict__.items():
            if k not in _RESERVED:
                d[k] = v
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d, default=str)


def get_structured_logger(n: str = "privaud", lv: int | str = logging.INFO) -> logging.Logger:
    lg = logging.getLogger(n)
    if not any(isinstance(h.formatter, JsonLineFormatter) for h in lg.handlers):
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(JsonLineFormatter())
        lg.addHandler(h)
    lg.setLevel(lv)
    lg.propagate = False
    return lg


def log_structured_event(lg: logging.Logger, ev: str, lv: int = logging.INFO, **kw: Any) -> None:
    lg.log(lv, ev, extra=kw)
