import json
import logging

from app.logging_config import JsonFormatter


def test_formatter_writes_one_json_line_with_extra_fields():
    record = logging.LogRecord("x", logging.INFO, "file.py", 1, "hello", None, None)
    record.fields = {"prediction": 123.4}
    line = JsonFormatter().format(record)
    data = json.loads(line)
    assert "\n" not in line
    assert data["message"] == "hello" and data["level"] == "INFO"
    assert data["prediction"] == 123.4
