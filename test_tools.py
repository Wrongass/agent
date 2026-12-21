import io
import json
from datetime import timedelta

import pytest
import requests
from urllib3 import HTTPResponse

import tools
from tools import check_endpoint, validate_json

USER_SCHEMA = json.dumps({
    "type": "object",
    "required": ["id", "email"],
    "properties": {
        "id": {"type": "integer"},
        "roles": {"type": "array", "items": {"type": "string"}},
    },
})


def mock_get(monkeypatch, status=200, body=b"", headers=None):
    def fake_get(url, **kwargs):
        response = requests.Response()
        response.status_code = status
        response.headers.update(headers or {})
        response.encoding = "utf-8"
        response.elapsed = timedelta(seconds=0.25)
        response.raw = HTTPResponse(body=io.BytesIO(body), preload_content=False)
        return response

    monkeypatch.setattr(tools, "is_public_host", lambda host: True)
    monkeypatch.setattr(tools.requests, "get", fake_get)


def test_check_endpoint_returns_status_and_body(monkeypatch):
    mock_get(monkeypatch, body=b'{"ok": true}', headers={"Content-Type": "application/json"})
    result = check_endpoint.invoke({"url": "https://example.com/api"})
    assert result == '200, 0.25s, application/json\nТело ответа:\n{"ok": true}'


def test_check_endpoint_truncates_long_body(monkeypatch):
    mock_get(monkeypatch, body="ж".encode() * 50000)
    result = check_endpoint.invoke({"url": "https://example.com"})
    assert "обрезано" in result
    assert result.count("ж") == tools.MAX_BODY


def test_check_endpoint_shows_redirect(monkeypatch):
    mock_get(monkeypatch, status=302, headers={"Location": "http://127.0.0.1/"})
    result = check_endpoint.invoke({"url": "https://example.com"})
    assert result.startswith("302")
    assert "Редирект на http://127.0.0.1/" in result


def test_check_endpoint_timeout(monkeypatch):
    def timeout(url, **kwargs):
        raise requests.Timeout()

    monkeypatch.setattr(tools, "is_public_host", lambda host: True)
    monkeypatch.setattr(tools.requests, "get", timeout)
    assert check_endpoint.invoke({"url": "https://example.com"}) == "Запрос не выполнен: Timeout."


@pytest.mark.parametrize("url", [
    "http://localhost:8080/health",
    "http://127.0.0.1",
    "http://10.0.0.5/api",
    "http://192.168.1.1",
    "http://169.254.169.254/latest/meta-data",
    "http://[::1]/",
    "http://[::ffff:127.0.0.1]/",
    "http://127.0.0.1\\@example.com/",
    "http://224.0.0.1/",
])
def test_check_endpoint_rejects_internal_address(monkeypatch, url):
    monkeypatch.setattr(tools.requests, "get", lambda *args, **kwargs: pytest.fail("запрос ушел в сеть"))
    assert "внутренние адреса" in check_endpoint.invoke({"url": url})


@pytest.mark.parametrize("url", ["ftp://example.com", "file:///etc/passwd", "example.com"])
def test_check_endpoint_rejects_other_schemes(url):
    assert "http или https" in check_endpoint.invoke({"url": url})


def test_validate_json_ok():
    data = '{"id": 1, "email": "a@example.com"}'
    assert validate_json.invoke({"data": data, "schema": USER_SCHEMA}) == "JSON соответствует схеме."


def test_validate_json_returns_all_errors_with_path():
    data = '{"id": "1", "roles": ["admin", 5]}'
    result = validate_json.invoke({"data": data, "schema": USER_SCHEMA})
    assert result.startswith("Ошибок: 3")
    assert "$.id:" in result
    assert "$.roles[1]:" in result
    assert "'email' is a required property" in result


def test_validate_json_without_schema():
    assert validate_json.invoke({"data": "[1, 2]"}) == "JSON корректный, схема не передана."


def test_validate_json_broken_json():
    assert "Некорректный JSON" in validate_json.invoke({"data": '{"id": 1,}'})


def test_validate_json_broken_schema():
    assert "Некорректная схема" in validate_json.invoke({"data": "{}", "schema": '{"type": "strin"}'})


@pytest.mark.parametrize("schema", ["5", "[]", "null", '"text"'])
def test_validate_json_schema_not_object(schema):
    result = validate_json.invoke({"data": "{}", "schema": schema})
    assert result == "Некорректная схема: ожидается JSON-объект."


def test_validate_json_does_not_load_external_ref():
    schema = '{"$ref": "http://127.0.0.1/schema.json"}'
    assert "Не найдена ссылка $ref" in validate_json.invoke({"data": "{}", "schema": schema})
