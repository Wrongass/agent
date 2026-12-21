import ipaddress
import json
import socket
import warnings

import requests
from ddgs import DDGS
from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from langchain.tools import tool
from referencing import Registry
from referencing.exceptions import Unresolvable
from urllib3.util import parse_url

# pydantic предупреждает об аргументе schema в validate_json, на работу это не влияет
warnings.filterwarnings("ignore", message='Field name "schema"')

MAX_BODY = 2000


def is_public_host(host):
    addresses = [ipaddress.ip_address(info[4][0]) for info in socket.getaddrinfo(host, None)]
    return all(ip.is_global and not ip.is_multicast for ip in addresses)


@tool
def check_endpoint(url: str) -> str:
    """Отправляет GET-запрос на URL и возвращает статус, время ответа, content-type и начало тела."""
    try:
        # requests разбирает адрес этим же парсером, поэтому проверяем тот хост, куда уйдет запрос
        parsed = parse_url(url)
        if parsed.scheme not in ("http", "https") or not parsed.host:
            return "Запрос не выполнен: нужен полный адрес с http или https."
        if not is_public_host(parsed.host.strip("[]")):
            return "Запрос не выполнен: localhost и внутренние адреса проверять нельзя."

        # редирект может вести на внутренний адрес, поэтому сами по нему не переходим
        with requests.get(url, timeout=10, allow_redirects=False, stream=True) as response:
            raw = response.raw.read(MAX_BODY * 4, decode_content=True)
            body = raw.decode(response.encoding or "utf-8", errors="replace")
    except socket.gaierror:
        return "Запрос не выполнен: не удалось определить адрес хоста."
    except Exception as e:
        return f"Запрос не выполнен: {type(e).__name__}."

    content_type = response.headers.get("Content-Type", "content-type не указан")
    result = f"{response.status_code}, {response.elapsed.total_seconds():.2f}s, {content_type}"
    if "Location" in response.headers:
        result += f"\nРедирект на {response.headers['Location']}"
    if not body:
        return result + "\nТело ответа пустое."
    if len(body) > MAX_BODY:
        return result + f"\nТело ответа (обрезано до {MAX_BODY} символов):\n{body[:MAX_BODY]}"
    return result + f"\nТело ответа:\n{body}"


@tool
def validate_json(data: str, schema: str = "") -> str:
    """Проверяет JSON по JSON Schema и возвращает ошибки с путем до поля. Без схемы проверяет только синтаксис. Оба аргумента передаются строкой."""
    try:
        document = json.loads(data)
    except json.JSONDecodeError as e:
        return f"Некорректный JSON: {e.msg}, строка {e.lineno}, позиция {e.colno}."
    if not schema:
        return "JSON корректный, схема не передана."

    try:
        json_schema = json.loads(schema)
        if not isinstance(json_schema, dict):
            return "Некорректная схема: ожидается JSON-объект."
        validator_class = validator_for(json_schema)
        validator_class.check_schema(json_schema)
        # с пустым Registry внешние $ref не скачиваются
        validator = validator_class(json_schema, registry=Registry())
        errors = [f"{error.json_path}: {error.message}" for error in validator.iter_errors(document)]
    except json.JSONDecodeError as e:
        return f"Схема не разобрана как JSON: {e.msg}, строка {e.lineno}, позиция {e.colno}."
    except SchemaError as e:
        return f"Некорректная схема: {e.message}"
    except Unresolvable as e:
        return f"Не найдена ссылка $ref в схеме: {e.ref}"

    if not errors:
        return "JSON соответствует схеме."
    return f"Ошибок: {len(errors)}\n" + "\n".join(errors)


@tool
def web_search(query: str) -> str:
    """Ищет в интернете текст ошибки, причины HTTP-статуса и другую справочную информацию."""
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=3)
            output = []
            for r in results:
                output.append(f"{r['title']}\n{r['body']}\n{r['href']}\n")
        return "\n---\n".join(output) if output else "Ничего не найдено."
    except Exception as e:
        return f"Ошибка поиска: {type(e).__name__}."


tools = [check_endpoint, validate_json, web_search]
