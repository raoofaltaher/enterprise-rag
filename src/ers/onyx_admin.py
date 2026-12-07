from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import httpx2

HAIKU_MODEL = "claude-haiku-5-5"
LOCAL_MODEL = "qwen3-4b-instruct-2507"
LOCAL_API_BASE = "http://llama-server:8080"
LOCAL_MAX_INPUT_TOKENS = 12288
ANTHROPIC_PROVIDER = "Anthropic"
LOCAL_PROVIDER = "Local llama.cpp"
TOKEN_NAME = "enterprise-rag"
_PROVIDER_PATH = "/admin/llm/provider"
_TIMEOUT = 120.0


@dataclass(frozen=True)
class ModelTarget:
    provider_name: str
    model_name: str


HAIKU = ModelTarget(ANTHROPIC_PROVIDER, HAIKU_MODEL)
LOCAL = ModelTarget(LOCAL_PROVIDER, LOCAL_MODEL)


class OnyxAdminError(Exception):
    pass


def describe_error(response: httpx2.Response) -> str:
    parts = [f"status={response.status_code}"]
    try:
        body = response.json()
    except ValueError:
        return parts[0]
    if not isinstance(body, dict):
        return parts[0]
    if body.get("error_code") is not None:
        parts.append(f"error_code={body['error_code']}")
    detail = body.get("detail")
    if isinstance(detail, list):
        parts.extend(
            f"type={item.get('type')} msg={item.get('msg')}"
            for item in detail
            if isinstance(item, dict)
        )
    return " ".join(parts)


def _check(response: httpx2.Response, operation: str, *secrets: str) -> None:
    if response.is_success:
        return
    error = describe_error(response)
    for secret in secrets:
        if secret:
            error = error.replace(secret, "[redacted]")
    raise OnyxAdminError(f"{operation}: {error}")


def _provider_id(body: object) -> int:
    provider_id = body.get("id") if isinstance(body, dict) else None
    if type(provider_id) is not int:
        raise OnyxAdminError("Onyx returned an invalid provider response")
    return provider_id


def anthropic_provider_body(api_key: str) -> dict:
    return {
        "name": ANTHROPIC_PROVIDER,
        "provider": "anthropic",
        "api_key": api_key,
        "api_key_changed": True,
        "is_public": True,
        "is_auto_mode": False,
        "model_configurations": [{"name": HAIKU_MODEL, "is_visible": True}],
    }


def local_provider_body() -> dict:
    return {
        "name": LOCAL_PROVIDER,
        "provider": "openai_compatible",
        "api_base": LOCAL_API_BASE,
        "is_public": True,
        "is_auto_mode": False,
        "model_configurations": [
            {"name": LOCAL_MODEL, "is_visible": True, "max_input_tokens": LOCAL_MAX_INPUT_TOKENS}
        ],
    }


def create_token(
    base_url: str, email: str, password: str, http: httpx2.Client | None = None
) -> str:
    base = base_url.rstrip("/")
    try:
        with (
            nullcontext(http)
            if http is not None
            else httpx2.Client(timeout=_TIMEOUT, trust_env=False) as client
        ):
            register = client.post(
                f"{base}/auth/register", json={"email": email, "password": password}
            )
            if register.status_code != 400:
                _check(register, "Register Onyx admin", email, password)
            login = client.post(
                f"{base}/auth/login", data={"username": email, "password": password}
            )
            _check(login, "Log in to Onyx", email, password)
            created = client.post(
                f"{base}/user/pats",
                json={"name": TOKEN_NAME, "expiration_days": None, "scopes": None},
            )
            _check(created, "Create Onyx token", email, password)
            token = created.json()["token"]
    except (httpx2.RequestError, httpx2.InvalidURL) as error:
        raise OnyxAdminError(f"Onyx token request failed: {type(error).__name__}") from None
    except (KeyError, TypeError, ValueError):
        raise OnyxAdminError("Onyx returned an invalid token response") from None
    if not isinstance(token, str) or not token:
        raise OnyxAdminError("Onyx returned an invalid token response")
    return token


@dataclass(repr=False)
class OnyxAdmin:
    base_url: str
    token: str = field(repr=False)
    http: httpx2.Client | None = field(default=None, repr=False)

    def _request(self, method: str, path: str, **kwargs) -> httpx2.Response:
        url = self.base_url.rstrip("/") + path
        headers = {"Authorization": f"Bearer {self.token}"}
        try:
            if self.http is not None:
                return self.http.request(method, url, headers=headers, **kwargs)
            with httpx2.Client(timeout=_TIMEOUT, trust_env=False) as client:
                return client.request(method, url, headers=headers, **kwargs)
        except (httpx2.RequestError, httpx2.InvalidURL) as error:
            raise OnyxAdminError(f"{method} {path}: {type(error).__name__}") from None

    def token_works(self) -> bool:
        response = self._request("GET", "/me")
        if response.status_code in (401, 403):
            return False
        _check(response, "Check Onyx token", self.token)
        return response.status_code == 200

    def has_admin_rights(self) -> bool:
        response = self._request("GET", _PROVIDER_PATH)
        if response.status_code in (401, 403):
            return False
        _check(response, "Check Onyx admin rights", self.token)
        return response.status_code == 200

    def _providers(self) -> dict:
        response = self._request("GET", _PROVIDER_PATH)
        _check(response, "List Onyx providers", self.token)
        try:
            data = response.json()
        except ValueError:
            raise OnyxAdminError("Onyx returned an invalid provider response") from None
        if not isinstance(data, dict):
            raise OnyxAdminError("Onyx returned an invalid provider response")
        return data

    def provider_id(self, name: str) -> int | None:
        providers = self._providers().get("providers")
        if not isinstance(providers, list):
            raise OnyxAdminError("Onyx returned an invalid provider response")
        for provider in providers:
            if not isinstance(provider, dict) or not isinstance(provider.get("name"), str):
                raise OnyxAdminError("Onyx returned an invalid provider response")
            if provider["name"] == name:
                return _provider_id(provider)
        return None

    def upsert_provider(self, body: dict) -> int:
        existing = self.provider_id(body["name"])
        payload = body if existing is None else {**body, "id": existing}
        response = self._request(
            "PUT",
            _PROVIDER_PATH,
            params={"is_creation": "true" if existing is None else "false"},
            json=payload,
        )
        _check(response, f"Save provider {body['name']}", self.token, body.get("api_key", ""))
        try:
            result = response.json()
        except ValueError:
            raise OnyxAdminError("Onyx returned an invalid provider response") from None
        return _provider_id(result)

    def use_models(self, target: ModelTarget) -> None:
        provider_id = self.provider_id(target.provider_name)
        if provider_id is None:
            raise OnyxAdminError(f"Unknown Onyx provider: {target.provider_name}")
        body = {"provider_id": provider_id, "model_name": target.model_name}
        for path in ("/admin/llm/default", "/admin/llm/default-search-selection"):
            response = self._request("POST", path, json=body)
            _check(response, f"Set {path}", self.token)

    def active_models(self) -> tuple[str, str]:
        data = self._providers()
        try:
            return data["default_text"]["model_name"], data["default_search_selection"][
                "model_name"
            ]
        except (KeyError, TypeError):
            raise OnyxAdminError("Onyx did not return both default models") from None


def bootstrap(env_path: Path, http: httpx2.Client | None = None) -> list[str]:
    from ers.stack import read_env_file, set_env_value

    values = read_env_file(env_path)
    for name in ("ONYX_URL", "ONYX_ADMIN_EMAIL", "ONYX_ADMIN_PASSWORD", "ANTHROPIC_API_KEY"):
        if not values.get(name):
            raise OnyxAdminError(f"{name} is required")
    base = values["ONYX_URL"]
    token = values.get("ONYX_PAT", "")
    with (
        nullcontext(http)
        if http is not None
        else httpx2.Client(timeout=_TIMEOUT, trust_env=False) as client
    ):
        admin = OnyxAdmin(base, token, client)
        if token and admin.token_works():
            message = "Reused the existing Onyx token"
        else:
            token = create_token(
                base, values["ONYX_ADMIN_EMAIL"], values["ONYX_ADMIN_PASSWORD"], client
            )
            set_env_value(env_path, "ONYX_PAT", token)
            admin = OnyxAdmin(base, token, client)
            message = "Wrote ONYX_PAT to .env"
        if not admin.has_admin_rights():
            raise OnyxAdminError("Onyx token does not have admin rights")
        admin.upsert_provider(anthropic_provider_body(values["ANTHROPIC_API_KEY"]))
        admin.upsert_provider(local_provider_body())
        admin.use_models(HAIKU)
    return [
        message,
        "Onyx admin rights verified",
        "Saved both Onyx providers",
        f"Selected {HAIKU_MODEL}",
    ]
