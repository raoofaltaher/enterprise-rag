import json
from urllib.parse import parse_qs

import httpx2
import pytest

from ers.onyx_admin import (
    HAIKU,
    OnyxAdmin,
    OnyxAdminError,
    anthropic_provider_body,
    bootstrap,
    create_token,
    local_provider_body,
)
from ers.stack import read_env_file

BASE = "http://onyx.test/api"
MODELS = [{"id": 7, "name": "Anthropic"}, {"id": 8, "name": "Local llama.cpp"}]


@pytest.mark.parametrize("register_status", [201, 400])
def test_create_token_flow(register_status):
    requests = []

    def handle(request):
        requests.append(request)
        responses = [
            httpx2.Response(register_status),
            httpx2.Response(204),
            httpx2.Response(201, json={"token": "new-token"}),
        ]
        return responses[len(requests) - 1]

    with httpx2.Client(transport=httpx2.MockTransport(handle)) as http:
        assert create_token(BASE, "admin@example.com", "example-password", http) == "new-token"
    assert [(r.method, r.url.path) for r in requests] == [
        ("POST", "/api/auth/register"),
        ("POST", "/api/auth/login"),
        ("POST", "/api/user/pats"),
    ]
    assert json.loads(requests[0].content) == {
        "email": "admin@example.com",
        "password": "example-password",
    }
    assert parse_qs(requests[1].content.decode()) == {
        "username": ["admin@example.com"],
        "password": ["example-password"],
    }
    assert json.loads(requests[2].content) == {
        "name": "enterprise-rag",
        "expiration_days": None,
        "scopes": None,
    }


@pytest.mark.parametrize("status", [500, 422])
def test_register_error_omits_sensitive_input(status):
    response = httpx2.Response(
        status,
        json={
            "error_code": "VALIDATION",
            "detail": [{"type": "value_error", "msg": "Invalid input", "input": "sk-secret"}],
        },
    )
    with (
        httpx2.Client(transport=httpx2.MockTransport(lambda _: response)) as http,
        pytest.raises(OnyxAdminError, match=str(status)) as error,
    ):
        create_token(BASE, "admin@example.com", "example-password", http)
    assert "sk-secret" not in str(error.value)
    assert "VALIDATION" in str(error.value)
    assert "value_error" in str(error.value)


@pytest.mark.parametrize(
    ("providers", "creation", "provider_id"), [([], "true", None), (MODELS, "false", 7)]
)
def test_upsert_uses_provider_name(providers, creation, provider_id):
    def handle(request):
        if request.method == "GET":
            return httpx2.Response(200, json={"providers": providers})
        assert request.method == "PUT"
        assert request.url.params["is_creation"] == creation
        assert json.loads(request.content).get("id") == provider_id
        return httpx2.Response(200, json={"id": 7})

    with httpx2.Client(transport=httpx2.MockTransport(handle)) as http:
        assert OnyxAdmin(BASE, "t", http).upsert_provider(anthropic_provider_body("k")) == 7


def test_use_models_posts_both():
    paths = []

    def handle(request):
        if request.method == "GET":
            return httpx2.Response(200, json={"providers": MODELS})
        assert request.method == "POST"
        paths.append(request.url.path)
        assert json.loads(request.content) == {"provider_id": 7, "model_name": "claude-haiku-5-5"}
        return httpx2.Response(204)

    with httpx2.Client(transport=httpx2.MockTransport(handle)) as http:
        OnyxAdmin(BASE, "t", http).use_models(HAIKU)
    assert paths == ["/api/admin/llm/default", "/api/admin/llm/default-search-selection"]


def test_use_models_unknown_provider_raises():
    def handle(request):
        assert request.method == "GET"
        return httpx2.Response(200, json={"providers": []})

    with (
        httpx2.Client(transport=httpx2.MockTransport(handle)) as http,
        pytest.raises(OnyxAdminError, match="Anthropic"),
    ):
        OnyxAdmin(BASE, "t", http).use_models(HAIKU)


def test_active_models():
    response = httpx2.Response(
        200,
        json={"default_text": {"model_name": "a"}, "default_search_selection": {"model_name": "b"}},
    )
    with httpx2.Client(transport=httpx2.MockTransport(lambda _: response)) as http:
        assert OnyxAdmin(BASE, "t", http).active_models() == ("a", "b")


def test_provider_bodies():
    assert anthropic_provider_body("k") == {
        "name": "Anthropic",
        "provider": "anthropic",
        "api_key": "k",
        "api_key_changed": True,
        "is_public": True,
        "is_auto_mode": False,
        "model_configurations": [{"name": "claude-haiku-5-5", "is_visible": True}],
    }
    assert local_provider_body() == {
        "name": "Local llama.cpp",
        "provider": "openai_compatible",
        "api_base": "http://llama-server:8080",
        "is_public": True,
        "is_auto_mode": False,
        "model_configurations": [
            {"name": "qwen3-4b-instruct-2507", "is_visible": True, "max_input_tokens": 12288}
        ],
    }


@pytest.mark.parametrize("token_works", [True, False])
def test_bootstrap_reuses_or_replaces_token_and_updates_providers(tmp_path, token_works):
    path = tmp_path / ".env"
    path.write_text(
        f"ONYX_URL={BASE}\nONYX_PAT=old-token\nONYX_ADMIN_EMAIL=admin@example.com\n"
        "ONYX_ADMIN_PASSWORD=local-pass\nANTHROPIC_API_KEY=local-key\n"
    )
    created, updated = [], []

    def handle(request):
        route = request.url.path.removeprefix("/api")
        if route == "/me":
            return httpx2.Response(200 if token_works else 401)
        if route in {"/auth/register", "/auth/login", "/user/pats"}:
            created.append(route)
            if route == "/user/pats":
                return httpx2.Response(201, json={"token": "new-token"})
            return httpx2.Response(400 if route.endswith("register") else 204)
        assert request.headers["Authorization"] == (
            "Bearer old-token" if token_works else "Bearer new-token"
        )
        if request.method == "GET":
            return httpx2.Response(200, json={"providers": MODELS})
        if request.method == "PUT":
            assert request.url.params["is_creation"] == "false"
            provider_id = json.loads(request.content)["id"]
            updated.append(provider_id)
            return httpx2.Response(200, json={"id": provider_id})
        return httpx2.Response(204)

    with httpx2.Client(transport=httpx2.MockTransport(handle)) as http:
        lines = bootstrap(path, http)
    assert created == ([] if token_works else ["/auth/register", "/auth/login", "/user/pats"])
    assert updated == [7, 8]
    assert read_env_file(path)["ONYX_PAT"] == ("old-token" if token_works else "new-token")
    assert all("old-token" not in line and "new-token" not in line for line in lines)
