import httpx2
import pytest

from ers.onyx_admin import OnyxAdmin, OnyxAdminError, anthropic_provider_body
from ers.onyx_client import OnyxAuthError, OnyxClient, OnyxError


@pytest.mark.parametrize("status", [401, 403])
def test_auth_error_explains_token_problem(status):
    response = httpx2.Response(status)
    with (
        httpx2.Client(transport=httpx2.MockTransport(lambda _: response)) as http,
        pytest.raises(OnyxAuthError, match="personal access token"),
    ):
        OnyxClient("http://onyx.test/api", "example-token", http).list_ingested_ids()


def test_invalid_admin_endpoint_raises_a_safe_client_error():
    def handle(request):
        pytest.fail("An invalid endpoint should never reach the transport")

    with (
        httpx2.Client(transport=httpx2.MockTransport(handle)) as http,
        pytest.raises(OnyxAdminError, match="InvalidURL"),
    ):
        OnyxAdmin("http://onyx.test:invalid", "example-token", http).active_models()


def test_invalid_search_endpoint_raises_a_safe_client_error():
    def handle(request):
        pytest.fail("An invalid endpoint should never reach the transport")

    with (
        httpx2.Client(transport=httpx2.MockTransport(handle)) as http,
        pytest.raises(OnyxError, match="InvalidURL"),
    ):
        OnyxClient("http://onyx.test:invalid", "example-token", http).search(
            "q", run_query_expansion=False, num_docs_fed_to_llm_selection=None
        )


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"providers": None},
        {"providers": [{"name": "Anthropic", "id": None}]},
    ],
)
def test_provider_lookup_rejects_invalid_responses(body):
    response = httpx2.Response(200, json=body)
    with (
        httpx2.Client(transport=httpx2.MockTransport(lambda _: response)) as http,
        pytest.raises(OnyxAdminError, match="provider response"),
    ):
        OnyxAdmin("http://onyx.test/api", "example-token", http).provider_id("Anthropic")


def test_provider_update_rejects_invalid_response():
    def handle(request):
        body = {"providers": []} if request.method == "GET" else {}
        return httpx2.Response(200, json=body)

    with (
        httpx2.Client(transport=httpx2.MockTransport(handle)) as http,
        pytest.raises(OnyxAdminError, match="provider response"),
    ):
        OnyxAdmin("http://onyx.test/api", "example-token", http).upsert_provider(
            anthropic_provider_body("example-key")
        )
