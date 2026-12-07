from fastapi import FastAPI, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from ers._search_contract import SearchRequest, onyx_error_detail
from ers.onyx_client import OnyxError
from ers.pipeline import Pipeline
from ers.setups import SERVICE_SETUP, get_setup


def create_app(pipeline: Pipeline) -> FastAPI:
    app = FastAPI(title="Enterprise RAG")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    setup = get_setup(SERVICE_SETUP)

    @app.post("/v1/search")
    def search(request: SearchRequest) -> dict:
        try:
            result = pipeline.search(request.query, setup, request.top_k)
        except OnyxError as error:
            raise HTTPException(status_code=502, detail=onyx_error_detail(error)) from None
        return result.to_payload(request.top_k)

    return app
