"""BentoML serving path (Module 8.4). Same contract as Flask (Section 5 of the project plan).

BentoML's own API methods are POST only and use their own input and error formats, so the
three endpoints are a small Starlette app mounted in the BentoML service. Validation and the
response body are the Flask app's functions, so the two APIs cannot drift apart.

The @champion model is loaded once when the service starts, never per request.

Run from the repo root:
    bentoml serve src.serving.bentoml_service:SmogRiskService --port 3001
"""

import json
import logging
import time
import traceback

import bentoml
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.routing import Route

from src.advisory.advisory_mapper import load_thresholds
from src.data.ingest_weather import load_config
from src.serving.app import (
    LOG_LEVELS,
    InvalidInput,
    app_env,
    load_model,
    predict_response,
    validate_request,
)

log = logging.getLogger("bentoml.smog")


def error(message, status):
    return JSONResponse({"error": message}, status_code=status)


async def read_json(request):
    """The body, or None if it is not valid JSON sent as application/json (as in Flask)."""
    mimetype = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if mimetype != "application/json":
        return None
    try:
        return json.loads(await request.body())
    except ValueError:
        return None


async def health(request):
    return JSONResponse({"status": "ok"})


async def model_info(request):
    return JSONResponse(request.app.state.info)


async def predict(request):
    state = request.app.state
    body = await read_json(request)
    try:
        if body is None:
            raise InvalidInput("body must be valid JSON sent as application/json")
        validate_request(body, state.cfg)
        return JSONResponse(predict_response(
            state.model, state.info["model_version"], body, state.cfg, state.thresholds))
    except InvalidInput as exc:
        return error(str(exc), 400)
    except Exception as exc:
        # Type and code location only: an error message can contain input values
        log.error("Unexpected error %s\n%s", type(exc).__name__,
                  "".join(traceback.format_tb(exc.__traceback__)))
        return error("internal server error", 500)


async def http_error(request, exc):  # 404, 405, ...
    return error(exc.detail, exc.status_code)


def logged(endpoint):
    """Log model version, status and latency. Never the body or any input value."""
    async def wrapper(request):
        start = time.perf_counter()
        response = await endpoint(request)
        log.info("request method=%s path=%s status=%d model_version=%s latency_ms=%.1f",
                 request.method, request.url.path, response.status_code,
                 request.app.state.info["model_version"], (time.perf_counter() - start) * 1000)
        return response
    return wrapper


def create_asgi_app():
    """The three endpoints. set_model() must be called before the first request."""
    return Starlette(
        routes=[
            Route("/health", logged(health), methods=["GET"]),
            Route("/model-info", logged(model_info), methods=["GET"]),
            Route("/predict", logged(predict), methods=["POST"]),
        ],
        exception_handlers={HTTPException: http_error},
    )


def set_model(app, model, info):
    app.state.model = model
    app.state.info = info
    app.state.cfg = load_config()
    app.state.thresholds = load_thresholds()


api = create_asgi_app()


@bentoml.service(name="lahore_smog_risk")
class SmogRiskService:
    def __init__(self):
        # Loaded here, not at import: "bentoml build" must work without MLflow
        log.setLevel(LOG_LEVELS[app_env()])
        model, info = load_model()
        set_model(api, model, info)
        log.info("Loaded model_version=%s", info["model_version"])


SmogRiskService.mount_asgi_app(api, path="/")
