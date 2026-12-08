from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import lru_cache
from urllib.parse import urlsplit

from fastapi import APIRouter, FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from ..._metadata import api_prefix, app_name, dist_dir
from ._base import LifespanDependency
from ._config import logger

# --- Request validation errors ---

MAX_VALIDATION_ERRORS = 10


async def _request_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """FastAPI's 422 reply, with at most MAX_VALIDATION_ERRORS errors and without each error's
    ``input``. An ECG of NaN values would otherwise list 30,000 errors, each echoing a value that
    JSON cannot encode, and the reply would fail as a 500; nor does the reply echo the request."""
    errors = exc.errors()
    detail = [{key: value for key, value in error.items() if key != "input"}
              for error in errors[:MAX_VALIDATION_ERRORS]]
    if len(errors) > MAX_VALIDATION_ERRORS:
        detail.append({"loc": ["body"], "type": "too_many_errors",
                       "msg": f"and {len(errors) - MAX_VALIDATION_ERRORS} more errors"})
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(detail)})


# --- Security headers ---


def content_security_policy(workspace_host: str | None) -> str:
    """The app's Content-Security-Policy. Scripts, styles, fonts and API calls come from the app
    itself; images also as data: URLs (the page's icon); frames only from the workspace the app
    runs in (the embedded AI/BI dashboard, ui/routes/index.tsx), else none. style-src also allows
    inline styles, a safe subset: blocking them can break the layout (style attributes and
    <style> elements the UI's components may write), and styles cannot run scripts."""
    origin = "'none'"
    if workspace_host:
        parts = urlsplit(workspace_host if "//" in workspace_host else f"https://{workspace_host}")
        if parts.netloc:
            origin = f"{parts.scheme}://{parts.netloc}"
    return "; ".join((
        "default-src 'self'", "script-src 'self'", "style-src 'self' 'unsafe-inline'", "img-src 'self' data:",
        "font-src 'self'", "connect-src 'self'", f"frame-src {origin}",
        "object-src 'none'", "base-uri 'self'", "form-action 'self'",
    ))


async def _security_headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Adds X-Content-Type-Options, Referrer-Policy and the Content-Security-Policy to every reply.
    The workspace host is the app's own credentials' (the WorkspaceClient the lifespan creates;
    none before it has, so no frames)."""
    response = await call_next(request)
    client = getattr(request.app.state, "workspace_client", None)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Content-Security-Policy", content_security_policy(client.config.host if client else None))
    return response


# --- Lifespan ---


@asynccontextmanager
async def _chain_dep_lifespans(
    deps: list[LifespanDependency],
    app: FastAPI,
) -> AsyncIterator[None]:
    """Chain multiple dependency lifespans into a single nested context manager."""
    if not deps:
        yield
        return

    head, *tail = deps

    async with head.lifespan(app), _chain_dep_lifespans(tail, app):
        yield


# --- Factory ---


def create_app(
    *,
    routers: list[APIRouter] | None = None,
) -> FastAPI:
    """Create and configure a FastAPI application.

    Dependencies are discovered automatically from the Dependency registry.
    All concrete Dependency subclasses that have been imported are instantiated
    and their lifespans are chained in import order.

    Args:
        routers: List of APIRouter instances to include in the app.

    Returns:
        Configured FastAPI application instance.
    """
    all_deps: list[LifespanDependency] = []
    for dep in LifespanDependency._registry:
        try:
            all_deps.append(dep())
        except Exception as e:
            logger.error(f"Failed to instantiate dependency {dep.__name__}: {e}")
            raise

    @asynccontextmanager
    async def _composed_lifespan(app: FastAPI):
        async with _chain_dep_lifespans(all_deps, app):
            yield

    app = FastAPI(title=app_name, lifespan=_composed_lifespan,
                  exception_handlers={RequestValidationError: _request_validation_error})
    app.middleware("http")(_security_headers)

    api_router: APIRouter = create_router()
    for dep in all_deps:
        for r in dep.get_routers():
            api_router.include_router(r)
    app.include_router(api_router)

    for router in routers or []:
        if router is not api_router:
            app.include_router(router)

    if dist_dir.exists():
        from ._static import CachedStaticFiles, add_not_found_handler

        app.mount("/", CachedStaticFiles(directory=dist_dir, html=True))
        add_not_found_handler(app)

    return app


# singleton APIRouter with the application's API prefix
@lru_cache(maxsize=1)
def create_router() -> APIRouter:
    """Return the singleton APIRouter with the application's API prefix."""
    return APIRouter(prefix=api_prefix)
