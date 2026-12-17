"""Shared request dependencies."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, Request

from app.api.experiments import ExperimentManager
from app.core.exceptions import ProviderTimeoutError
from app.core.services import Services


def get_services(request: Request) -> Services:
    return request.app.state.services


def get_experiments(request: Request) -> ExperimentManager:
    return request.app.state.experiments


ServicesDep = Annotated[Services, Depends(get_services)]
ExperimentsDep = Annotated[ExperimentManager, Depends(get_experiments)]


async def run_with_timeout[T](services: Services, function: Callable[[], T]) -> T:
    """Run blocking work in a thread and answer 504 if it exceeds REQUEST_TIMEOUT_SECONDS.

    A thread cannot be cancelled, so the work itself ends when its own model calls finish or
    reach LLM_TIMEOUT_SECONDS.
    """
    limit = services.settings.request_timeout_seconds
    try:
        return await asyncio.wait_for(asyncio.to_thread(function), limit)
    except TimeoutError:
        raise ProviderTimeoutError(f"The request took longer than {limit:g} seconds") from None
