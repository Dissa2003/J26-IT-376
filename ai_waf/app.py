"""HTTP face of the stand-in AI-WAF."""

from __future__ import annotations

import os

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .model import StandInWaf


class SimulatedLoad(BaseModel):
    route: str
    rps: float = Field(ge=0)


def create_app(waf: StandInWaf | None = None, allow_simulation: bool | None = None) -> FastAPI:
    waf = waf or StandInWaf.load(os.environ.get("AIWAF_MODEL", "logistic"))
    simulation = (
        os.environ.get("AIWAF_ALLOW_SIMULATION") == "1" if allow_simulation is None else allow_simulation
    )
    app = FastAPI(title="ai_waf")

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "ai_waf", "model": waf.model.name, "stand_in": True}

    @app.post("/v1/score")
    async def score(
        request: Request,
        x_waf_method: str = Header(...),
        x_waf_path: str = Header(...),
        x_waf_principal: str | None = Header(None),
    ):
        body = await request.body()
        value = await run_in_threadpool(waf.score, x_waf_method, x_waf_path, body, x_waf_principal)
        return {"score": value, "model": waf.model.name}

    @app.post("/v1/simulate-load")
    def simulate_load(load: SimulatedLoad):
        """Demonstration only (AIWAF_ALLOW_SIMULATION=1): a surge a laptop cannot generate."""
        if not simulation:
            raise HTTPException(403, "Load simulation is disabled")
        waf.simulate_load(load.route, load.rps)
        return {"route": load.route, "rps": load.rps}

    return app


app = create_app()
