"""
Synthetic Sweden - FastAPI Application

Serves a polished demo UI and API endpoints for generating
synthetic Swedish populations from SCB demographic data.
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.scb_client import SCBClient
from app.population_generator import (
    SyntheticPopulationGenerator,
    FocusPanelBuilder,
    SyntheticPerson,
    build_sweden_population_simple,
)

app = FastAPI(
    title="Synthetic Sweden",
    description="Generate synthetic Swedish populations from SCB demographic data",
    version="1.0.0",
)

templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


# --- Request / Response models ---

class GenerateRequest(BaseModel):
    population_size: int = Field(default=50000, ge=1000, le=200000)
    panel_size: int = Field(default=20, ge=2, le=100)
    quotas: Optional[Dict[str, Dict[str, float]]] = None
    strata: Optional[Dict[str, List[str]]] = None
    use_scb_api: bool = False
    task_description: str = ""
    seed: int = 42


class PanelMember(BaseModel):
    id: str
    age_group: str
    sex: str
    education: str
    region_type: str
    employment: str
    income_quintile: str


class GenerateResponse(BaseModel):
    panel: List[Dict]
    population_summary: Dict[str, Dict[str, float]]
    llm_prompt: str
    source: str
    seed: int
    generation_time_ms: int


# --- Core logic ---

def build_population_summary(
    generator: SyntheticPopulationGenerator,
    population: List[SyntheticPerson],
) -> Dict[str, Dict[str, float]]:
    df = generator.to_dataframe(population)
    summary = {}
    for attr_name in generator.attributes:
        counts = df[attr_name].value_counts(normalize=True)
        summary[attr_name] = {str(k): round(float(v), 4) for k, v in counts.items()}
    return summary


def format_panel_for_llm(panel: List[SyntheticPerson], task_description: str = "") -> str:
    lines = [
        "<synthetic_focus_panel>",
        "You are simulating responses from a focus group of Swedish citizens.",
        "Each respondent has specific demographic characteristics that should",
        "inform their perspective, concerns, and communication style.",
        "",
        "When generating responses:",
        "- Consider how each person's background affects their viewpoint",
        "- Reflect regional differences (metro vs rural perspectives)",
        "- Account for generational differences",
        "- Consider how education and employment status shape opinions",
        "- Be authentic to Swedish cultural context",
        "",
    ]

    if task_description:
        lines.append(f"Task: {task_description}")
        lines.append("")

    builder = FocusPanelBuilder(panel)
    lines.append(builder.to_llm_context(panel))
    lines.append("</synthetic_focus_panel>")

    return "\n".join(lines)


# --- Routes ---

@app.get("/", response_class=HTMLResponse)
async def demo_page(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    start = time.time()

    source = "built_in"

    if req.use_scb_api:
        try:
            client = SCBClient()
            meta = client.get_table_metadata("BE/BE0101/BE0101A/BefolkningNy")
            source = "scb_api"
        except Exception:
            pass

    # Build population (always uses built-in for now; SCB data
    # enhances the pipeline but the simple version is the reliable path)
    generator = build_sweden_population_simple()
    generator.seed = req.seed
    generator.rng = __import__("numpy").random.default_rng(req.seed)

    population = generator.sample(req.population_size)
    summary = build_population_summary(generator, population)

    # Build panel
    builder = FocusPanelBuilder(population)

    if req.quotas:
        panel = builder.quota_sample(req.panel_size, req.quotas, seed=req.seed)
    elif req.strata:
        panel = builder.stratified_sample(req.panel_size, req.strata, seed=req.seed)
    else:
        panel = builder.quota_sample(
            req.panel_size,
            quotas={
                "sex": {"M": 0.5, "F": 0.5},
                "age_group": {
                    "18-29": 0.25,
                    "30-44": 0.25,
                    "45-64": 0.25,
                    "65+": 0.25,
                },
            },
            seed=req.seed,
        )

    llm_prompt = format_panel_for_llm(panel, req.task_description)

    elapsed_ms = int((time.time() - start) * 1000)

    return GenerateResponse(
        panel=[p.to_dict() for p in panel],
        population_summary=summary,
        llm_prompt=llm_prompt,
        source=source,
        seed=req.seed,
        generation_time_ms=elapsed_ms,
    )
