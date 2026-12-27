"""
Spend It Right — AI-Native Creator Campaign Planning Web Server.

Built with Starlette + Uvicorn for <1 s cold startup (`python app.py`) from
serialized artifacts (`artifacts/model_bundle.joblib`) and one-click free deployment
on Render / HuggingFace Spaces (`uvicorn app:app`).
Every number surfaced to the manager is 100% fact-locked to the trained ML models,
dataset telemetry, or transparent simulated rate-card formula.
"""
import json
import os
import time
import joblib
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from spend_it_right.planner import CampaignPlanner, parse_campaign_brief

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROV_JSON = os.path.join(BASE_DIR, "data", "dataset_provenance.json")
BUNDLE_PATH = os.path.join(BASE_DIR, "artifacts", "model_bundle.joblib")
VAL_JSON = os.path.join(BASE_DIR, "artifacts", "validation_report.json")
STATIC_DIR = os.path.join(BASE_DIR, "static")

DEFAULT_BRIEF = "We are launching a sunscreen for college students and we have ₹10 lakh."

_ENGINE = {}


def get_engine() -> dict:
    if "planner" not in _ENGINE:
        t0 = time.perf_counter()
        if not os.path.exists(BUNDLE_PATH):
            import run_validation
            run_validation.main()
        bundle = joblib.load(BUNDLE_PATH)
        if "pre_cutoff_states" not in bundle or "caption_embedder" not in bundle:
            import run_validation
            run_validation.main()
            bundle = joblib.load(BUNDLE_PATH)

        planner = CampaignPlanner.from_bundle(bundle)
        with open(VAL_JSON, "r", encoding="utf-8") as fv:
            val_report = json.load(fv)
        with open(PROV_JSON, "r", encoding="utf-8") as fp:
            provenance = json.load(fp)

        init_plan = bundle.get("default_plan")
        if not init_plan:
            init_state = parse_campaign_brief(DEFAULT_BRIEF)
            init_plan = planner.build_plan(init_state)

        _ENGINE["planner"] = planner
        _ENGINE["validation"] = val_report
        _ENGINE["provenance"] = provenance
        _ENGINE["default_plan"] = init_plan
        _ENGINE["startup_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return _ENGINE


def strip_heavy_index(plan: dict) -> dict:
    slim = {k: v for k, v in plan.items() if k != "all_candidates_index"}
    slim["candidate_count"] = len(plan.get("all_candidates_index", {}))
    return slim


async def index_page(request: Request):
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


async def api_bootstrap(request: Request):
    eng = get_engine()
    return JSONResponse({
        "default_brief": DEFAULT_BRIEF,
        "plan": strip_heavy_index(eng["default_plan"]),
        "validation": eng["validation"],
        "provenance": eng["provenance"],
        "startup_ms": eng["startup_ms"],
    })


async def api_plan(request: Request):
    eng = get_engine()
    body = await request.json()
    brief = (body.get("brief") or DEFAULT_BRIEF).strip()
    overrides = body.get("prediction_overrides") or {}
    prev_state = body.get("previous_state")
    state = parse_campaign_brief(brief)
    plan = eng["planner"].build_plan(state, prediction_overrides=overrides)

    diff = None
    if prev_state:
        prev_plan = eng["planner"].build_plan(prev_state)
        diff = eng["planner"]._compute_plan_diff(prev_plan, plan, trigger_label="New campaign brief")

    s = plan["summary"]
    lead_topics = ", ".join(state["primary_topics"][:3]) if state["primary_topics"] else "consumer lifestyle"
    opening_note = (
        f"Inferred priority topics ({lead_topics}) and allocated {s['total_spend_fmt']} of your {s['budget_fmt']} "
        f"budget across {s['num_creators']} creators ({s['total_posts']} sponsored posts). "
        f"Expected outcome: {s['expected_engagements']:,} verified engagements "
        f"(calibrated 80% range: {s['p10_engagements']:,}–{s['p90_engagements']:,})."
    )
    if state.get("clarifying_question"):
        opening_note += " " + state["clarifying_question"]

    return JSONResponse({
        "plan": strip_heavy_index(plan),
        "assistant_reply": opening_note,
        "diff": diff,
    })


async def api_mutate_tokens(request: Request):
    eng = get_engine()
    body = await request.json()
    state = body.get("state")
    patch = body.get("patch") or {}
    current_plan = eng["planner"].build_plan(state) if state else eng["default_plan"]
    result = eng["planner"].apply_token_mutation(current_plan, patch)
    return JSONResponse({
        "plan": strip_heavy_index(result["plan"]),
        "plan_changed": result["plan_changed"],
        "action_type": result["action_type"],
        "assistant_reply": result["assistant_reply"],
        "diff": result["diff"],
    })


async def api_pushback(request: Request):
    eng = get_engine()
    body = await request.json()
    state = body.get("state")
    message = (body.get("message") or "").strip()
    if not message:
        return JSONResponse({"error": "Empty message"}, status_code=400)

    current_plan = eng["planner"].build_plan(state) if state else eng["default_plan"]
    result = eng["planner"].apply_pushback(current_plan, message)
    return JSONResponse({
        "plan": strip_heavy_index(result["plan"]),
        "plan_changed": result["plan_changed"],
        "action_type": result["action_type"],
        "assistant_reply": result["assistant_reply"],
        "diff": result["diff"],
    })


async def api_sensitivity(request: Request):
    """Proves live that shifting Influencer Intel's ML predictions dynamically changes the plan."""
    eng = get_engine()
    body = await request.json()
    state = body.get("state") or eng["default_plan"]["state"]
    cid = body.get("creator_id")
    mult = float(body.get("multiplier", 1.0))

    base_plan = eng["planner"].build_plan(state)
    overrides = {cid: mult} if cid else {}
    new_plan = eng["planner"].build_plan(state, prediction_overrides=overrides)
    diff = eng["planner"]._compute_plan_diff(
        base_plan,
        new_plan,
        trigger_label=f"Live ML forecast shock: {mult:.2f}× on {cid}",
    )
    return JSONResponse({
        "plan": strip_heavy_index(new_plan),
        "diff": diff,
        "creator_id": cid,
        "multiplier": mult,
    })


routes = [
    Route("/", endpoint=index_page, methods=["GET"]),
    Route("/api/bootstrap", endpoint=api_bootstrap, methods=["GET"]),
    Route("/api/plan", endpoint=api_plan, methods=["POST"]),
    Route("/api/mutate_tokens", endpoint=api_mutate_tokens, methods=["POST"]),
    Route("/api/pushback", endpoint=api_pushback, methods=["POST"]),
    Route("/api/sensitivity", endpoint=api_sensitivity, methods=["POST"]),
    Mount("/static", app=StaticFiles(directory=STATIC_DIR), name="static"),
    Mount("/charts", app=StaticFiles(directory=os.path.join(BASE_DIR, "artifacts", "charts")), name="charts"),
]

app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    os.makedirs(STATIC_DIR, exist_ok=True)
    eng = get_engine()
    port = int(os.environ.get("PORT", "8000"))
    print(f"Spend It Right Co-Pilot loaded in {eng['startup_ms']} ms -> http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
