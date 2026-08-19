"""
FastAPI Server & REST API Entrypoint for JourneyGuard AI.

Provides CSV upload, pipeline orchestration, progress status tracking,
analytics calculation, customer detail investigation, recovery simulation,
and CSV export endpoints. Also serves the static Web UI.
"""

import sys
import os
import io
import json
import uuid
import tempfile
from typing import Dict, Any, Optional
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pydantic import BaseModel
from dotenv import load_dotenv

# Load environment variables (.env)
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")
load_dotenv(ROOT_DIR / "Person2" / ".env")
load_dotenv(Path.cwd() / ".env")
load_dotenv()

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.normalization import normalize_and_validate_csv
from backend.orchestrator import execute_full_pipeline
from backend.recovery_sim import simulate_customer_recovery

app = FastAPI(
    title="JourneyGuard AI API",
    description="AI-Powered Customer Journey Friction Detection and Recovery Platform",
    version="2.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage for active analysis sessions
JOBS_CACHE: Dict[str, Dict[str, Any]] = {}


class SimulationRequest(BaseModel):
    analysis_id: str
    customer_id: str
    selected_action: Optional[str] = None


@app.get("/api/health")
def health_check():
    """Returns backend status and loaded configurations."""
    gemini_key = os.getenv("GEMINI_API_KEY")
    return {
        "status": "online",
        "app": "JourneyGuard AI",
        "gemini_api_configured": bool(gemini_key and len(gemini_key.strip()) > 5),
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    }


@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)):
    """
    Validates uploaded CSV file, detects columns, and returns file summary.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Invalid file format. Please upload a valid CSV file.")

    contents = await file.read()
    try:
        df_raw = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV file: {str(e)}")

    is_valid, errors, warnings, df_norm, summary = normalize_and_validate_csv(df_raw)

    if not is_valid:
        return JSONResponse(status_code=422, content={
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "summary": {}
        })

    # Store uploaded CSV content in temporary cache
    upload_id = str(uuid.uuid4())
    JOBS_CACHE[upload_id] = {
        "status": "UPLOADED",
        "filename": file.filename,
        "raw_df": df_raw,
        "norm_df": df_norm,
        "summary": summary,
        "warnings": warnings
    }

    return {
        "upload_id": upload_id,
        "valid": True,
        "filename": file.filename,
        "rows": summary["total_rows"],
        "columns": summary["total_columns"],
        "detected_fields": summary["detected_fields"],
        "abandonment_rate": summary["abandonment_rate"],
        "warnings": warnings
    }


@app.post("/api/analyze")
async def trigger_analysis(
    background_tasks: BackgroundTasks,
    upload_id: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None)
):
    """
    Triggers the end-to-end JourneyGuard analysis pipeline.
    Returns immediately with analysis_id. Poll /api/status/{id} for live progress.
    """
    df_raw = None
    filename = "customer_journey_data.csv"

    if upload_id and upload_id in JOBS_CACHE:
        job = JOBS_CACHE[upload_id]
        df_raw = job.get("raw_df")
        filename = job.get("filename", filename)
    elif file:
        if not file.filename.endswith(".csv"):
            raise HTTPException(status_code=400, detail="Invalid file format. Please upload a valid CSV file.")
        contents = await file.read()
        try:
            df_raw = pd.read_csv(io.BytesIO(contents))
            filename = file.filename
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse CSV file: {str(e)}")
    else:
        raise HTTPException(status_code=400, detail="No CSV file provided. Please upload a customer journey CSV file to begin analysis.")

    analysis_id = str(uuid.uuid4())
    JOBS_CACHE[analysis_id] = {
        "status": "PROCESSING",
        "progress_step": "CSV Validation & Schema Normalization",
        "progress_pct": 5,
        "progress_details": "Preparing dataset for processing...",
        "filename": filename
    }

    def _progress_update(step, pct, details):
        if analysis_id in JOBS_CACHE:
            JOBS_CACHE[analysis_id]["progress_step"] = step
            JOBS_CACHE[analysis_id]["progress_pct"] = pct
            JOBS_CACHE[analysis_id]["progress_details"] = details

    def _run_pipeline():
        """Runs the full pipeline in a background thread."""
        success, errors, warnings, dashboard_result, df_enriched = execute_full_pipeline(
            df_raw,
            progress_callback=_progress_update
        )

        if not success:
            JOBS_CACHE[analysis_id]["status"] = "FAILED"
            JOBS_CACHE[analysis_id]["errors"] = errors
            return

        JOBS_CACHE[analysis_id].update({
            "status": "COMPLETE",
            "progress_step": "Analysis Complete",
            "progress_pct": 100,
            "progress_details": "Dashboard ready!",
            "result": dashboard_result,
            "enriched_df": df_enriched,
            "warnings": warnings
        })

    # Fire pipeline in background — server stays responsive for status polling
    background_tasks.add_task(_run_pipeline)

    return {
        "analysis_id": analysis_id,
        "status": "PROCESSING",
        "filename": filename,
        "message": "Analysis started. Poll /api/status/{analysis_id} for live progress."
    }


@app.get("/api/status/{analysis_id}")
def get_analysis_status(analysis_id: str):
    """Returns real-time progress status for an ongoing or completed analysis."""
    if analysis_id not in JOBS_CACHE:
        raise HTTPException(status_code=404, detail="Analysis job ID not found.")

    job = JOBS_CACHE[analysis_id]
    return {
        "analysis_id": analysis_id,
        "status": job.get("status", "UNKNOWN"),
        "progress_step": job.get("progress_step", ""),
        "progress_pct": job.get("progress_pct", 0),
        "progress_details": job.get("progress_details", ""),
        "errors": job.get("errors", [])
    }


@app.get("/api/results/{analysis_id}")
def get_analysis_results(analysis_id: str):
    """Returns complete dashboard analytics, KPIs, charts data, and customer list."""
    if analysis_id not in JOBS_CACHE:
        raise HTTPException(status_code=404, detail="Analysis job ID not found.")

    job = JOBS_CACHE[analysis_id]
    if job.get("status") != "COMPLETE":
        return {
            "analysis_id": analysis_id,
            "status": job.get("status"),
            "progress_pct": job.get("progress_pct", 0),
            "result": None
        }

    return {
        "analysis_id": analysis_id,
        "status": "COMPLETE",
        "filename": job.get("filename"),
        "data": job.get("result")
    }


@app.get("/api/customer/{analysis_id}/{customer_id}")
def get_customer_detail(analysis_id: str, customer_id: str):
    """Returns detailed customer journey profile, friction signals, AI root cause, evidence, and recovery action."""
    if analysis_id not in JOBS_CACHE:
        raise HTTPException(status_code=404, detail="Analysis job ID not found.")

    job = JOBS_CACHE[analysis_id]
    if job.get("status") != "COMPLETE":
        raise HTTPException(status_code=400, detail="Analysis is not yet complete.")

    customers = job["result"].get("customers", [])
    target = next((c for c in customers if str(c.get("customer_id")) == str(customer_id)), None)

    if not target:
        raise HTTPException(status_code=404, detail=f"Customer ID '{customer_id}' not found in analysis results.")

    # Ensure journey is a list of events
    journey_events = target.get("journey")
    if isinstance(journey_events, str):
        try:
            journey_events = json.loads(journey_events)
        except Exception:
            journey_events = [journey_events]

    # Ensure evidence is a list of strings
    evidence_items = target.get("evidence", [])
    if isinstance(evidence_items, str):
        try:
            evidence_items = json.loads(evidence_items)
        except Exception:
            evidence_items = [evidence_items]

    return {
        "customer_id": target.get("customer_id"),
        "device": target.get("device", "desktop"),
        "customer_type": target.get("customer_type", "returning"),
        "cart_value": target.get("cart_value", 0.0),
        "previous_orders": target.get("previous_orders", 0),
        "journey": journey_events,
        "risk": {
            "score": target.get("risk_score", 0),
            "level": target.get("risk_level", "LOW"),
            "probability": target.get("abandonment_probability", 0.0),
            "abandoned": bool(target.get("abandoned", 1))
        },
        "friction": {
            "type": target.get("friction_type", "NONE"),
            "session_duration_sec": target.get("session_duration_sec", 0),
            "checkout_duration_sec": target.get("checkout_duration_sec", 0),
            "payment_attempts": target.get("payment_attempts", 0),
            "payment_failures": target.get("payment_failures", 0),
            "delivery_days": target.get("delivery_days", 0),
            "products_viewed": target.get("products_viewed", 0),
            "reviews_viewed": target.get("reviews_viewed", 0),
            "specifications_viewed": target.get("specifications_viewed", 0),
            "comparisons": target.get("comparisons", 0),
            "support_contacts": target.get("support_contacts", 0),
        },
        "ai_analysis": {
            "confidence": target.get("ai_confidence", 0.85),
            "root_cause": target.get("root_cause", "Friction detected during journey."),
            "evidence": evidence_items,
        },
        "recovery": {
            "action": target.get("recommended_action", "NO_ACTION"),
            "reason": target.get("action_reason", "No recovery action required."),
            "priority": target.get("recovery_priority", "LOW")
        }
    }


@app.post("/api/simulate-recovery")
def run_recovery_simulation(req: SimulationRequest):
    """Runs a simulated recovery calculation for a customer and returns before/after risk scores."""
    if req.analysis_id not in JOBS_CACHE:
        raise HTTPException(status_code=404, detail="Analysis job ID not found.")

    job = JOBS_CACHE[req.analysis_id]
    customers = job["result"].get("customers", [])
    target = next((c for c in customers if str(c.get("customer_id")) == str(req.customer_id)), None)

    if not target:
        raise HTTPException(status_code=404, detail=f"Customer ID '{req.customer_id}' not found.")

    sim_res = simulate_customer_recovery(target, selected_action=req.selected_action)
    return sim_res


@app.post("/api/customer-deepdive/{analysis_id}/{customer_id}")
def generate_customer_deepdive(analysis_id: str, customer_id: str):
    """
    On-demand forensic deep-dive and personalized recovery message generated by Gemini LLM.
    """
    if analysis_id not in JOBS_CACHE:
        raise HTTPException(status_code=404, detail="Analysis job ID not found.")

    job = JOBS_CACHE[analysis_id]
    if job.get("status") != "COMPLETE":
        raise HTTPException(status_code=400, detail="Analysis is not yet complete.")

    customers = job["result"].get("customers", [])
    target = next((c for c in customers if str(c.get("customer_id")) == str(customer_id)), None)

    if not target:
        raise HTTPException(status_code=404, detail=f"Customer ID '{customer_id}' not found.")

    try:
        from Person2.ai.gemini_service import generate_customer_deepdive_with_gemini
        deepdive = generate_customer_deepdive_with_gemini(target)
        if deepdive:
            return {
                "success": True,
                "gemini_active": True,
                "deepdive": deepdive.model_dump()
            }
    except Exception as e:
        # If API key is missing or failed, provide smart grounded fallback deepdive
        from Person2.ai.schemas import CustomerDeepDiveOutput
        action = str(target.get("recommended_action", "ALTERNATIVE_PAYMENT")).replace("_", " ")
        cart_val = float(target.get("cart_value", 0))
        
        fallback_msg = (
            f"Hi there! We noticed you encountered a momentary issue during checkout with items worth ₹{cart_val:,.0f}. "
            f"We have unlocked a special recovery option ({action}) for your account to easily complete your purchase. "
            f"Click here to resume your checkout with one tap!"
        )
        fallback_deepdive = CustomerDeepDiveOutput(
            customer_id=str(customer_id),
            psychological_root_cause=f"Customer encountered journey friction ({target.get('friction_type', 'GENERAL')}) leading to abandonment hesitation.",
            evidence_synthesis=[
                f"Recorded risk score of {target.get('risk_score', 0)}% ({target.get('risk_level', 'MEDIUM')})",
                f"Friction point identified as {target.get('friction_type', 'GENERAL')}",
                f"Cart value at risk: ₹{cart_val:,.0f}"
            ],
            recommended_outreach_channel="WhatsApp / SMS",
            personalized_outreach_copy=fallback_msg,
            winback_probability=0.75
        )
        return {
            "success": True,
            "gemini_active": False,
            "error_detail": str(e),
            "deepdive": fallback_deepdive.model_dump()
        }


@app.get("/api/export/{analysis_id}")
def export_analysis_csv(analysis_id: str):
    """Exports the complete 28-column enriched dataset CSV."""
    if analysis_id not in JOBS_CACHE:
        raise HTTPException(status_code=404, detail="Analysis job ID not found.")

    job = JOBS_CACHE[analysis_id]
    df_enriched = job.get("enriched_df")

    if df_enriched is None or df_enriched.empty:
        raise HTTPException(status_code=400, detail="Enriched CSV dataset not available.")

    output_stream = io.StringIO()
    df_enriched.to_csv(output_stream, index=False)
    output_stream.seek(0)

    filename = f"journeyguard_analysis_{analysis_id[:8]}.csv"
    return Response(
        content=output_stream.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


# Static Dashboard UI Mounting
STATIC_DIR = ROOT_DIR / "backend" / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def read_root():
    """Serves the main Dashboard UI."""
    index_html = STATIC_DIR / "index.html"
    if index_html.exists():
        return FileResponse(index_html)
    return {
        "message": "JourneyGuard AI API is running.",
        "dashboard_ui": "/static/index.html",
        "docs": "/docs"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
