"""
Gemini Service layer for structured customer journey analysis.
"""

import os
import json
import time
import hashlib
from typing import Dict, Any, Optional
from pathlib import Path

from .schemas import GeminiAnalysis
from .prompts import SYSTEM_PROMPT, build_customer_analysis_prompt

CACHE_DIR = Path(".cache")
CACHE_FILE = CACHE_DIR / "gemini_analysis_cache.json"


class GeminiServiceError(Exception):
    """Custom exception raised when Gemini API call or validation fails after retries."""
    pass


def _get_cache_key(customer_data: Dict[str, Any]) -> str:
    """Generates a unique cache key based on customer_id and SHA-256 of payload."""
    cid = str(customer_data.get("customer_id", "unknown"))
    payload_str = json.dumps(customer_data, sort_keys=True)
    payload_hash = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
    return f"{cid}_{payload_hash}"


def _read_from_cache(cache_key: str) -> Optional[GeminiAnalysis]:
    """Reads cached analysis if present and valid."""
    if not CACHE_FILE.exists():
        return None
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            cache = json.load(f)
        if cache_key in cache:
            return GeminiAnalysis.model_validate(cache[cache_key])
    except Exception:
        return None
    return None


def _write_to_cache(cache_key: str, analysis: GeminiAnalysis) -> None:
    """Writes validated analysis to disk cache."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache = {}
        if CACHE_FILE.exists():
            try:
                with open(CACHE_FILE, "r", encoding="utf-8") as f:
                    cache = json.load(f)
            except Exception:
                cache = {}
        cache[cache_key] = analysis.model_dump()
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except Exception:
        pass


def _call_gemini_api(prompt: str, api_key: str, model_name: str) -> str:
    """
    Invokes Google GenAI API with structured JSON response schema.
    Supports google.genai or fallback to google.generativeai.
    """
    # Try modern google.genai SDK
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=GeminiAnalysis,
        )
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config,
        )
        return response.text
    except ImportError:
        pass
    except Exception as e:
        # Re-raise if key error or invalid request, let retry handle transient errors
        raise e

    # Fallback to legacy google.generativeai SDK if installed
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=SYSTEM_PROMPT,
            generation_config={
                "temperature": 0.0,
                "response_mime_type": "application/json",
                "response_schema": GeminiAnalysis,
            },
        )
        response = model.generate_content(prompt)
        return response.text
    except ImportError:
        raise GeminiServiceError("Neither 'google-genai' nor 'google-generativeai' SDK is installed.")
    except Exception as e:
        raise e


def analyze_customer_with_gemini(customer_data: Dict[str, Any]) -> GeminiAnalysis:
    """
    Analyzes a single prepared customer dictionary with Gemini LLM.
    Returns a validated GeminiAnalysis object.
    Uses disk caching, exponential backoff retries (max 3), and strict validation.
    """
    # 1. Check Cache
    cache_key = _get_cache_key(customer_data)
    cached_res = _read_from_cache(cache_key)
    if cached_res:
        return cached_res

    # 2. Check API Key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise GeminiServiceError("GEMINI_API_KEY environment variable is missing or empty.")

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    prompt = build_customer_analysis_prompt(customer_data)

    max_retries = 3
    last_exception = None

    for attempt in range(1, max_retries + 1):
        try:
            raw_text = _call_gemini_api(prompt, api_key, model_name)
            if not raw_text or not raw_text.strip():
                raise ValueError("Empty response received from Gemini API.")

            # Validate returned JSON with Pydantic model
            analysis = GeminiAnalysis.model_validate_json(raw_text)

            # Write to cache on success
            _write_to_cache(cache_key, analysis)
            return analysis

        except Exception as e:
            # Mask API key in error messages for security
            clean_err_msg = str(e).replace(api_key, "[REDACTED_API_KEY]") if api_key in str(e) else str(e)
            last_exception = GeminiServiceError(f"Attempt {attempt}/{max_retries} failed: {clean_err_msg}")
            
            if attempt < max_retries:
                sleep_time = 2 ** (attempt - 1)  # 1s, 2s, 4s
                time.sleep(sleep_time)

    raise last_exception or GeminiServiceError("Gemini analysis failed after maximum retries.")
