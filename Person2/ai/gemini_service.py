"""
Gemini Service layer for structured customer journey analysis, executive insights, and forensic deep-dives.
"""

import os
import json
import time
import hashlib
from typing import Dict, Any, Optional, Type, TypeVar
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

from .schemas import GeminiAnalysis, ExecutiveInsightsOutput, CustomerDeepDiveOutput
from .prompts import (
    SYSTEM_PROMPT,
    build_customer_analysis_prompt,
    EXECUTIVE_INSIGHTS_SYSTEM_PROMPT,
    build_executive_insights_prompt,
    CUSTOMER_DEEPDIVE_SYSTEM_PROMPT,
    build_customer_deepdive_prompt,
)

CACHE_DIR = Path(".cache")
CACHE_FILE = CACHE_DIR / "gemini_analysis_cache.json"

T = TypeVar("T", bound=BaseModel)


class GeminiServiceError(Exception):
    """Custom exception raised when Gemini API call or validation fails."""
    pass


def _get_cache_key(prefix: str, payload: Dict[str, Any]) -> str:
    """Generates a unique cache key based on prefix and SHA-256 of payload."""
    payload_str = json.dumps(payload, sort_keys=True)
    payload_hash = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
    return f"{prefix}_{payload_hash}"


def _read_from_cache(cache_key: str, model_cls: Type[T]) -> Optional[T]:
    """Reads cached analysis if present and valid."""
    if not CACHE_FILE.exists():
        return None
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            cache = json.load(f)
        if cache_key in cache:
            return model_cls.model_validate(cache[cache_key])
    except Exception:
        return None
    return None


def _write_to_cache(cache_key: str, model_instance: BaseModel) -> None:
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
        cache[cache_key] = model_instance.model_dump()
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2)
    except Exception:
        pass


def _call_gemini_structured(
    prompt: str,
    system_prompt: str,
    response_schema: Type[T],
    api_key: str,
    model_name: str
) -> str:
    """
    Invokes Google GenAI API with structured JSON response schema.
    Tries modern google.genai SDK, then falls back to google.generativeai.
    """
    # 1. Try modern google.genai SDK
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=response_schema,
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
        # If modern SDK failed with model error, re-raise to try legacy or catch
        if "404" in str(e) or "not found" in str(e).lower():
            # Try fallback model identifier if specified one failed
            if model_name != "gemini-1.5-flash":
                try:
                    from google import genai
                    from google.genai import types
                    client = genai.Client(api_key=api_key)
                    config = types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.1,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                    )
                    response = client.models.generate_content(
                        model="gemini-1.5-flash",
                        contents=prompt,
                        config=config,
                    )
                    return response.text
                except Exception:
                    pass
        raise e

    # 2. Fallback to legacy google.generativeai SDK if installed
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=system_prompt,
            generation_config={
                "temperature": 0.1,
                "response_mime_type": "application/json",
                "response_schema": response_schema,
            },
        )
        response = model.generate_content(prompt)
        return response.text
    except ImportError:
        raise GeminiServiceError("Neither 'google-genai' nor 'google-generativeai' SDK is available.")
    except Exception as e:
        raise e


def analyze_customer_with_gemini(customer_data: Dict[str, Any]) -> GeminiAnalysis:
    """
    Analyzes a single prepared customer dictionary with Gemini LLM.
    Returns a validated GeminiAnalysis object.
    Uses disk caching, exponential backoff retries (max 2), and strict validation.
    """
    cache_key = _get_cache_key("cust", customer_data)
    cached_res = _read_from_cache(cache_key, GeminiAnalysis)
    if cached_res:
        return cached_res

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise GeminiServiceError("GEMINI_API_KEY environment variable is missing or empty.")

    model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    prompt = build_customer_analysis_prompt(customer_data)

    max_retries = 2
    last_exception = None

    for attempt in range(1, max_retries + 1):
        try:
            raw_text = _call_gemini_structured(
                prompt=prompt,
                system_prompt=SYSTEM_PROMPT,
                response_schema=GeminiAnalysis,
                api_key=api_key,
                model_name=model_name,
            )
            if not raw_text or not raw_text.strip():
                raise ValueError("Empty response received from Gemini API.")

            analysis = GeminiAnalysis.model_validate_json(raw_text)
            _write_to_cache(cache_key, analysis)
            return analysis

        except Exception as e:
            clean_err = str(e).replace(api_key, "[REDACTED_API_KEY]") if api_key in str(e) else str(e)
            last_exception = GeminiServiceError(f"Attempt {attempt}/{max_retries} failed: {clean_err}")
            if attempt < max_retries:
                time.sleep(1.0)

    raise last_exception or GeminiServiceError("Gemini customer analysis failed.")


def generate_executive_insights_with_gemini(analytics_data: Dict[str, Any]) -> Optional[ExecutiveInsightsOutput]:
    """
    Generates dataset-wide executive insights using a single Gemini API call.
    Returns validated ExecutiveInsightsOutput, or None if unavailable.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        return None

    cache_key = _get_cache_key("exec", analytics_data)
    cached_res = _read_from_cache(cache_key, ExecutiveInsightsOutput)
    if cached_res:
        return cached_res

    model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    prompt = build_executive_insights_prompt(analytics_data)

    try:
        raw_text = _call_gemini_structured(
            prompt=prompt,
            system_prompt=EXECUTIVE_INSIGHTS_SYSTEM_PROMPT,
            response_schema=ExecutiveInsightsOutput,
            api_key=api_key,
            model_name=model_name,
        )
        if raw_text and raw_text.strip():
            insights = ExecutiveInsightsOutput.model_validate_json(raw_text)
            _write_to_cache(cache_key, insights)
            return insights
    except Exception as e:
        print(f"[Gemini Executive Insights Warning] API Call failed: {e}")
        return None

    return None


def generate_customer_deepdive_with_gemini(customer_profile: Dict[str, Any]) -> Optional[CustomerDeepDiveOutput]:
    """
    Generates an on-demand forensic deep-dive and personalized recovery message for a specific customer.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise GeminiServiceError("GEMINI_API_KEY is not configured. Please set your API key in .env.")

    cache_key = _get_cache_key(f"deepdive_{customer_profile.get('customer_id', 'unknown')}", customer_profile)
    cached_res = _read_from_cache(cache_key, CustomerDeepDiveOutput)
    if cached_res:
        return cached_res

    model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    prompt = build_customer_deepdive_prompt(customer_profile)

    try:
        raw_text = _call_gemini_structured(
            prompt=prompt,
            system_prompt=CUSTOMER_DEEPDIVE_SYSTEM_PROMPT,
            response_schema=CustomerDeepDiveOutput,
            api_key=api_key,
            model_name=model_name,
        )
        if raw_text and raw_text.strip():
            deepdive = CustomerDeepDiveOutput.model_validate_json(raw_text)
            _write_to_cache(cache_key, deepdive)
            return deepdive
    except Exception as e:
        clean_err = str(e).replace(api_key, "[REDACTED_API_KEY]") if api_key in str(e) else str(e)
        raise GeminiServiceError(f"Gemini Deep-Dive generation failed: {clean_err}")

    raise GeminiServiceError("Empty response returned from Gemini AI Deep-Dive engine.")

