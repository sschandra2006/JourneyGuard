"""
JourneyGuard AI — Single Execution Entry Point.

Launches the complete JourneyGuard AI platform, FastAPI backend, and Business Intelligence dashboard.
"""

import sys
import os
import uvicorn
from pathlib import Path
from dotenv import load_dotenv

# Base directory
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Load .env configuration
load_dotenv(ROOT_DIR / ".env")
load_dotenv(ROOT_DIR / "Person2" / ".env")
load_dotenv()

def main():
    print("=" * 60)
    print("  JOURNEYGUARD AI — CUSTOMER JOURNEY INTELLIGENCE PLATFORM  ")
    print("=" * 60)
    
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key and len(gemini_key.strip()) > 5:
        print("[+] Gemini AI Key: DETECTED & ACTIVE")
    else:
        print("[!] Gemini AI Key: NOT DETECTED (Grounded Fallback Engine Active)")

    print("[+] API Server & Visual Dashboard: http://127.0.0.1:8000")
    print("=" * 60)
    print("Starting server... Press CTRL+C to stop.\n")

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)

if __name__ == "__main__":
    main()
