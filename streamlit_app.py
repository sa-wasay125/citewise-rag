"""
Single-process entry point for Streamlit Community Cloud.

Community Cloud runs one Streamlit script, so this starts the Citewise API
(FastAPI) on a background thread inside the same process, waits until it
answers, and then runs the normal UI (frontend/app.py). Locally you can
still run the API and UI separately; see the README.

    streamlit run streamlit_app.py
"""

import os
import runpy
import threading
import time
from pathlib import Path

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
API_HOST, API_PORT = "127.0.0.1", 8000
API_URL = f"http://{API_HOST}:{API_PORT}"
os.environ["CITEWISE_API_URL"] = API_URL
os.environ["CITEWISE_LOCK_API_URL"] = "1"  # visitors can't repoint the UI


def _export_secrets() -> None:
    """Make Community Cloud secrets (e.g. GROQ_API_KEY) visible to the backend."""
    try:
        if not st.secrets.load_if_toml_exists():  # no secrets file: nothing to do
            return
        for key, value in st.secrets.items():
            if isinstance(value, str):
                os.environ.setdefault(key, value)
    except Exception:
        pass


def _api_is_up() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=2).ok
    except requests.RequestException:
        return False


_lock = threading.Lock()


def _start_api() -> None:
    """Start uvicorn once per server process; Streamlit reruns reuse it.

    Deliberately uses no Streamlit page commands, so frontend/app.py's
    set_page_config() is still the first one on the page.
    """
    import uvicorn

    with _lock:
        if any(t.name == "citewise-api" for t in threading.enumerate()):
            return
        _export_secrets()
        config = uvicorn.Config("backend.main:app", host=API_HOST, port=API_PORT,
                                log_level="warning")
        threading.Thread(target=uvicorn.Server(config).run, daemon=True,
                         name="citewise-api").start()
    for _ in range(120):  # the first start imports torch and the model
        if _api_is_up():
            break
        time.sleep(0.5)


if not _api_is_up():
    _start_api()

runpy.run_path(str(ROOT / "frontend" / "app.py"), run_name="__main__")
