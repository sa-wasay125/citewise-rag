"""
Test configuration: every test run gets its own empty library and upload
folder in a temp directory, so tests never touch your real documents.
Must run before any backend module is imported.
"""

import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="sourcewise-tests-")
os.environ["FAISS_INDEX_DIR"] = os.path.join(_tmp, "index")
os.environ["UPLOAD_DIR"] = os.path.join(_tmp, "uploads")
os.environ["SEED_SAMPLES"] = "false"
