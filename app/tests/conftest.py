"""Point the app at throwaway folders before any test imports the server.

The server's config reads CRYOPILOT_APP_HOME and CRYOPILOT_SESSION_DB at import
time, so this runs first and keeps every test away from ~/.cryopilot. The
access check reads CRYOPILOT_ALLOWED_HOSTS at import time too; TestClient
sends ``Host: testserver``.
"""

from __future__ import annotations

import os
import tempfile

_home = tempfile.mkdtemp(prefix="cryopilot-tests-")
os.environ.setdefault("CRYOPILOT_APP_HOME", _home)
os.environ.setdefault("CRYOPILOT_SESSION_DB", os.path.join(_home, "sessions.sqlite3"))
os.environ.setdefault("CRYOPILOT_ALLOWED_HOSTS", "testserver")
# Tests never ask the website for new versions or add to the install count.
os.environ.setdefault("CRYOPILOT_NO_UPDATE_CHECK", "1")
os.environ.setdefault("CRYOPILOT_NO_ANALYTICS", "1")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _private_modeling_workspaces(monkeypatch, tmp_path_factory):
    """Projects made by tests get their modeling workspace in a temporary folder.

    From source the workspaces live in modeling_agent/workspaces/, outside the
    app home, so without this every test project would leave a folder there.
    """

    from app.server import files

    sandbox = tmp_path_factory.mktemp("modeling-sandbox")
    monkeypatch.setattr(files, "MODELING_SANDBOX_ROOT", sandbox)
    monkeypatch.setattr(files, "MODELING_WORKSPACES_DIR", sandbox / "workspaces")


@pytest.fixture(autouse=True)
def _no_relion_on_this_computer(monkeypatch):
    """A session start checks for RELION in a login shell. Tests get a fixed
    answer, RELION not found, so they do not depend on the computer; a test
    that needs RELION sets its own answer."""

    from app.server import relion_bridge

    def check_installation(setup="", timeout=120):
        missing = ["relion_refine"]
        return {"ok": False, "version": None, "programs": {}, "missing": missing, "blush": False, "mpi": False, "gpus": [],
                "error": f"RELION was not found {'after the setup command' if setup else 'on PATH'}: relion_refine missing."}

    monkeypatch.setattr(relion_bridge, "check_installation", check_installation)

