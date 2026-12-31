"""Render all ten panels, or only the named ones, at their ACL print sizes."""

import importlib
import sys

JOBS = {
    "plane": ("theory_figures", "plane"),
    "contrasts": ("pipeline", "diagram"),
    "matched": ("primary_figures", "matched"),
    "effects": ("primary_figures", "effects"),
    "edits": ("primary_figures", "edits"),
    "risk": ("primary_figures", "risk"),
    "response": ("theory_figures", "response"),
    "operations": ("transfer_figures", "operations"),
    "evolution": ("transfer_figures", "evolution"),
    "languages": ("transfer_figures", "languages"),
}
if __name__ == "__main__":
    for key in sys.argv[1:] or JOBS:
        module, fn = JOBS[key]
        getattr(importlib.import_module(module), fn)()
