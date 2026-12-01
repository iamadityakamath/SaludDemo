"""Vercel entry point: the Phase 1 agent dashboard as the team website (Agent Call Analysis).

Vercel routes every path here except the Payment Propensity page (/propensity/, built from app/frontend) and its data
(/api/phase2/, api/propensity.py); see vercel.json. Settings are Vercel environment variables:
  DATABASE_URL   the team's Neon connection string (pooled)
  SITE_USER      the name shown and saved as "added by" on uploads (default "team")

Open site: no passcode or sign-in (the team lead's decision, 2026-12-01). Anyone with the link can read the calls and
upload new ones. Pages send X-Robots-Tag: noindex so search engines don't list them.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from salud_pipeline.phase1.dashboard import make_handler  # noqa: E402
from salud_pipeline.phase1.store import Store  # noqa: E402

# A fixed user instead of a passcode session: the page analyzes uploads itself (/api/analyze/run), as on the website.
_Dashboard = make_handler(Store(max_size=2), rater=os.environ.get("SITE_USER", "team")[:100] or "team")


class handler(_Dashboard):  # noqa: N801  Vercel looks for a top-level class named `handler`
    pass
