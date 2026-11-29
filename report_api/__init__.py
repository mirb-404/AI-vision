"""Read-only reporting interface for writing the project report.

Lives outside the app (`backend/app`) on purpose: it only reads the app's database and reuses the
app's own stats code, and it can be deleted without touching the product. The backend mounts it
at `/report` when this folder exists (one hook in `backend/app/main.py`), so it runs in the same
process and starts with `./run.sh`.

Everything is GET and read-only. Participant names are replaced by P1, P2, ... If the environment
variable REPORT_API_TOKEN is set, every request must pass it as `?token=...` (or header
`X-Report-Token`); without it the API is open like the rest of the app (which has no login).

Start with `GET /report/` (index) or `GET /report/summary.md` (everything in one Markdown page).
"""

from .api import install

__all__ = ["install"]
