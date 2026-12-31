"""Shared PyMuPDF setup.

PyMuPDF is not thread-safe, so every call into it must hold :data:`PYMUPDF_LOCK`. Work runs
in worker threads (to keep the event loop free) but is serialised by this lock; scale out
with multiple worker processes.
"""

import threading

import pymupdf

# Report problems through exceptions only, not by printing to stderr.
pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

PYMUPDF_LOCK = threading.RLock()
