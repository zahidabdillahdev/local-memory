"""Reusable Textual widgets for local-memory."""

from .banner import BrandBanner
from .detail import DetailPane
from .doctor_pane import DoctorPane
from .scope_list import ScopeList
from .tables import FactTable, PendingTable, ReviewTable, SessionTable, TrashTable

__all__ = [
    "BrandBanner",
    "DetailPane",
    "DoctorPane",
    "FactTable",
    "PendingTable",
    "ReviewTable",
    "ScopeList",
    "SessionTable",
    "TrashTable",
]