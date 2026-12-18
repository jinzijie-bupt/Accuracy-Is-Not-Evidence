"""Measuring and training evidence dependence in video temporal grounding.

    from evidence_audit import load_model, audit_model, gamma, data
"""
from . import audit, data, edits, models, objective, readouts
from .audit import audit_model, audit_question, gamma, model_drops
from .data import VideoConfig, decode_video
from .models import load_model

__version__ = "1.0.0"
__all__ = ["audit", "data", "edits", "models", "objective", "readouts", "audit_model", "audit_question", "gamma",
           "model_drops", "VideoConfig", "decode_video", "load_model"]
