"""
agent-transcript: Pretty-print and analyze agent tool-use transcripts.

Parse and visualize tool-use patterns from LLM agent runs across
different frameworks (OpenAI, Anthropic, LangChain, etc.)
"""

__version__ = "0.1.0"

from .parser import parse_transcript, TranscriptEvent, EventType
from .analyzer import analyze_transcript, TranscriptStats

__all__ = [
    "parse_transcript",
    "TranscriptEvent",
    "EventType",
    "analyze_transcript",
    "TranscriptStats",
]
