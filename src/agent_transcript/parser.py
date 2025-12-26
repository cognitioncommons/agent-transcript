"""
Transcript parser for various LLM agent formats.

Supports:
- OpenAI function calling / tool use format
- Anthropic tool use format
- LangChain agent output format
- Generic message-based formats
"""

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Any
from pathlib import Path


class EventType(Enum):
    """Types of events in an agent transcript."""
    MESSAGE = "message"          # User or assistant message
    TOOL_CALL = "tool_call"      # Tool/function call request
    TOOL_RESULT = "tool_result"  # Result from tool execution
    THINKING = "thinking"        # Thinking/reasoning block
    ERROR = "error"              # Error during execution
    SYSTEM = "system"            # System message


@dataclass
class TranscriptEvent:
    """A single event in an agent transcript."""
    type: EventType
    role: str  # user, assistant, system, tool
    content: str
    timestamp: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    # For tool events
    tool_name: Optional[str] = None
    tool_input: Optional[dict] = None
    tool_output: Optional[str] = None
    tool_success: bool = True

    # For tracking
    sequence: int = 0


def detect_format(data: Any) -> str:
    """Detect the format of a transcript file."""
    if isinstance(data, list):
        if data and isinstance(data[0], dict):
            first = data[0]

            # OpenAI format
            if 'role' in first and 'content' in first:
                if any('tool_calls' in m for m in data if isinstance(m, dict)):
                    return 'openai'
                return 'messages'

            # LangChain format
            if 'type' in first and first.get('type') in ('human', 'ai', 'tool'):
                return 'langchain'

    elif isinstance(data, dict):
        # Anthropic format
        if 'content' in data and isinstance(data.get('content'), list):
            if any(c.get('type') == 'tool_use' for c in data['content'] if isinstance(c, dict)):
                return 'anthropic'

        # Wrapped format
        if 'messages' in data:
            return detect_format(data['messages'])
        if 'events' in data:
            return 'events'
        if 'transcript' in data:
            return detect_format(data['transcript'])

    return 'unknown'


def parse_transcript(source: str | Path | dict | list) -> list[TranscriptEvent]:
    """
    Parse a transcript from various sources and formats.

    Args:
        source: File path, JSON string, or parsed data

    Returns:
        List of TranscriptEvent objects
    """
    # Load data
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.exists():
            with open(path) as f:
                data = json.load(f)
        else:
            # Try parsing as JSON string
            data = json.loads(source)
    else:
        data = source

    # Detect format
    fmt = detect_format(data)

    # Parse based on format
    if fmt == 'openai':
        return parse_openai_format(data)
    elif fmt == 'anthropic':
        return parse_anthropic_format(data)
    elif fmt == 'langchain':
        return parse_langchain_format(data)
    elif fmt == 'messages':
        return parse_messages_format(data)
    elif fmt == 'events':
        return parse_events_format(data)
    else:
        # Try generic parsing
        return parse_generic_format(data)


def parse_openai_format(messages: list) -> list[TranscriptEvent]:
    """Parse OpenAI function calling / tool use format."""
    events = []
    seq = 0

    for msg in messages:
        role = msg.get('role', 'unknown')
        content = msg.get('content', '')

        # Regular message (skip tool role - handled separately)
        if content and role != 'tool':
            events.append(TranscriptEvent(
                type=EventType.SYSTEM if role == 'system' else EventType.MESSAGE,
                role=role,
                content=content if isinstance(content, str) else str(content),
                sequence=seq,
            ))
            seq += 1

        # Tool calls (in assistant messages)
        tool_calls = msg.get('tool_calls', [])
        for tc in tool_calls:
            func = tc.get('function', {})
            events.append(TranscriptEvent(
                type=EventType.TOOL_CALL,
                role='assistant',
                content=f"Calling {func.get('name', 'unknown')}",
                tool_name=func.get('name'),
                tool_input=parse_json_safe(func.get('arguments', '{}')),
                metadata={'tool_call_id': tc.get('id')},
                sequence=seq,
            ))
            seq += 1

        # Tool result
        if role == 'tool':
            events.append(TranscriptEvent(
                type=EventType.TOOL_RESULT,
                role='tool',
                content=content if isinstance(content, str) else str(content),
                tool_output=content if isinstance(content, str) else str(content),
                metadata={'tool_call_id': msg.get('tool_call_id')},
                sequence=seq,
            ))
            seq += 1

    return events


def parse_anthropic_format(data: dict) -> list[TranscriptEvent]:
    """Parse Anthropic tool use format."""
    events = []
    seq = 0

    content_blocks = data.get('content', [])

    for block in content_blocks:
        block_type = block.get('type', '')

        if block_type == 'text':
            events.append(TranscriptEvent(
                type=EventType.MESSAGE,
                role='assistant',
                content=block.get('text', ''),
                sequence=seq,
            ))
            seq += 1

        elif block_type == 'tool_use':
            events.append(TranscriptEvent(
                type=EventType.TOOL_CALL,
                role='assistant',
                content=f"Calling {block.get('name', 'unknown')}",
                tool_name=block.get('name'),
                tool_input=block.get('input', {}),
                metadata={'tool_use_id': block.get('id')},
                sequence=seq,
            ))
            seq += 1

        elif block_type == 'tool_result':
            events.append(TranscriptEvent(
                type=EventType.TOOL_RESULT,
                role='tool',
                content=str(block.get('content', '')),
                tool_output=str(block.get('content', '')),
                tool_success=not block.get('is_error', False),
                metadata={'tool_use_id': block.get('tool_use_id')},
                sequence=seq,
            ))
            seq += 1

        elif block_type == 'thinking':
            events.append(TranscriptEvent(
                type=EventType.THINKING,
                role='assistant',
                content=block.get('thinking', ''),
                sequence=seq,
            ))
            seq += 1

    return events


def parse_langchain_format(messages: list) -> list[TranscriptEvent]:
    """Parse LangChain agent output format."""
    events = []
    seq = 0

    for msg in messages:
        msg_type = msg.get('type', '')

        if msg_type == 'human':
            events.append(TranscriptEvent(
                type=EventType.MESSAGE,
                role='user',
                content=msg.get('content', ''),
                sequence=seq,
            ))
            seq += 1

        elif msg_type == 'ai':
            content = msg.get('content', '')
            if content:
                events.append(TranscriptEvent(
                    type=EventType.MESSAGE,
                    role='assistant',
                    content=content,
                    sequence=seq,
                ))
                seq += 1

            # Check for tool calls
            for tc in msg.get('tool_calls', []):
                events.append(TranscriptEvent(
                    type=EventType.TOOL_CALL,
                    role='assistant',
                    content=f"Calling {tc.get('name', 'unknown')}",
                    tool_name=tc.get('name'),
                    tool_input=tc.get('args', {}),
                    sequence=seq,
                ))
                seq += 1

        elif msg_type == 'tool':
            events.append(TranscriptEvent(
                type=EventType.TOOL_RESULT,
                role='tool',
                content=str(msg.get('content', '')),
                tool_name=msg.get('name'),
                tool_output=str(msg.get('content', '')),
                sequence=seq,
            ))
            seq += 1

    return events


def parse_messages_format(messages: list) -> list[TranscriptEvent]:
    """Parse simple messages format."""
    events = []

    for i, msg in enumerate(messages):
        role = msg.get('role', 'unknown')
        content = msg.get('content', '')

        event_type = EventType.MESSAGE
        if role == 'system':
            event_type = EventType.SYSTEM

        events.append(TranscriptEvent(
            type=event_type,
            role=role,
            content=content if isinstance(content, str) else str(content),
            sequence=i,
        ))

    return events


def parse_events_format(data: dict) -> list[TranscriptEvent]:
    """Parse generic events format."""
    events = []
    raw_events = data.get('events', [])

    for i, evt in enumerate(raw_events):
        event_type = EventType(evt.get('type', 'message'))
        events.append(TranscriptEvent(
            type=event_type,
            role=evt.get('role', 'unknown'),
            content=evt.get('content', ''),
            tool_name=evt.get('tool_name'),
            tool_input=evt.get('tool_input'),
            tool_output=evt.get('tool_output'),
            tool_success=evt.get('tool_success', True),
            timestamp=evt.get('timestamp'),
            metadata=evt.get('metadata', {}),
            sequence=i,
        ))

    return events


def parse_generic_format(data: Any) -> list[TranscriptEvent]:
    """Attempt to parse unknown format."""
    events = []

    if isinstance(data, dict):
        # Try to find messages anywhere
        for key in ['messages', 'conversation', 'history', 'events', 'transcript']:
            if key in data:
                return parse_transcript(data[key])

    elif isinstance(data, list):
        return parse_messages_format(data)

    # Last resort - stringify
    events.append(TranscriptEvent(
        type=EventType.MESSAGE,
        role='unknown',
        content=json.dumps(data, indent=2),
        sequence=0,
    ))

    return events


def parse_json_safe(s: str) -> dict:
    """Safely parse JSON string to dict."""
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return {'raw': s}
