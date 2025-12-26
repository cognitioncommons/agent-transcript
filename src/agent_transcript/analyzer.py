"""
Transcript analysis and statistics.
"""

from dataclasses import dataclass, field
from collections import Counter

from .parser import TranscriptEvent, EventType


@dataclass
class TranscriptStats:
    """Statistics from analyzing a transcript."""
    total_events: int = 0
    message_count: int = 0
    tool_call_count: int = 0
    tool_result_count: int = 0
    thinking_count: int = 0
    error_count: int = 0

    # Tool-specific stats
    tools_used: Counter = field(default_factory=Counter)
    tool_success_rate: float = 1.0
    failed_tools: list = field(default_factory=list)

    # Role stats
    role_message_counts: Counter = field(default_factory=Counter)

    # Content stats
    total_chars: int = 0
    avg_message_length: float = 0


def analyze_transcript(events: list[TranscriptEvent]) -> TranscriptStats:
    """
    Analyze a list of transcript events.

    Returns comprehensive statistics about the transcript.
    """
    stats = TranscriptStats()
    stats.total_events = len(events)

    tool_successes = 0
    tool_failures = 0

    for event in events:
        # Count by type
        if event.type == EventType.MESSAGE:
            stats.message_count += 1
            stats.total_chars += len(event.content)
        elif event.type == EventType.TOOL_CALL:
            stats.tool_call_count += 1
            if event.tool_name:
                stats.tools_used[event.tool_name] += 1
        elif event.type == EventType.TOOL_RESULT:
            stats.tool_result_count += 1
            if event.tool_success:
                tool_successes += 1
            else:
                tool_failures += 1
                stats.failed_tools.append({
                    'tool': event.tool_name,
                    'output': event.tool_output[:100] if event.tool_output else None,
                    'sequence': event.sequence,
                })
        elif event.type == EventType.THINKING:
            stats.thinking_count += 1
            stats.total_chars += len(event.content)
        elif event.type == EventType.ERROR:
            stats.error_count += 1

        # Count by role
        stats.role_message_counts[event.role] += 1

    # Calculate derived stats
    total_tool_results = tool_successes + tool_failures
    if total_tool_results > 0:
        stats.tool_success_rate = tool_successes / total_tool_results

    if stats.message_count > 0:
        stats.avg_message_length = stats.total_chars / stats.message_count

    return stats


def get_tool_flow(events: list[TranscriptEvent]) -> list[dict]:
    """
    Extract the flow of tool calls and results.

    Returns a list of tool invocation records.
    """
    flow = []
    pending_calls = {}  # tool_call_id -> call info

    for event in events:
        if event.type == EventType.TOOL_CALL:
            call_id = event.metadata.get('tool_call_id') or event.metadata.get('tool_use_id')
            call_info = {
                'tool': event.tool_name,
                'input': event.tool_input,
                'sequence': event.sequence,
                'call_id': call_id,
                'result': None,
                'success': None,
            }
            if call_id:
                pending_calls[call_id] = call_info
            flow.append(call_info)

        elif event.type == EventType.TOOL_RESULT:
            call_id = event.metadata.get('tool_call_id') or event.metadata.get('tool_use_id')
            if call_id and call_id in pending_calls:
                pending_calls[call_id]['result'] = event.tool_output
                pending_calls[call_id]['success'] = event.tool_success
            else:
                # Unmatched result
                flow.append({
                    'tool': event.tool_name or 'unknown',
                    'input': None,
                    'sequence': event.sequence,
                    'call_id': call_id,
                    'result': event.tool_output,
                    'success': event.tool_success,
                })

    return flow


def summarize_conversation(events: list[TranscriptEvent], max_length: int = 500) -> str:
    """
    Generate a brief summary of the conversation.
    """
    parts = []

    user_messages = [e for e in events if e.role == 'user' and e.type == EventType.MESSAGE]
    assistant_messages = [e for e in events if e.role == 'assistant' and e.type == EventType.MESSAGE]
    tool_calls = [e for e in events if e.type == EventType.TOOL_CALL]

    if user_messages:
        first_user = user_messages[0].content[:100]
        parts.append(f"User asked: {first_user}...")

    if tool_calls:
        tools = list(set(tc.tool_name for tc in tool_calls if tc.tool_name))
        parts.append(f"Agent used tools: {', '.join(tools)}")

    if assistant_messages:
        last_assistant = assistant_messages[-1].content[:200]
        parts.append(f"Final response: {last_assistant}...")

    summary = " | ".join(parts)
    if len(summary) > max_length:
        summary = summary[:max_length - 3] + "..."

    return summary
