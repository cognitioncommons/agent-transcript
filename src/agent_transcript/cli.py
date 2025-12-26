"""
Command-line interface for agent-transcript.
"""

import json
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.tree import Tree
from rich.syntax import Syntax
from rich.text import Text

from .parser import parse_transcript, EventType
from .analyzer import analyze_transcript, get_tool_flow, summarize_conversation

console = Console()

EVENT_STYLES = {
    EventType.MESSAGE: ("white", ""),
    EventType.TOOL_CALL: ("cyan", "bold"),
    EventType.TOOL_RESULT: ("green", ""),
    EventType.THINKING: ("yellow", "dim"),
    EventType.ERROR: ("red", "bold"),
    EventType.SYSTEM: ("magenta", "dim"),
}

ROLE_ICONS = {
    'user': '',
    'assistant': '',
    'system': '',
    'tool': '',
}


@click.group()
def main():
    """
    Pretty-print and analyze agent tool-use transcripts.

    Parse transcripts from various LLM agent frameworks and
    visualize tool usage patterns.

    Examples:

        agent-transcript view run.json

        agent-transcript stats run.json

        agent-transcript tools run.json

        agent-transcript export --format html run.json
    """
    pass


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--compact", "-c", is_flag=True, help="Compact output")
@click.option("--no-content", is_flag=True, help="Hide message content")
@click.option("--tools-only", is_flag=True, help="Only show tool calls and results")
def view(file: str, compact: bool, no_content: bool, tools_only: bool):
    """
    View a transcript with pretty formatting.
    """
    events = parse_transcript(file)

    if tools_only:
        events = [e for e in events if e.type in (EventType.TOOL_CALL, EventType.TOOL_RESULT)]

    if not events:
        console.print("[dim]No events found in transcript[/dim]")
        return

    console.print(f"\n[bold]Transcript: {file}[/bold]")
    console.print(f"[dim]{len(events)} events[/dim]\n")

    for event in events:
        style, weight = EVENT_STYLES.get(event.type, ("white", ""))
        icon = ROLE_ICONS.get(event.role, '')

        # Header line
        header = Text()
        header.append(f"[{event.sequence}] ", style="dim")
        header.append(f"{icon} {event.role}", style=f"{style} {weight}")

        if event.type != EventType.MESSAGE:
            header.append(f" ({event.type.value})", style="dim")

        console.print(header)

        if no_content:
            continue

        # Content
        if event.type == EventType.TOOL_CALL:
            console.print(f"  Tool: [cyan bold]{event.tool_name}[/cyan bold]")
            if event.tool_input and not compact:
                input_str = json.dumps(event.tool_input, indent=2)
                if len(input_str) > 200:
                    input_str = input_str[:200] + "..."
                console.print(f"  Input: [dim]{input_str}[/dim]")

        elif event.type == EventType.TOOL_RESULT:
            status = "[green]" if event.tool_success else "[red]"
            console.print(f"  {status}{'Success' if event.tool_success else 'Failed'}[/]")
            if event.tool_output and not compact:
                output = event.tool_output[:200] + "..." if len(event.tool_output) > 200 else event.tool_output
                console.print(f"  Output: [dim]{output}[/dim]")

        elif event.content:
            content = event.content
            if compact and len(content) > 100:
                content = content[:100] + "..."
            elif len(content) > 500:
                content = content[:500] + "..."
            console.print(f"  {content}")

        if not compact:
            console.print()


@main.command()
@click.argument("file", type=click.Path(exists=True))
def stats(file: str):
    """
    Show statistics for a transcript.
    """
    events = parse_transcript(file)
    analysis = analyze_transcript(events)

    # Summary panel
    console.print(Panel(
        f"[bold]Total Events:[/bold] {analysis.total_events}\n"
        f"[bold]Messages:[/bold] {analysis.message_count}\n"
        f"[bold]Tool Calls:[/bold] {analysis.tool_call_count}\n"
        f"[bold]Tool Results:[/bold] {analysis.tool_result_count}\n"
        f"[bold]Thinking Blocks:[/bold] {analysis.thinking_count}\n"
        f"[bold]Errors:[/bold] {analysis.error_count}",
        title=f"Transcript Stats: {file}",
        border_style="blue",
    ))

    # Tool usage table
    if analysis.tools_used:
        table = Table(title="Tool Usage")
        table.add_column("Tool", style="cyan")
        table.add_column("Calls", justify="right")

        for tool, count in analysis.tools_used.most_common():
            table.add_row(tool, str(count))

        console.print(table)

    # Success rate
    if analysis.tool_call_count > 0:
        rate = analysis.tool_success_rate * 100
        color = "green" if rate >= 90 else "yellow" if rate >= 70 else "red"
        console.print(f"\n[bold]Tool Success Rate:[/bold] [{color}]{rate:.1f}%[/{color}]")

    # Failed tools
    if analysis.failed_tools:
        console.print("\n[bold red]Failed Tool Calls:[/bold red]")
        for failure in analysis.failed_tools:
            console.print(f"  [red]- {failure['tool']}[/red] at event {failure['sequence']}")

    # Role breakdown
    if analysis.role_message_counts:
        console.print("\n[bold]Events by Role:[/bold]")
        for role, count in analysis.role_message_counts.most_common():
            console.print(f"  {role}: {count}")


@main.command()
@click.argument("file", type=click.Path(exists=True))
def tools(file: str):
    """
    Show tool call flow for a transcript.
    """
    events = parse_transcript(file)
    flow = get_tool_flow(events)

    if not flow:
        console.print("[dim]No tool calls found[/dim]")
        return

    tree = Tree("[bold]Tool Flow[/bold]")

    for i, call in enumerate(flow):
        tool_name = call.get('tool', 'unknown')

        if call.get('success') is True:
            status = "[green]SUCCESS[/green]"
        elif call.get('success') is False:
            status = "[red]FAILED[/red]"
        else:
            status = "[yellow]PENDING[/yellow]"

        node = tree.add(f"[cyan]{tool_name}[/cyan] {status}")

        # Input
        if call.get('input'):
            input_str = json.dumps(call['input'])
            if len(input_str) > 80:
                input_str = input_str[:80] + "..."
            node.add(f"[dim]Input: {input_str}[/dim]")

        # Output
        if call.get('result'):
            result = str(call['result'])
            if len(result) > 80:
                result = result[:80] + "..."
            node.add(f"[dim]Result: {result}[/dim]")

    console.print(tree)


@main.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--format", "-f", "output_format",
              type=click.Choice(["markdown", "html", "json"]),
              default="markdown", help="Export format")
@click.option("--output", "-o", type=click.Path(), help="Output file")
def export(file: str, output_format: str, output: Optional[str]):
    """
    Export transcript to various formats.
    """
    events = parse_transcript(file)

    if output_format == "json":
        data = [
            {
                'type': e.type.value,
                'role': e.role,
                'content': e.content,
                'tool_name': e.tool_name,
                'tool_input': e.tool_input,
                'tool_output': e.tool_output,
                'tool_success': e.tool_success,
                'sequence': e.sequence,
            }
            for e in events
        ]
        result = json.dumps(data, indent=2)

    elif output_format == "markdown":
        lines = [f"# Agent Transcript: {file}\n"]

        for event in events:
            if event.type == EventType.MESSAGE:
                lines.append(f"## {event.role.title()}\n")
                lines.append(f"{event.content}\n")
            elif event.type == EventType.TOOL_CALL:
                lines.append(f"### Tool Call: `{event.tool_name}`\n")
                if event.tool_input:
                    lines.append("```json\n")
                    lines.append(json.dumps(event.tool_input, indent=2))
                    lines.append("\n```\n")
            elif event.type == EventType.TOOL_RESULT:
                status = "" if event.tool_success else ""
                lines.append(f"### Tool Result {status}\n")
                if event.tool_output:
                    lines.append(f"```\n{event.tool_output}\n```\n")
            elif event.type == EventType.THINKING:
                lines.append(f"> *Thinking:* {event.content[:200]}...\n")

        result = "\n".join(lines)

    elif output_format == "html":
        result = generate_html(events, file)

    if output:
        Path(output).write_text(result)
        console.print(f"Exported to {output}")
    else:
        console.print(result)


def generate_html(events, filename: str) -> str:
    """Generate HTML visualization of transcript."""
    html_parts = [
        "<!DOCTYPE html>",
        "<html><head>",
        "<title>Agent Transcript</title>",
        "<style>",
        "body { font-family: system-ui; max-width: 800px; margin: 0 auto; padding: 20px; }",
        ".event { margin: 10px 0; padding: 10px; border-radius: 8px; }",
        ".user { background: #e3f2fd; }",
        ".assistant { background: #f3e5f5; }",
        ".tool-call { background: #e0f7fa; border-left: 3px solid #00bcd4; }",
        ".tool-result { background: #e8f5e9; border-left: 3px solid #4caf50; }",
        ".tool-result.failed { background: #ffebee; border-left-color: #f44336; }",
        ".thinking { background: #fff8e1; font-style: italic; }",
        ".role { font-weight: bold; margin-bottom: 5px; }",
        ".tool-name { font-family: monospace; color: #00796b; }",
        "pre { background: #263238; color: #aed581; padding: 10px; border-radius: 4px; overflow-x: auto; }",
        "</style>",
        "</head><body>",
        f"<h1>Agent Transcript: {filename}</h1>",
    ]

    for event in events:
        if event.type == EventType.MESSAGE:
            html_parts.append(f'<div class="event {event.role}">')
            html_parts.append(f'<div class="role">{event.role.title()}</div>')
            html_parts.append(f'<div>{event.content}</div>')
            html_parts.append('</div>')

        elif event.type == EventType.TOOL_CALL:
            html_parts.append('<div class="event tool-call">')
            html_parts.append(f'<div class="role">Tool Call: <span class="tool-name">{event.tool_name}</span></div>')
            if event.tool_input:
                html_parts.append(f'<pre>{json.dumps(event.tool_input, indent=2)}</pre>')
            html_parts.append('</div>')

        elif event.type == EventType.TOOL_RESULT:
            failed = "" if event.tool_success else " failed"
            html_parts.append(f'<div class="event tool-result{failed}">')
            html_parts.append(f'<div class="role">Tool Result {"" if event.tool_success else ""}</div>')
            if event.tool_output:
                html_parts.append(f'<pre>{event.tool_output[:500]}</pre>')
            html_parts.append('</div>')

        elif event.type == EventType.THINKING:
            html_parts.append('<div class="event thinking">')
            html_parts.append(f'<div class="role">Thinking</div>')
            html_parts.append(f'<div>{event.content[:500]}...</div>')
            html_parts.append('</div>')

    html_parts.append("</body></html>")
    return "\n".join(html_parts)


if __name__ == "__main__":
    main()
