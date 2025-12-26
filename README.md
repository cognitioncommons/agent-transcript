# agent-transcript

Pretty-print and analyze agent tool-use transcripts.

Parse transcripts from various LLM agent frameworks (OpenAI, Anthropic, LangChain) and visualize tool usage patterns.

## Installation

```bash
pip install agent-transcript
```

Or from source:

```bash
git clone https://github.com/cognitioncommons/agent-transcript.git
cd agent-transcript
pip install -e .
```

## Usage

### View a Transcript

```bash
# Pretty-print a transcript
agent-transcript view run.json

# Compact output
agent-transcript view run.json --compact

# Show only tool calls and results
agent-transcript view run.json --tools-only

# Hide message content
agent-transcript view run.json --no-content
```

### Get Statistics

```bash
agent-transcript stats run.json
```

Output includes:
- Total events, messages, tool calls
- Tool usage frequency
- Success/failure rates
- Role breakdown

### Visualize Tool Flow

```bash
agent-transcript tools run.json
```

Shows a tree visualization of tool calls with inputs, outputs, and status.

### Export to Different Formats

```bash
# Export to Markdown
agent-transcript export run.json

# Export to HTML
agent-transcript export --format html run.json

# Export to JSON (normalized format)
agent-transcript export --format json run.json

# Save to file
agent-transcript export --format html --output report.html run.json
```

## Supported Formats

### OpenAI Function Calling / Tool Use

```json
[
  {"role": "user", "content": "What's the weather?"},
  {"role": "assistant", "content": null, "tool_calls": [
    {"id": "call_123", "function": {"name": "get_weather", "arguments": "{\"city\": \"NYC\"}"}}
  ]},
  {"role": "tool", "tool_call_id": "call_123", "content": "72°F, sunny"}
]
```

### Anthropic Tool Use

```json
{
  "content": [
    {"type": "text", "text": "Let me check the weather."},
    {"type": "tool_use", "id": "tu_123", "name": "get_weather", "input": {"city": "NYC"}},
    {"type": "tool_result", "tool_use_id": "tu_123", "content": "72°F, sunny"}
  ]
}
```

### LangChain Agent Output

```json
[
  {"type": "human", "content": "What's the weather?"},
  {"type": "ai", "content": "", "tool_calls": [{"name": "get_weather", "args": {"city": "NYC"}}]},
  {"type": "tool", "name": "get_weather", "content": "72°F, sunny"}
]
```

### Generic Messages Format

```json
[
  {"role": "user", "content": "Hello"},
  {"role": "assistant", "content": "Hi there!"}
]
```

### Events Format

```json
{
  "events": [
    {"type": "message", "role": "user", "content": "Hello"},
    {"type": "tool_call", "role": "assistant", "tool_name": "search", "tool_input": {"q": "test"}},
    {"type": "tool_result", "role": "tool", "tool_output": "Results...", "tool_success": true}
  ]
}
```

## Python API

```python
from agent_transcript import parse_transcript, analyze_transcript

# Parse a transcript file
events = parse_transcript("run.json")

# Or parse from a dict/list
events = parse_transcript([
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi!"}
])

# Analyze the transcript
stats = analyze_transcript(events)
print(f"Tool calls: {stats.tool_call_count}")
print(f"Success rate: {stats.tool_success_rate:.1%}")
print(f"Tools used: {dict(stats.tools_used)}")
```

### Event Types

```python
from agent_transcript import EventType

EventType.MESSAGE      # User or assistant message
EventType.TOOL_CALL    # Tool/function call request
EventType.TOOL_RESULT  # Result from tool execution
EventType.THINKING     # Thinking/reasoning block
EventType.ERROR        # Error during execution
EventType.SYSTEM       # System message
```

### TranscriptEvent Fields

```python
event.type         # EventType
event.role         # 'user', 'assistant', 'system', 'tool'
event.content      # Message content
event.tool_name    # Name of tool (for tool events)
event.tool_input   # Tool input parameters (dict)
event.tool_output  # Tool output (string)
event.tool_success # Whether tool succeeded (bool)
event.sequence     # Event sequence number
event.metadata     # Additional metadata (dict)
```

## Example Output

### Stats Command

```
╭─────────────────────────────────────────╮
│         Transcript Stats: run.json      │
├─────────────────────────────────────────┤
│ Total Events: 15                        │
│ Messages: 6                             │
│ Tool Calls: 4                           │
│ Tool Results: 4                         │
│ Thinking Blocks: 1                      │
│ Errors: 0                               │
╰─────────────────────────────────────────╯

        Tool Usage
┏━━━━━━━━━━━━━━━┳━━━━━━━┓
┃ Tool          ┃ Calls ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━┩
│ web_search    │     2 │
│ read_file     │     1 │
│ write_file    │     1 │
└───────────────┴───────┘

Tool Success Rate: 100.0%

Events by Role:
  assistant: 7
  user: 4
  tool: 4
```

### Tools Command

```
Tool Flow
├── web_search SUCCESS
│   ├── Input: {"query": "python tutorials"}
│   └── Result: Found 10 results...
├── read_file SUCCESS
│   ├── Input: {"path": "/tmp/notes.txt"}
│   └── Result: Contents of the file...
└── write_file SUCCESS
    ├── Input: {"path": "/tmp/output.txt", "content": "..."}
    └── Result: File written successfully
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions welcome! Please open an issue or submit a pull request.

Part of the [Cognition Commons](https://cognitioncommons.org) project.
