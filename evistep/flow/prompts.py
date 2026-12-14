"""Prompts and tool schema for EviStep-RL multi-hop retrieval agent."""

from __future__ import annotations

EVISTEP_SYSTEM_PROMPT = (
    "You are a research agent. Your goal is to answer the User Query using Wikipedia search evidence."
)

EVISTEP_USER_PROMPT = """### User Query
{user_query}

### History Actions
{history_actions}

### Retrieved Passages
{passage_list}

### Recent tool / format issues
{tool_feedback}

### Instructions
Analyze the **Retrieved Passages** and **History Actions** to determine the next set of actions.
Enclose your analysis of the state and decision logic within `<analysis>...</analysis>` tags.
**You support parallel tool calling.**
You should output multiple tool calls in a single step if several independent actions are valuable at the current state.
**Attend to the history actions and avoid repeating the same search queries.**
When you can answer the question from the current passages, put the short final answer inside `<answer></answer>`
tags (no explanation) instead of further tool calls.

### Output Format
<analysis>
[Your analysis of the current state and decision logic...]
</analysis>
<tool_call>
[Tool call 1]
</tool_call>
"""

EVISTEP_SYNTHESIS_PROMPT = """### User Query
{user_query}

### History Actions
{history_actions}

### Retrieved Passages
{passage_list}

### Instructions
Search step budget is now complete. Do NOT emit any `<tool_call>`.
Synthesize the evidence in **Retrieved Passages**, enclose brief reasoning in `<analysis>...</analysis>`,
and output the concise final answer inside `<answer></answer>` tags (entity, date, number, or yes/no only).
"""

SEARCH_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search",
        "description": (
            "Search Wikipedia for passages relevant to the user question. "
            "Use natural-language or keyword queries; must differ from prior history queries when possible."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "A single search query (natural language or keywords). "
                        "Must differ from all history queries when seeking new evidence."
                    ),
                }
            },
            "required": ["query"],
        },
    },
}

EVISTEP_TOOL_SCHEMAS = [SEARCH_TOOL_SCHEMA]
