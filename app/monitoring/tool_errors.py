"""Map known tool signals to safe constants. Never echo tool exception text."""

import re
from typing import NamedTuple


class ToolIssue(NamedTuple):
    title: str
    cause: str
    action: str


ISSUES = {
    "division_by_zero": ToolIssue(
        "Calculator division by zero", "The divisor may be zero.",
        "Check the denominator before calling the calculator. Handle zero as undefined.",
    ),
    "invalid_expression": ToolIssue(
        "Invalid calculator expression", "The expression may be empty or incomplete.",
        "Supply a complete expression with paired parentheses and operands on both sides.",
    ),
    "unsupported_operation": ToolIssue(
        "Unsupported calculator operation", "The input may require unsupported syntax or values.",
        "Use real numbers, parentheses and the operators +, -, *, / or ** only.",
    ),
    "calculator_limit": ToolIssue(
        "Calculator limit exceeded", "The expression or result may exceed the calculator limits.",
        "Reduce the exponent, nesting or expression length and check for non-finite values.",
    ),
    "empty_query": ToolIssue(
        "Missing search keywords", "The query may contain no searchable words.",
        "Provide at least one keyword before searching the knowledge base.",
    ),
    "knowledge_base_unavailable": ToolIssue(
        "Knowledge base unavailable", "Search documents may be missing or unreadable.",
        "Check that data/knowledge_base contains readable .md or .txt files.",
    ),
    "unsupported_city": ToolIssue(
        "Unsupported weather location", "The city may be outside the simulated weather dataset.",
        "Choose Jaipur, Delhi, Mumbai or Bangalore for the mock weather tool.",
    ),
    "missing_result": ToolIssue(
        "Missing tool result", "A requested call has no matching result.",
        "Check that each tool returns a message with the original tool call ID.",
    ),
    "tool_timeout": ToolIssue(
        "Tool timed out", "The operation may have exceeded its timeout.",
        "Check the tool's response time and timeout setting before retrying.",
    ),
}


def classify_tool_error(tool: str | None, message: object) -> str | None:
    """Classify failed messages only. Ignore unknown or non-text payloads."""
    if not isinstance(message, str):
        return None
    if message == "Missing tool result.":
        return "missing_result"
    if re.search(r"\bTimeoutError\b|\btimed out\b", message, re.I):
        return "tool_timeout"
    if tool == "calculator":
        if re.search(r"\bZeroDivisionError\b|\bdivision by zero\b", message, re.I):
            return "division_by_zero"
        if message.startswith(("Error: The expression has invalid syntax", "Error: Please provide")):
            return "invalid_expression"
        if message.startswith(("Error: Only ", "Error: That arithmetic", "Error: Complex-number")):
            return "unsupported_operation"
        if message.startswith(("Error: Exponents ", "Error: Expressions ", "Error: The result ",
                               "Error: The expression is nested", "Error: The expression must use finite")):
            return "calculator_limit"
    if tool == "mock_weather" and message.startswith("Unsupported city:"):
        return "unsupported_city"
    if tool == "knowledge_base_search":
        if message.startswith("Please provide one or more keywords"):
            return "empty_query"
        if message.startswith(("Knowledge base directory not found", "Could not list knowledge",
                               "No .txt or .md documents", "Could not read all knowledge")):
            return "knowledge_base_unavailable"
    return None


def recorded_issue(event) -> str | None:
    code = event.metadata.get("error_category")
    if isinstance(code, str) and code in ISSUES:
        return code
    # Older traces discarded the error message. Recognize only an unambiguous
    # literal zero divisor, without running expressions or touching stored data.
    if (event.tool_name == "calculator" and event.error == "Tool execution returned an error."
            and isinstance(event.input, dict)):
        expression = event.input.get("expression")
        if isinstance(expression, str) and re.fullmatch(
            r"\s*[+-]?\d+(?:\.\d+)?\s*/\s*[+-]?0+(?:\.0+)?\s*", expression
        ):
            return "division_by_zero"
    return classify_tool_error(event.tool_name, event.error)
