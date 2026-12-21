"""Small, self-contained tools for the AgentSentinel sample agent."""

import ast
import math
import re
from pathlib import Path

from langchain_core.tools import ToolException, tool


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_KNOWLEDGE_BASE_DIRECTORY = _PROJECT_ROOT / "data" / "knowledge_base"
_MAX_EXPRESSION_LENGTH = 256
_MAX_EXPONENT_MAGNITUDE = 1_000
_MAX_INTEGER_BITS = 4_096
_MAX_SEARCH_RESULTS = 5
_MAX_SNIPPETS_PER_FILE = 3


def _evaluate_arithmetic(node: ast.AST) -> int | float:
    """Evaluate one supported arithmetic expression node."""
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolException("Error: Only integer and decimal numbers are supported.")
        if isinstance(value, float) and not math.isfinite(value):
            raise ToolException("Error: The expression must use finite numbers.")
        return value

    if isinstance(node, ast.UnaryOp):
        value = _evaluate_arithmetic(node.operand)
        if isinstance(node.op, ast.UAdd):
            return value
        if isinstance(node.op, ast.USub):
            return -value
        raise ToolException("Error: Only unary plus and minus are supported.")

    if isinstance(node, ast.BinOp):
        left = _evaluate_arithmetic(node.left)
        right = _evaluate_arithmetic(node.right)

        if isinstance(node.op, ast.Add):
            result = left + right
        elif isinstance(node.op, ast.Sub):
            result = left - right
        elif isinstance(node.op, ast.Mult):
            result = left * right
        elif isinstance(node.op, ast.Div):
            result = left / right
        elif isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT_MAGNITUDE:
                raise ToolException(
                    f"Error: Exponents must be between -{_MAX_EXPONENT_MAGNITUDE} "
                    f"and {_MAX_EXPONENT_MAGNITUDE}."
                )
            result = left**right
        else:
            raise ToolException("Error: That arithmetic operation is not supported.")

        if isinstance(result, complex):
            raise ToolException("Error: Complex-number results are not supported.")
        if isinstance(result, int) and result.bit_length() > _MAX_INTEGER_BITS:
            raise ToolException("Error: The result is too large.")
        if isinstance(result, float) and not math.isfinite(result):
            raise ToolException("Error: The result is too large or not a finite number.")
        return result

    raise ToolException("Error: Only numbers and basic arithmetic operations are supported.")


@tool
def calculator(expression: str) -> str:
    """Safely calculate an expression using +, -, *, /, **, and parentheses.

    The expression may contain numeric literals and arithmetic operators only.
    Variables, function calls, and other Python syntax are rejected.
    """
    expression = expression.strip()
    if not expression:
        raise ToolException("Error: Please provide a mathematical expression.")
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ToolException(f"Error: Expressions must be {_MAX_EXPRESSION_LENGTH} characters or fewer.")

    try:
        syntax_tree = ast.parse(expression, mode="eval")
        result = _evaluate_arithmetic(syntax_tree.body)
    except SyntaxError:
        raise ToolException("Error: The expression has invalid syntax.")
    except ZeroDivisionError:
        raise ToolException("Error: Division by zero is not allowed.")
    except RecursionError:
        raise ToolException("Error: The expression is nested too deeply.")
    except (OverflowError, ValueError):
        raise ToolException("Error: The expression could not be evaluated.") from None

    return f"{expression} = {result}"


@tool
def knowledge_base_search(query: str) -> str:
    """Find keyword matches in Markdown and text files under data/knowledge_base.

    Matching is case-insensitive. The result includes matching filenames and
    a few lines of context; this tool does not use embeddings or external APIs.
    """
    keywords = set(re.findall(r"\w+", query.casefold()))
    if not keywords:
        raise ToolException("Please provide one or more keywords to search for.")

    if not _KNOWLEDGE_BASE_DIRECTORY.is_dir():
        raise ToolException("Knowledge base directory not found.")

    matches: list[tuple[int, str, list[str]]] = []
    read_errors = 0

    try:
        documents = sorted(
            path
            for path in _KNOWLEDGE_BASE_DIRECTORY.rglob("*")
            if path.is_file() and path.suffix.casefold() in {".txt", ".md"}
        )
    except OSError:
        raise ToolException("Could not list knowledge base documents.") from None

    for document_path in documents:
        try:
            document_text = document_path.read_text(
                encoding="utf-8",
                errors="replace",
            )
        except OSError:
            read_errors += 1
            continue

        matching_lines = [
            line.strip()
            for line in document_text.splitlines()
            if keywords.intersection(re.findall(r"\w+", line.casefold()))
        ]
        filename_words = set(re.findall(r"\w+", document_path.stem.casefold()))
        matched_keywords = keywords.intersection(filename_words)
        for line in matching_lines:
            matched_keywords.update(
                keywords.intersection(re.findall(r"\w+", line.casefold()))
            )

        if matched_keywords:
            relative_name = document_path.relative_to(
                _KNOWLEDGE_BASE_DIRECTORY
            ).as_posix()
            matches.append(
                (
                    len(matched_keywords),
                    relative_name,
                    matching_lines[:_MAX_SNIPPETS_PER_FILE],
                )
            )

    if not matches:
        message = "No matching documents found."
        if not documents:
            raise ToolException("No .txt or .md documents found in the knowledge base.")
        if read_errors:
            raise ToolException("Could not read all knowledge base documents.")
        return message

    matches.sort(key=lambda match: (-match[0], match[1].casefold()))
    result_lines = ["Knowledge base matches:"]
    for _, filename, snippets in matches[:_MAX_SEARCH_RESULTS]:
        result_lines.append(f"- {filename}")
        if snippets:
            result_lines.extend(f"  {snippet}" for snippet in snippets)
        else:
            result_lines.append("  Filename matched; no matching text line found.")

    if read_errors:
        result_lines.append(f"Skipped {read_errors} unreadable documents.")
    return "\n".join(result_lines)


_SIMULATED_WEATHER: dict[str, tuple[int, int, str]] = {
    "jaipur": (34, 28, "Sunny"),
    "delhi": (31, 42, "Partly cloudy"),
    "mumbai": (29, 76, "Humid with light clouds"),
    "bangalore": (26, 54, "Mild and cloudy"),
}


@tool
def mock_weather(city: str) -> str:
    """Return simulated weather for Jaipur, Delhi, Mumbai, or Bangalore.

    The temperature, humidity, and conditions are fixed sample values, not a
    live forecast or a real-time observation.
    """
    normalized_city = city.strip().casefold()
    weather = _SIMULATED_WEATHER.get(normalized_city)
    if weather is None:
        supported_cities = ", ".join(
            city_name.title() for city_name in _SIMULATED_WEATHER
        )
        raise ToolException(
            f"Unsupported city: {city.strip() or '(empty)'}. "
            f"Supported cities are: {supported_cities}."
        )

    temperature, humidity, conditions = weather
    return (
        f"Simulated weather for {city.strip().title()}: "
        f"{temperature} degrees C, {humidity}% humidity, {conditions}. "
        "This is simulated data, not real-time weather."
    )

# LangChain returns the same friendly text for direct calls and marks the
# corresponding ToolMessage as an error when invoked by the graph.
for _tool in (calculator, knowledge_base_search, mock_weather):
    _tool.handle_tool_error = True
