"""Shared redaction for credentials in strings and structured values."""

import os
import re
from typing import Any


_SECRET_KEY_PATTERN = re.compile(
    r"(?i)(api[_-]?key|token|password|secret|authorization|credential|"
    r"private[_-]?key|cookie)"
)
_SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"""(?i)((?:\b|[_-])(?:api[_-]?key|access[_-]?token|refresh[_-]?token|"""
    r"""token|password|secret|authorization|credential|private[_-]?key|cookie))"""
    r"""(\s*[:=]\s*)"""
    r"""(?:"[^"\r\n]*"|'[^'\r\n]*'|(?:bearer\s+)?[^\s,;]+)"""
)
_TOKEN_PATTERN = re.compile(
    r"(?i)\b(?:gsk_|sk-|sk_|xox[baprs]-|gh[pousr]_|github_pat_|AIza)"
    r"[A-Za-z0-9_-]{16,}\b"
    r"|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r"|\bBearer\s+[A-Za-z0-9._~+/-]+=*"
)


def redact_sensitive_data(
    value: Any, *, key: str = "", secrets: set[str] | None = None
) -> Any:
    """Recursively redact common credential fields and secret string formats."""
    if _SECRET_KEY_PATTERN.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {
            str(child_key): redact_sensitive_data(child_value, key=str(child_key), secrets=secrets)
            for child_key, child_value in value.items()
        }
    if isinstance(value, list):
        return [redact_sensitive_data(item, secrets=secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_sensitive_data(item, secrets=secrets) for item in value)
    if isinstance(value, str):
        for secret in secrets or ():
            value = value.replace(secret, "[REDACTED]")
        redacted = _SECRET_ASSIGNMENT_PATTERN.sub(r"\1\2[REDACTED]", value)
        return _TOKEN_PATTERN.sub("[REDACTED]", redacted)
    return value


def redact_configured_secrets(value: Any) -> Any:
    """Apply shared sanitization and remove configured secret literals."""
    # Configuration already loaded dotenv at startup. Never reopen it per field.
    secrets = {
        secret
        for name, secret in os.environ.items()
        if secret and name not in {"AGENTSENTINEL_MAX_TOKENS", "AGENTSENTINEL_MAX_OUTPUT_TOKENS"} and any(
            marker in name.casefold()
            for marker in ("key", "secret", "token", "password", "credential")
        )
    }
    return redact_sensitive_data(value, secrets=secrets)
