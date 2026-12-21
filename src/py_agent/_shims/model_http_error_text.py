"""SHIM(pydantic-ai-slim): Read a provider HTTP error back out of a failed run's message text.

A failed run reaches interfaces as the text of `ModelHTTPError`, which Pydantic AI formats as
`status_code: <n>, model_name: <name>, body: <repr of the body>`. Neither that text nor a
structured form an interface could receive instead is documented, so the status and body are
parsed back out of it.

Remove when: review-by: 2027-06-01
"""

import ast
import re

_HTTP_ERROR = re.compile(
    r"status_code: (?P<status>\d+), model_name: [^,]+, body: (?P<body>\{.*\})$"
)


def parse_model_http_error(message: str) -> tuple[str, object] | None:
    """Return the HTTP status and decoded body of a provider error message, if it is one."""
    match = _HTTP_ERROR.search(message.strip())
    if match is None:
        return None
    try:
        body = ast.literal_eval(match["body"])
    except ValueError, SyntaxError:
        return None
    return match["status"], body
