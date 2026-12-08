"""S3: strict JSON contract, independent of the locked C1 verifier."""

import json

from rlvr.verifiers import verify_integer


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Non-standard JSON constant")


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Score {"net_quantity": integer} against a canonical C0 answer.

    Require exactly this one field, no Markdown or trailing text. Outer
    whitespace is allowed. Reject duplicate (including escaped) keys,
    bool, float, strings, null, NaN/Infinity, extra keys and truncated output.
    Malformed input returns 0.0. Negative and zero quantities are valid.
    """
    if not isinstance(text, str) or type(truncated) is not bool or truncated:
        return 0.0
    if verify_integer(answer, answer) != 1.0:
        return 0.0
    try:
        obj = json.loads(
            text, object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
        if type(obj) is not dict or set(obj) != {"net_quantity"}:
            return 0.0
        value = obj["net_quantity"]
        if type(value) is not int:
            return 0.0
        return float(str(value) == answer)
    except (ValueError, TypeError, RecursionError):
        return 0.0
