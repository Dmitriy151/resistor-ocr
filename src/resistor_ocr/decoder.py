"""Conservative marking decoder adapted from the owner's PCB experiment."""

import re
from decimal import Decimal


def normalize(code: str) -> str:
    """Normalize outer whitespace and case, never substitute characters."""
    return code.strip().upper()


def decode(code: str) -> dict:
    """Interpret a supported marking, without claiming measured resistance."""
    text = normalize(code)
    value = None
    scheme = None
    if re.fullmatch(r"0{1,4}", text):
        value, scheme = Decimal(0), "zero"
    elif re.fullmatch(r"[1-9][0-9]{2,3}", text):
        value = Decimal(text[:-1]) * Decimal(10) ** int(text[-1])
        scheme = f"{len(text)}-digit"
    elif (
        2 <= len(text) <= 4
        and re.fullmatch(r"[0-9]*R[0-9]*", text)
        and any(c.isdigit() for c in text)
    ):
        value, scheme = Decimal(text.replace("R", ".")), "R-decimal"
    return {
        "code": text,
        "scheme": scheme,
        "ohms": format(value, "f") if value is not None else None,
        "status": "decoded" if value is not None else "unsupported",
    }
