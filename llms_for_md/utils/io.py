import dataclasses
import json
from datetime import datetime
from typing import Any, Callable


def to_json(obj) -> str:
    """Convert object to a JSON string representation.

    Returns
    -------
    str
        The JSON string representation of the object.

    Raises
    ------
    IOError
        If the JSON serialization fails.
    """
    dict_repr = dataclasses.asdict(obj) if dataclasses.is_dataclass(obj) else obj
    return json.dumps(
        dict_repr,
        default=lambda o: o.isoformat() if hasattr(o, "isoformat") else o,
        ensure_ascii=False,
        indent=2,
    )


def from_json(constructor: Callable, json_str: str) -> Any:
    """Create an object from a JSON string representation.

    Parameters
    ----------
    constructor : Callable
        The constructor function to use to create the object.
    json_str : str
        The JSON string representation of an object.

    Returns
    -------
    Any
        The object created from the JSON string.

    Raises
    ------
    json.JSONDecodeError
        If the JSON string is invalid.
    """
    data = json.loads(json_str)
    # Convert any ISO formatted date strings back to datetime objects
    for field_name, value in data.items():
        if isinstance(value, str):
            try:
                data[field_name] = datetime.fromisoformat(value)
            except ValueError:
                pass  # Not a valid datetime string, leave as is
    return constructor(**data)
