import hashlib
import json
from typing import Any


def get_params_with_prefix(params: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Get parameters from a dictionary that start with a given prefix.

    Parameters
    ----------
    params : dict[str, Any]
        The dictionary of parameters to filter.
    prefix : str
        The prefix to filter parameters by.

    Returns
    -------
    dict[str, Any]
        Dictionary with filtered parameters where the prefix has been removed
        from each key. For example, if prefix="book" and params contains
        {"book_max_reviews": 5, "user_max_reviews": 10}, the returned dictionary
        will contain {"max_reviews": 5}.
    """
    # Will try to match the longest prefix first
    sorted_prefixes = [f"{prefix}_", prefix]

    # Filter parameters by prefix and remove the prefix
    filtered_params = {}
    for key, value in params.items():
        for pfx in sorted_prefixes:
            if key.startswith(pfx):
                filtered_params[key[len(pfx):]] = value
                break
    return filtered_params


def hash_dict(d: dict, length: int = 8) -> str:
    """Hashes a dictionary using SHAKE-256 and returns the hexdigest.

    Parameters
    ----------
    d : dict
        The dictionary to hash.
    """
    d_enc = json.dumps(d, sort_keys=True).encode()
    return hashlib.shake_256(d_enc).hexdigest(length // 2)
