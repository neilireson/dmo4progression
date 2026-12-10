"""
Generate stable hashes for Python data objects.
Originally from: https://death.andgravity.com/stable-hashing (No licence)

The hashes should be stable across interpreter implementations and versions.

Supports dataclass instances, datetimes, and JSON-serializable objects.

Empty dataclass fields are ignored, to allow adding new fields without
the hash changing. Empty means one of: None, '', (), [], or {}.

The dataclass type is ignored: two instances of different types
will have the same hash if they have the same attribute/value pairs.

"""
import dataclasses
import datetime
import hashlib
import json
from collections.abc import Collection
from typing import Any
from typing import Dict

# The class can include the following variable defining a list of excluded variables:
# e.g. _hash_exclude_ = ('id', 'name')
_EXCLUDE = '_hash_exclude_'


def get_hash(thing: object) -> bytes:
    return hashlib.blake2s(json_dumps(thing).encode('utf-8')).digest()


def json_dumps(thing: object) -> str:
    return json.dumps(
        thing,
        default=json_default,
        # force formatting-related options to known values
        ensure_ascii=False,
        sort_keys=True,
        indent=4,
        separators=(',', ':'),
    )


def json_default(thing: object) -> Any:
    try:
        return dataclass_dict(thing)
    except TypeError:
        pass
    if isinstance(thing, datetime.datetime):
        return thing.isoformat(timespec='microseconds')
    raise TypeError(f"Object of type {type(thing).__name__} is not JSON serializable")


def dataclass_dict(thing: object) -> Dict[str, Any]:
    # we could have used dataclasses.asdict()
    # with a dict_factory that drops empty values,
    # but asdict() is recursive and we need to intercept and check
    # the _hash_exclude_ of nested dataclasses;
    # this way, json.dumps() does the recursion instead of asdict()

    # raises TypeError for non-dataclasses
    fields = dataclasses.fields(thing)
    # ... but doesn't for dataclass *types*
    if isinstance(thing, type):
        raise TypeError("got type, expected instance")

    exclude = getattr(thing, _EXCLUDE, ())

    rv = {}
    for field in fields:
        if field.name in exclude:
            continue

        value = getattr(thing, field.name)
        if value is None or not value and isinstance(value, Collection):
            continue

        rv[field.name] = value

    return rv
