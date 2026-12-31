"""Shared history aliases and deterministic exhaustive-subset identities."""

import re
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from math import comb
from pathlib import Path
from zipfile import ZipFile

from j2rin.common.mappings import JSONC_SUFFIX, parse_json_object

ALIAS_PATTERN = f"*aliases{JSONC_SUFFIX}"
ORDER = "alias-size-desc-lex-asc-v1"


def load_aliases(path: str | Path | tuple[Path, str]) -> dict[str, str]:
    """Load JSONC or JSON from a file or a (ZIP path, member name) pair."""
    if isinstance(path, tuple):
        archive_path, member = path
        with ZipFile(archive_path) as archive:
            data = archive.read(member)
        source = f"{archive_path}!{member}"
    else:
        source = Path(path)
        data = source.read_bytes()
    aliases = parse_json_object(data, source)
    try:
        return validate_aliases(aliases)
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error


def validate_aliases(aliases: object) -> dict[str, str]:
    """Return a nonempty mapping after checking name safety and one-to-one identity.

    Args:
        aliases: History names mapped to distinct display names.

    Raises:
        ValueError: A name is unsafe, reserved, ambiguous or collides under case folding.
    """
    if not isinstance(aliases, dict) or not aliases:
        raise ValueError("aliases must contain a nonempty history-to-name mapping")
    for key, value in aliases.items():
        if any(
            not isinstance(s, str)
            or not s
            or s.startswith("-")
            or re.search(r'[\s<>:"/\\|?*\x00-\x1f]', s)
            or s.endswith((".", " "))
            for s in (key, value)
        ):
            raise ValueError(f"Invalid history alias: {key!r}: {value!r}")
        if re.fullmatch(r"G\d+", value) or value.upper().split(".")[0] in {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10)),
        }:
            raise ValueError(f"Reserved alias: {value!r}")
    values = list(aliases.values())
    if len({s.casefold() for s in values}) != len(values):
        raise ValueError("Aliases must be unique, including on case-insensitive filesystems")
    if any(value in aliases and aliases[value] != value for value in values):
        raise ValueError("Alias values must not ambiguously name another raw history")
    return aliases


def alias_names(names: Iterable[str], aliases: dict[str, str]) -> list[str]:
    """Return a sorted selection of display names, accepting raw keys or aliases."""
    validate_aliases(aliases)
    names = list(names)
    return _resolved_names(names, aliases, set(aliases.values()))


def _resolved_names(
    names: Iterable[str], aliases: dict[str, str], valid_labels: set[str]
) -> list[str]:
    """Resolve a group using a previously validated mapping."""
    missing = set(names) - aliases.keys() - valid_labels
    if missing:
        raise ValueError(f"Missing aliases for histories: {sorted(missing)}")
    values = [aliases.get(name, name) for name in names]
    if len(values) != len(set(values)) or not values:
        raise ValueError("Histories must have distinct aliases")
    return sorted(values)


def canonical_groups(names: Iterable[str]) -> dict[str, list[str]]:
    """Enumerate all nonempty subsets by descending size, then lexicographic order.

    Args:
        names: Distinct history labels.

    Returns:
        An ordered mapping with 2**len(names) - 1 entries, starting at G1.
        Use ``normalize_groups`` to assign IDs to just a selection of subsets.
    """
    names = sorted(names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Histories must be nonempty and unique")
    subsets = (
        list(group) for size in range(len(names), 0, -1) for group in combinations(names, size)
    )
    return {f"G{i}": group for i, group in enumerate(subsets, 1)}


def _group_number(
    keys: Sequence[str], positions: Mapping[str, int], offsets: Mapping[int, int]
) -> int:
    """Rank one sorted subset without constructing all subsets of the universe.

    Larger groups precede this size class. At each position, count the subsets
    that share the current prefix but choose an earlier label. The difference
    of two binomial coefficients sums all those possible suffixes.
    """
    n = len(positions)
    rank = offsets[len(keys)] + 1
    start = 0
    for index, key in enumerate(keys):
        current = positions[key]
        remaining = len(keys) - index
        rank += comb(n - start, remaining) - comb(n - current, remaining)
        start = current + 1
    return rank


def normalize_groups(
    groups: dict[str, str | list[str]], aliases: dict[str, str]
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Assign canonical IDs to the supplied groups, including sparse selections.

    Args:
        groups: Group names mapped to lists or whitespace-separated history keys.
        aliases: One-to-one mapping from raw keys to display labels.

    Returns:
        A pair of dictionaries with ordered canonical groups and the old-to-new
        group ID mapping. The union of the selected histories defines the universe.

    Raises:
        ValueError: An input group is invalid or duplicates another membership.
    """
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Groups must contain a nonempty mapping")
    validate_aliases(aliases)
    valid_labels = set(aliases.values())
    members = {}
    for name, keys in groups.items():
        keys = keys.split() if isinstance(keys, str) else keys
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
            or not isinstance(keys, list)
            or not keys
            or not all(isinstance(key, str) for key in keys)
        ):
            raise ValueError(f"Invalid group: {name!r}")
        members[name] = _resolved_names(keys, aliases, valid_labels)
    universe = sorted({key for keys in members.values() for key in keys})
    positions = {key: i for i, key in enumerate(universe)}
    offsets = {}
    count = 0
    for size in range(len(universe), 0, -1):
        offsets[size] = count
        count += comb(len(universe), size)
    ranks = {old: _group_number(keys, positions, offsets) for old, keys in members.items()}
    mapping = {old: f"G{rank}" for old, rank in ranks.items()}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Duplicate group memberships cannot be normalized")
    return {mapping[old]: members[old] for old in sorted(ranks, key=ranks.get)}, mapping
