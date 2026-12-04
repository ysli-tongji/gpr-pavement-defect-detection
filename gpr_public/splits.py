import random
from collections import defaultdict

from .data import valid_id


def _sections(section_by_id):
    grouped = defaultdict(list)
    for sample_id, section in sorted(section_by_id.items()):
        if not valid_id(sample_id) or not isinstance(section, str) or not section.strip():
            raise ValueError("Each sample requires a valid ID and a road section")
        grouped[section.strip()].append(sample_id)
    return list(grouped.values())


def split_by_section(section_by_id, seed=42):
    """Allocate whole road sections to approximate a 70/15/15 sample split."""
    groups = _sections(section_by_id)
    ratios = {"train": .70, "val": .15, "test": .15}
    if len(groups) < len(ratios):
        raise ValueError("At least three independent road sections are required")

    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    splits = {name: [] for name in ratios}
    for index, group in enumerate(groups):
        empty = [name for name, ids in splits.items() if not ids]
        candidates = empty if len(groups) - index == len(empty) else splits
        name = min(candidates, key=lambda key: len(splits[key]) / ratios[key])
        splits[name].extend(group)
    return {name: sorted(ids) for name, ids in splits.items()}


def validate_splits(splits, section_by_id):
    """Reject missing, repeated, unknown, or cross-split samples and sections."""
    names = {"train", "val", "test"}
    if set(splits) != names or any(not ids for ids in splits.values()):
        raise ValueError("Expected nonempty train, val and test splits")
    owner = {}
    for name, ids in splits.items():
        for sample_id in ids:
            if sample_id in owner:
                raise ValueError("Sample IDs must occur exactly once across all splits")
            owner[sample_id] = name
    if owner.keys() != section_by_id.keys():
        raise ValueError("Split IDs do not match the road section metadata")
    for group in _sections(section_by_id):
        if len({owner[sample_id] for sample_id in group}) != 1:
            raise ValueError("A road section occurs in multiple splits")


def training_subsets(train_ids, strata_by_id, seed=42):
    """Return nested 25%, 50%, 75% and 100% subsets of the training IDs.

    Strata are hashable keys, typically road type and defect category.
    """
    ids = list(train_ids)
    if not ids or len(set(ids)) != len(ids) or any(not valid_id(sid) for sid in ids):
        raise ValueError("Expected unique, nonempty training IDs")
    if not set(ids).issubset(strata_by_id):
        raise ValueError("Missing stratum for a training sample")

    rng = random.Random(seed)
    groups = defaultdict(list)
    for sample_id in sorted(ids):
        groups[strata_by_id[sample_id]].append(sample_id)
    ranked = []
    for members in groups.values():
        rng.shuffle(members)
        for index, sample_id in enumerate(members):
            ranked.append(((index + .5) / len(members), rng.random(), sample_id))
    order = [sample_id for _, _, sample_id in sorted(ranked)]
    return {percent: order[:(len(order) * percent + 99) // 100]
            for percent in (25, 50, 75, 100)}
