import random

from sqlmodel import Session, select

from app.models.entities import DatasetRecord, DatasetVersion


def assign_leakage_free_splits(
    session: Session,
    *,
    dataset_version: DatasetVersion,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> dict[str, int]:
    """Assign train/validation/test partitions grouped by subject_group_key to prevent leakage."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 0.01:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    records = session.exec(
        select(DatasetRecord).where(
            DatasetRecord.dataset_version_id == dataset_version.id,
            DatasetRecord.annotation_status != "rejected",
        )
    ).all()
    if not records:
        raise ValueError("No eligible records found for splitting.")

    groups: dict[str, list[DatasetRecord]] = {}
    for record in records:
        groups.setdefault(record.subject_group_key, []).append(record)

    group_keys = sorted(groups.keys())
    rng = random.Random(random_seed)
    rng.shuffle(group_keys)

    total = len(group_keys)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    counts = {"train": 0, "validation": 0, "test": 0}
    seen_hashes_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}

    for idx, key in enumerate(group_keys):
        if idx < train_end:
            partition = "train"
        elif idx < val_end:
            partition = "validation"
        else:
            partition = "test"

        for rec in groups[key]:
            rec.split_partition = partition
            seen_hashes_by_split[partition].add(rec.content_hash)
            counts[partition] += 1
            session.add(rec)

    # Cross-partition exact-hash leakage check
    leakage_overlap = (
        (seen_hashes_by_split["train"] & seen_hashes_by_split["test"])
        | (seen_hashes_by_split["train"] & seen_hashes_by_split["validation"])
        | (seen_hashes_by_split["validation"] & seen_hashes_by_split["test"])
    )
    if leakage_overlap:
        session.rollback()
        raise ValueError("Cross-partition content_hash leakage detected; split aborted.")

    dataset_version.split_methodology = "grouped_by_subject_group_key"
    dataset_version.split_seed = random_seed
    session.add(dataset_version)
    session.commit()
    return counts
