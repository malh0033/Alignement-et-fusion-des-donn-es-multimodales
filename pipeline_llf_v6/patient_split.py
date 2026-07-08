"""
patient_split.py

Découpage reproductible des participants en train / validation / test.

Point méthodologique important
------------------------------
Le split se fait au niveau participant, jamais au niveau ligne/jour/fenêtre.
Cela évite d'avoir le même participant en train et en test, ce qui donnerait
une évaluation trop optimiste.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PatientSplit:
    train_ids: list[str]
    val_ids: list[str]
    test_ids: list[str]

    def describe(self) -> str:
        return (
            f"train={len(self.train_ids)} participant(s), "
            f"val={len(self.val_ids)} participant(s), "
            f"test={len(self.test_ids)} participant(s)"
        )

    def split_of(self, participant_id: str | int) -> str:
        pid = str(participant_id)
        if pid in self.train_ids:
            return "train"
        if pid in self.val_ids:
            return "val"
        if pid in self.test_ids:
            return "test"
        raise ValueError(f"participant={pid} absent du split.")


def split_patient_ids(
    patient_ids: list[str] | list[int],
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> PatientSplit:
    """
    Découpe une liste de participants en train/val/test.

    Les ratios sont arrondis au plus proche, avec garde-fou pour conserver
    au moins un participant en train.
    """
    if not 0.0 <= val_ratio < 1.0 or not 0.0 <= test_ratio < 1.0:
        raise ValueError("val_ratio et test_ratio doivent être dans [0, 1).")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio doit être strictement < 1.0.")

    ids = sorted({str(p) for p in patient_ids})
    if not ids:
        raise ValueError("Aucun participant à découper.")

    if val_ratio == 0.0 and test_ratio == 0.0:
        return PatientSplit(train_ids=ids, val_ids=[], test_ids=[])

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(ids).tolist()

    n = len(shuffled)
    n_test = int(round(n * test_ratio))
    n_val = int(round(n * val_ratio))

    # Garde-fous petites cohortes.
    n_test = min(n_test, max(n - 1, 0))
    n_val = min(n_val, max(n - n_test - 1, 0))

    test_ids = shuffled[:n_test]
    val_ids = shuffled[n_test:n_test + n_val]
    train_ids = shuffled[n_test + n_val:]

    if len(train_ids) == 0:
        raise ValueError(
            "Le split donne 0 participant d'entraînement. "
            "Réduisez val_ratio/test_ratio ou fournissez plus de participants."
        )

    return PatientSplit(train_ids=train_ids, val_ids=val_ids, test_ids=test_ids)


if __name__ == "__main__":
    ids = [str(i) for i in range(1, 19)]
    split = split_patient_ids(ids, val_ratio=0.2, test_ratio=0.2, seed=42)
    print(split.describe())
    print("train:", split.train_ids)
    print("val  :", split.val_ids)
    print("test :", split.test_ids)
