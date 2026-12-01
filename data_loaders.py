import warnings
from abc import ABC
from pathlib import Path

import pyrosetta
from pyrosetta.rosetta.basic import was_init_called
from pyrosetta.rosetta.core.pose import Pose

from casp_download import base_target, ensure_downloaded, round_path


class DataLoader(ABC):
    def __init__(self, data_path: Path):
        self.data_path = data_path

    def _init_rosetta(self):
        """Initialize PyRosetta once, ignoring ligands/waters it can't parameterize."""
        if not was_init_called():
            pyrosetta.init("-ignore_unrecognized_res -ignore_waters -mute all")

    def _load_pose(self, path: Path) -> Pose:
        """
        Load a PDB file into a PyRosetta pose.

        Reads the file in Python because Rosetta can't open paths containing spaces.
        """
        self._init_rosetta()
        return pyrosetta.io.pose_from_pdbstring(path.read_text())

    def _ensure_data(self):
        """Hook for subclasses that can fetch missing data. Called before any file lookup."""

    def starting_path(self, id: str) -> Path:
        """
        Find the starting structure for a refinement target id.
        """
        self._ensure_data()
        exact = self.data_path / "starting" / f"{id}.pdb"
        if exact.exists():
            return exact

        raise FileNotFoundError(f"No starting structure for {id} (tried {exact.name})")

    def experimental_path(self, id: str) -> Path:
        """
        Find the experimental structure for a refinement target id.
        """
        self._ensure_data()
        exact = self.data_path / "experimental" / f"{id}.pdb"
        if exact.exists():
            return exact
        raise FileNotFoundError(
            f"No experimental structure for {id} (tried {exact.name})"
        )

    def load_starting(self, id: str):
        """
        Load the starting structure for a refinement target id.
        """
        return self._load_pose(self.starting_path(id))

    def load_experimental(self, id: str):
        """
        Load the experimental structure for a refinement target id.
        """
        return self._load_pose(self.experimental_path(id))

    def all_ids(self) -> set[str]:
        """
        List all refinement target ids for which we have starting and experimental structures.
        """
        if hasattr(self, "_all_ids"):
            return self._all_ids

        self._compute_all_ids()
        return self._all_ids

    def _compute_all_ids(self):
        self._ensure_data()
        self._all_ids, missing = set(), []
        for f in sorted((self.data_path / "starting").glob("*.pdb")):
            try:
                self.experimental_path(f.stem)
            except FileNotFoundError:
                missing.append(f.stem)
                continue
            self._all_ids.add(f.stem)
        if missing:
            warnings.warn(
                f"Skipping {len(missing)} starting models in {self.data_path} "
                f"with no experimental structure: {', '.join(missing)}",
                stacklevel=3,
            )


class CASPRefinement(DataLoader):
    """
    Refinement targets from one CASP round, downloaded on first use if missing
    (see `casp_download.py`).
    """

    def __init__(self, round: int, data_path: Path | None = None):
        super().__init__(data_path or round_path(round))
        self.round = round
        self._data_checked = False

    def _ensure_data(self):
        if not self._data_checked:
            ensure_downloaded(self.round, self.data_path)
            self._data_checked = True

    def experimental_path(self, id: str) -> Path:
        """
        Find the experimental structure for a refinement target id.

        Multiple starting models of one target (e.g. R1040v1, R1040v2) and
        extended-refinement runs (e.g. R1029x1) share the base target's
        experimental structure (R1040.pdb, R1029.pdb), so fall back to the id
        with its v/x suffix stripped when there is no exact match.
        """
        self._ensure_data()
        # Some CASP14 targets have multiple starting models (e.g. R1053v1, R1053v2)
        # with their own experimental file.
        exact = self.data_path / "experimental" / f"{id}.pdb"
        if exact.exists():
            return exact

        # Otherwise, check if the base target's experimental structure exists (e.g. R1040.pdb)
        base = self.data_path / "experimental" / f"{base_target(id)}.pdb"
        if base.exists():
            return base

        raise FileNotFoundError(
            f"No experimental structure for {id} (tried {exact.name} and {base.name})"
        )


class CASP11(CASPRefinement):
    def __init__(self, data_path: Path | None = None):
        super().__init__(11, data_path)


class CASP12(CASPRefinement):
    def __init__(self, data_path: Path | None = None):
        super().__init__(12, data_path)


class CASP13(CASPRefinement):
    def __init__(self, data_path: Path | None = None):
        super().__init__(13, data_path)


class CASP14(CASPRefinement):
    def __init__(self, data_path: Path | None = None):
        super().__init__(14, data_path)


ALL_CASP = [CASP11, CASP12, CASP13, CASP14]
