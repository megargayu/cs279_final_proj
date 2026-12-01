import re
from abc import ABC
from pathlib import Path

import pyrosetta
from pyrosetta.rosetta.basic import was_init_called
from pyrosetta.rosetta.core.pose import Pose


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

    def starting_path(self, id: str) -> Path:
        """
        Find the starting structure for a refinement target id.
        """
        exact = self.data_path / "starting" / f"{id}.pdb"
        if exact.exists():
            return exact

        raise FileNotFoundError(f"No starting structure for {id} (tried {exact.name})")

    def experimental_path(self, id: str) -> Path:
        """
        Find the experimental structure for a refinement target id.
        """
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
        self._all_ids = {
            self.starting_path(f.stem).stem
            for f in (self.data_path / "starting").glob("*.pdb")
        }


class CASP14(DataLoader):
    def experimental_path(self, id: str) -> Path:
        """
        Find the experimental structure for a refinement target id.

        Multiple starting models of one target (e.g. R1040v1, R1040v2) and
        extended-refinement runs (e.g. R1029x1) share the base target's
        experimental structure (R1040.pdb, R1029.pdb), so fall back to the id
        with its v/x suffix stripped when there is no exact match.
        """
        # Some CASP14 targets have multiple starting models (e.g. R1040v1, R1040v2)
        # that map to potentially different experimental structures.
        exact = self.data_path / "experimental" / f"{id}.pdb"
        if exact.exists():
            return exact

        # Otherwise, check if the base target's experimental structure exists (e.g. R1040.pdb)
        base_id = re.sub(r"[vx]\d+$", "", id)
        base = self.data_path / "experimental" / f"{base_id}.pdb"
        if base.exists():
            return base

        raise FileNotFoundError(
            f"No experimental structure for {id} (tried {exact.name} and {base.name})"
        )
