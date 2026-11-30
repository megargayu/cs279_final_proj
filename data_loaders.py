import re
from abc import ABC
from pathlib import Path

from Bio.PDB import PDBParser


class DataLoader(ABC):
    def __init__(self, data_path: Path):
        self.data_path = data_path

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

    def load_starting(self, id: str, parser: PDBParser):
        """
        Load the starting structure for a refinement target id.
        """
        return parser.get_structure(id, self.starting_path(id))

    def load_experimental(self, id: str, parser: PDBParser):
        """
        Load the experimental structure for a refinement target id.
        """
        return parser.get_structure(id, self.experimental_path(id))

    def all_ids(self) -> list[str]:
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
