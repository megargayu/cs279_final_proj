"""
Download CASP refinement starting models and experimental structures.

Each round is saved as `data/casp<NN>/starting/<id>.pdb` and
`data/casp<NN>/experimental/<id>.pdb`, the layout `data_loaders.DataLoader` reads.
The loaders call `ensure_downloaded` themselves, so a fresh clone needs no manual step.
To (re)download by hand:

    uv run python casp_download.py           # every round
    uv run python casp_download.py 13 12     # only these rounds
"""

import io
import re
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen

BASE_URL = "https://predictioncenter.org/download_area/"
DATA_ROOT = Path(__file__).parent / "data"
PDB_FILE = r".+\.pdb(\.txt)?"
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


@dataclass
class Source:
    """
    Where to fetch one round's structures of one kind.

    `url` is a single file, a tarball, or a directory listing (ending in "/").
    For a listing, `files` selects the entries to fetch. Inside a tarball,
    `members` selects the entries to keep. `rename` maps a downloaded id to
    the id it is saved under.
    """

    url: str
    files: str = PDB_FILE
    members: str = PDB_FILE
    rename: dict[str, str] = field(default_factory=dict)


# Refinement was a CASP category from CASP8 to CASP14 only. CASP10 has no
# file of starting models, so it is not included.
ROUNDS: dict[int, dict[str, list[Source]]] = {
    14: {
        "starting": [
            # R19xx are SARS-CoV-2 targets with no released experimental structure.
            Source(BASE_URL + "CASP14/extra_experiments/", files=r"R1[0-8]\d\d.*\.pdb\.txt"),
        ],
        "experimental": [
            Source(BASE_URL + "CASP14/targets/_4invitees/casp14.targ.refi.4invitees.tgz"),
            # R1027 is missing from the refinement tarball; it is regular target T1027.
            Source(
                BASE_URL + "CASP14/targets/casp14.targets.T.public_11.29.2020.tar.gz",
                members=r"T1027\.pdb",
                rename={"T1027": "R1027"},
            ),
        ],
    },
    13: {
        "starting": [Source(BASE_URL + "CASP13/extra_experiments/R.all.tar.gz")],
        "experimental": [
            Source(BASE_URL + "CASP13/targets/_4invitees/casp13.targets.R.4invitees.tar.gz")
        ],
    },
    12: {
        "starting": [Source(BASE_URL + "CASP12/targets/casp12.TR_startmodels.tgz")],
        "experimental": [Source(BASE_URL + "CASP12/targets/casp12.targets_TR.tgz")],
    },
    11: {
        "starting": [
            Source(BASE_URL + "CASP11/extra_experiments/", files=r"TR\d+\.tar\.gz")
        ],
        "experimental": [Source(BASE_URL + "CASP11/targets/casp11.targets_refine.tgz")],
    },
}
KINDS = ("starting", "experimental")


def base_target(id: str) -> str:
    """
    The target a starting model belongs to. Alternate (R1040v1) and extended
    (R1029x1) starting models share the base target's experimental structure.
    """
    return re.sub(r"[vx]\d+$", "", id)


def round_path(round: int) -> Path:
    return DATA_ROOT / f"casp{round}"


def _fetch(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        return response.read()


def _listing(url: str, pattern: str) -> list[str]:
    """URLs of the entries in an Apache directory listing whose names match `pattern`."""
    html = _fetch(url).decode("utf-8", errors="replace")
    names = sorted(set(re.findall(r'href="([^"?/][^"]*)"', html)))
    return [urljoin(url, name) for name in names if re.fullmatch(pattern, name)]


def _structure_id(name: str) -> str:
    return re.sub(r"\.pdb(\.txt)?$", "", Path(name).name)


def _structures(source: Source) -> dict[str, bytes]:
    """id -> PDB text for every structure `source` provides."""
    urls = _listing(source.url, source.files) if source.url.endswith("/") else [source.url]
    found = {}
    for url in urls:
        data = _fetch(url)
        if re.search(r"\.(tar\.gz|tgz)$", url):
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
                # Later members win: some tarballs list an updated copy of a file twice.
                # Hard links (CASP14's R1053v2 -> R1053v1) read as their target's data.
                for member in tar.getmembers():
                    name = Path(member.name).name
                    is_file = member.isfile() or member.islnk()
                    if is_file and re.fullmatch(source.members, name):
                        found[_structure_id(name)] = tar.extractfile(member).read()
        else:
            found[_structure_id(url)] = data
    return {source.rename.get(id, id): text for id, text in found.items()}


def download(round: int, data_path: Path | None = None, overwrite: bool = False) -> None:
    """Download one round's starting and experimental structures."""
    data_path = data_path or round_path(round)
    # Fetch everything before writing, so an interrupted download can't leave
    # one folder filled and the other empty (which `is_downloaded` would accept).
    fetched = {}
    for kind in KINDS:
        print(f"Fetching CASP{round} {kind} structures...", flush=True)
        fetched[kind] = {}
        for source in ROUNDS[round][kind]:
            fetched[kind].update(_structures(source))

    ids = {}
    for kind, structures in fetched.items():
        print(f"CASP{round} {kind}:", end=" ", flush=True)
        folder = data_path / kind
        folder.mkdir(parents=True, exist_ok=True)
        written = 0
        for id, text in sorted(structures.items()):
            if not SAFE_ID.fullmatch(id):
                raise ValueError(f"Unexpected structure name {id!r} in CASP{round} {kind}")
            path = folder / f"{id}.pdb"
            if overwrite or not path.exists():
                path.write_bytes(text)
                written += 1
        ids[kind] = set(structures)
        print(f"{len(structures)} structures ({written} new)")

    unmatched = sorted(
        id
        for id in ids["starting"]
        if id not in ids["experimental"] and base_target(id) not in ids["experimental"]
    )
    if unmatched:
        print(f"  starting models with no experimental structure: {', '.join(unmatched)}")


def is_downloaded(data_path: Path) -> bool:
    return all(any((data_path / kind).glob("*.pdb")) for kind in KINDS)


def ensure_downloaded(round: int, data_path: Path | None = None) -> None:
    """Download a round unless its starting and experimental folders already hold structures."""
    data_path = data_path or round_path(round)
    if not is_downloaded(data_path):
        print(f"No CASP{round} data in {data_path}; downloading from {BASE_URL}")
        download(round, data_path)


if __name__ == "__main__":
    for round in [int(arg) for arg in sys.argv[1:]] or sorted(ROUNDS, reverse=True):
        download(round)
