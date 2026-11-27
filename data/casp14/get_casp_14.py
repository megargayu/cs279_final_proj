from pathlib import Path
from urllib.request import urlopen

all_refinements = [
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1027.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1027x1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1029.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1029x1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1030-D2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1031.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1033.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1034.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1034x1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1035.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1038-D2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1039.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1040v1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1040v2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1041v1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1041v2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1042v1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1042v2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1043v1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1043v2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1045s2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1049.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1052-D2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1053v1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1053v2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1055.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1055x1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1056.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1056x1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1057.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1061-D3.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1065s1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1065s2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1067v1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1067v2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1067x1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1068.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1068x1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1074v1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1074v2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1074x2.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1078.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1082.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1085-D1.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1090.pdb.txt",
  "https://predictioncenter.org/download_area/CASP14/extra_experiments/R1091-D2.pdb.txt",
]

for refinement_url in all_refinements:
    pdb_id = refinement_url.split("/")[-1].split(".")[0]
    print(f"Loading {pdb_id} from CASP 14...", end=" ")

    # Download the PDB file from the CASP 14 website.
    with urlopen(refinement_url, timeout=30) as response:
        pdb_text = response.read().decode("utf-8")

    # Save the PDB file to the data/casp14 directory.
    with open(Path(__file__).parent / f"{pdb_id}.pdb", "w") as f:
        f.write(pdb_text)

    print(f"done ({len(pdb_text.splitlines())} lines)")
