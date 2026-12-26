# Eval data: SimJEB bracket 148

The code tasks of the evaluation work on a small Python project (`eval/base_project/`) that reads one real engineering part: a jet engine bracket with a tetrahedral mesh and linear-static finite element results. The data is downloaded, never committed (`eval/data/` is ignored by git).

## What it is

- Dataset: SimJEB, Simulated Jet Engine Bracket Dataset, sample files. Harvard Dataverse, DOI [10.7910/DVN/XFUWJG](https://doi.org/10.7910/DVN/XFUWJG), dataset version 4.0.
- File: `SimJEB_sample_files.zip`, datafile id 4640735, 31,361,550 bytes.
  - MD5 `55b4884120b50e7672f98f8da4b8799e` (as listed by Dataverse)
  - SHA-256 `ce91d436cc29f6c1e51aa7ee7ec6174d054f7d8370006ad15eae97da37c1c62f` (pinned in `fetch_data.py`)
- Used from the zip (bracket 148 only):
  - `148.vtk`, 18,467,111 bytes, SHA-256 `8d7248f1fba2656b59602587ce635b761e9ff80aade658e373c98fe5abc3e707`. Legacy VTK unstructured grid, 129,260 nodes, 640,197 cells, all tetrahedra, no data arrays.
  - `148field.csv`, 40,632,083 bytes, SHA-256 `271ae2a5b94d8eb266951c13b2d557097f64973a323f79cf6356ba9229f67071`. One row per node, in the same order as the nodes of the mesh. Columns: `id` (1-based), `surf`, `x`, `y`, `z`, then for each load case `ver`, `hor`, `dia`, `tor`: `<case>_xdisp`, `<case>_ydisp`, `<case>_zdisp`, `<case>_magdisp`, `<case>_stress`.
- Not used: the other files of the zip (`.fem`, `.obj`, the README) and the STEP file.

## Fetch

```
uv run --no-project --python 3.12 python eval/fetch_data.py
```

The script downloads the zip, checks size and SHA-256, and extracts only the two files above into `eval/data/`. A hash mismatch writes nothing. `--from-zip PATH` uses a local copy of the zip. The base project reads `eval/data/` by default; the environment variable `BRACKET_DATA_DIR` points it elsewhere.

## Units and meaning

- Length in mm, displacement in mm, stress in MPa. The dataset README labels stress "GPa (N/mm^2)", which contradicts itself; the paper says MPa and the values fit MPa.
- `surf` is 0 for interior nodes and non-zero for nodes on the outer surface (values 1, 2 and 3; 50,994 surface nodes). The meaning of 2 and 3 is not documented.
- The results are linear-static. Peak stress values (up to 1719 MPa for the `ver` case) are local peaks at single nodes and are not a strength statement.

## Licence

The dataset README gives the Open Data Commons Attribution License for the database, and says the CAD files come from the GrabCAD "GE jet engine bracket challenge" and are licensed for non-commercial use by GrabCAD. The Dataverse page metadata says CC0 1.0. The two statements disagree. This project follows the stricter one: it does not redistribute the data (every user downloads it from Dataverse) and it does not use the STEP file.

## Citation

E. Whalen, A. Beyene and C. Mueller, "SimJEB: Simulated Jet Engine Bracket Dataset", Harvard Dataverse, version 4.0, https://doi.org/10.7910/DVN/XFUWJG. The dataset README also asks to cite the paper: arXiv:2105.03534.
