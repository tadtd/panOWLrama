# PanOWLrama: GroupXX Midterm Submission

CSC14120 Parallel Programming, Final Project. Midterm: proposal and sequential version (V0).

## Contents

| Item | Description |
|---|---|
| `GroupXX_Midterm.ipynb` | The report (Colab notebook, all outputs saved) |
| `src/` | Source code: `Makefile`, `include/`, `src/`, `third_party/`, `tests/` |
| `README.md` | This file |

**Dataset:** https://drive.google.com/drive/folders/12Kq1e6Wxq4ZPzmbf6Y3wqpbgC8syP3R_?usp=drive_link

The Drive folder contains `dataset.zip` (about 100 MB: `dataset/processed/{small,medium,large}/<pair>_{A,B}.png` and `manifest.csv`), which is the file the notebook needs, and a `dataset/` folder.

## Reading the report

The notebook was submitted with all its outputs saved, so it can be read as is, without running anything: open it in Colab (**File → Upload notebook**), in Jupyter, or in VS Code.

## Running the notebook on Colab

The notebook builds the program from the submitted `src/` folder (no code is written inside the notebook), so it needs two zip files in the Colab session.

1. **Prepare `src.zip`.** Compress the `src/` folder of this submission, so that the zip has one top-level folder `src/` with the `Makefile` inside it.
2. **Download `dataset.zip`** from the dataset link above. Do not unzip it.
3. **Open the notebook** at https://colab.research.google.com → **File → Upload notebook** → `GroupXX_Midterm.ipynb`.
4. **Choose a CPU runtime.** V0 is single-threaded C++ and does not need a GPU: **Runtime → Change runtime type → CPU**.
5. **Upload both zips** with the Files panel (folder icon on the left). Drop them at the top level of the panel, which is `/content`, so the paths are `/content/src.zip` and `/content/dataset.zip`.
6. **Run everything:** **Runtime → Run all**. The notebook then:
   1. unzips the code into `/content/src` and the dataset into `/content/src/dataset`;
   2. prints the CPU and compiler, builds `stitch` and `synth_check` with `make`, and runs the unit tests with `make test`;
   3. runs the synthetic correctness check (section 7.1);
   4. runs `stitch` on every pair at the three resolutions (1 warm-up run + 5 timed runs each), then shows the panoramas, timing tables, profile and Amdahl estimate.

   On a standard Colab CPU runtime the whole notebook takes a few minutes, most of it in the benchmark cell of section 7.2.

All outputs are written to `/content/src/results/v0/`: panoramas in `<size>/<pair>.png`, timings in `times.csv`, and debug overlays and dumps in `debug/<pair>_<size>/`.

### If something goes wrong

- **`FileNotFoundError: /content/src.zip`** (or `dataset.zip`): the file is missing or was uploaded into a subfolder. Uploaded files are also deleted when the runtime restarts, so upload them again after a restart.
- **`make: *** No targets specified and no makefile found`**: `src.zip` does not have `src/` as its top-level folder. Zip the `src` folder itself, not its contents.

## Building without the notebook (optional)

With `g++` (C++17) and `make`, from inside `src/`:

```
make                 # builds stitch and synth_check
make test            # unit tests of the shared helpers
./stitch dataset/processed/medium/site1_indoor_A.png dataset/processed/medium/site1_indoor_B.png out.png --version 0 --runs 5
```

The `dataset/` folder from `dataset.zip` must be unzipped inside `src/` for the paths above to work.
