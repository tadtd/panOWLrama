# PanOWLrama: GroupXX Final Submission

CSC14120 Parallel Programming, Final Project. Two-image panorama stitching in four versions:
V0 sequential C++, V1 basic CUDA, V2 kernel-level optimization, V3 pipeline-level optimization.

**Presentation video:** https://youtu.be/BuAsuwAFyy8 (YouTube, unlisted)

**Dataset:** https://drive.google.com/drive/folders/12Kq1e6Wxq4ZPzmbf6Y3wqpbgC8syP3R_?usp=drive_link

## Contents

| Item | Description |
|---|---|
| `GroupXX_Final.ipynb` | The report (Colab notebook, all outputs saved) |
| `GroupXX_Final.pdf` | The same report exported to PDF |
| `GroupXX_Slides.pdf` | Presentation slides |
| `src.zip` | The source code, packed as the notebook expects it |
| `src/` | The same source code unpacked: `Makefile`, `README.md`, `include/`, `src/`, `third_party/`, `tests/`, `tools/compare.py`, `notebooks/PanOWLrama_Demo.ipynb` |
| `README.md` | This file |

`src/README.md` describes the program itself: hardware and software requirements, build commands,
command-line options and expected outputs.

`src/notebooks/PanOWLrama_Demo.ipynb` is the short Colab notebook used for the live demonstration
in the video: it builds the program, runs V0 and V3 on one pair and shows the panorama, the
keypoints and the matches. It is set up like the report: upload `src.zip` to `/content` and run
it on a T4 GPU runtime.

The Drive folder contains `dataset.zip` (`dataset/processed/{small,medium,large}/<pair>_{A,B}.png`
and `manifest.csv`): three standard pairs (indoor, outdoor, free choice) and one challenging pair,
each at 1280×720, 1920×1080 and 3840×2160.

## Reading the report

The notebook was submitted with all its outputs saved, so it can be read as is, without running
anything: open `GroupXX_Final.pdf`, or open the notebook in Colab (**File → Upload notebook**),
Jupyter or VS Code.

## Running the notebook on Colab

The notebook builds the program from `src.zip` (no code is written inside the notebook).

1. **Open the notebook** at https://colab.research.google.com → **File → Upload notebook** → `GroupXX_Final.ipynb`.
2. **Choose a GPU runtime:** **Runtime → Change runtime type → T4 GPU**. Every number in the
   report was measured on a Tesla T4.
3. **Upload `src.zip`** with the Files panel (folder icon on the left), at the top level of the
   panel, so the path is `/content/src.zip`.
4. **Dataset.** By default the notebook mounts Google Drive and copies `dataset.zip` from the
   Drive folder above (Colab asks for permission to access Drive). Without Drive access, download
   `dataset.zip` from the link and upload it to `/content` as well; the notebook then uses it.
5. **Run everything:** **Runtime → Run all**. The notebook then:
   1. unzips the code into `/content/src` and the dataset into `/content/src/dataset`;
   2. prints the GPU, CPU and compiler, and builds every version with `make cuda`;
   3. runs `stitch` for V0–V3 on every pair at the three resolutions (one untimed warm-up run,
      then 5 timed runs per version) and checks each version against V0 stage by stage;
   4. profiles V1–V3 (per-kernel times, Nsight Compute, Nsight Systems) and shows the comparison
      tables, charts, results gallery and failure cases.

All outputs are written to `/content/src/results/`. The last cell packs the timing CSVs and
profiles into `results_final.zip`; download it before the session ends if you want to keep them.

### If something goes wrong

- **`FileNotFoundError: upload src.zip to /content`**: the file is missing or was uploaded into a
  subfolder. Uploaded files are deleted when the runtime restarts, so upload them again after a restart.
- **`no dataset.zip or dataset/ found`**: Drive access was refused or the folder is not reachable.
  Upload `dataset.zip` to `/content` and run again.
- **`nvcc` errors or `no CUDA-capable device`**: the runtime is not a GPU runtime (step 2).

## Building without the notebook (optional)

With `g++` (C++17), GNU `make` and, for V1–V3, the CUDA Toolkit, from inside `src/`
(unzip `dataset.zip` there first):

```
make cuda                 # every version: ./stitch, ./synth_check and tests/test_cuda
./tests/test_cuda         # V1 against V0, V2 against V1, V3 against V2
./stitch dataset/processed/medium/site1_indoor_A.png dataset/processed/medium/site1_indoor_B.png out.png --version 3 --runs 10
```

Use `make` instead of `make cuda` to build V0 only (no GPU needed), and run `make clean` when
switching between the two. For a GPU other than the T4, add `CUDA_ARCH=sm_XX`.
