# panOWLrama

A small panorama stitching project for a parallel programming course. (currently on version 0)

## Build

```sh
make
```

## Run

```sh
./stitch dataset/processed/1.JPG dataset/processed/2.JPG results/panorama.png --version 0
```

Useful options:

```sh
--runs N        repeat timing runs
--debug         write debug images/data to results/debug
--dump-dir DIR  choose debug output directory
--no-csv        hide per-run CSV timing output
```

## Test

```sh
make test
./synth_check dataset/processed/medium/<pair>_A.png results/synthetic   # error vs. a known homography
```

## Project Layout

- `src/` and `include/`: stitching pipeline and shared utilities
- `dataset/`: sample/processed input images
- `results/`: generated panoramas and debug outputs
- `tools/`: helper scripts for synthetic tests and result comparison
- `docs/`: notes and planning material
