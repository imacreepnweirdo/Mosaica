# Working on mosaica

mosaica is becoming a family photo mosaic gift product. `README.md` explains the design and
`docs/results.md` holds the measurements.

## Standing rules

- **One pipeline with swappable parts.** No parallel scripts per feature. Color matching is the
  default and must work without torch installed. ResNet stays as an optional experiment.
- **One small commit per step, each with tests.** Output must not depend on `--batch-size`.
- **Measure before and after, and look at the output images yourself.** Report results that go
  against the plan.
- **Never print or commit `.env`.** Never commit downloaded photos or customer photos.
- **Explain each change briefly:** what, why and the tradeoff. The owner knows Python at CS50P
  level, so keep the code easy to read.

## Running things

- This folder is itself the Python package, so run commands from the folder above it (`D:\`),
  with the existing virtual environment:

      D:\mosaica\.venv\Scripts\python.exe -m mosaica.tests.test_batching

- The computer has Windows, 2 CPU cores, little memory and no GPU. Run at most two heavy
  commands at once, and do not load many full-size photos into memory together.
- There is no pytest. Each file in `tests/` runs on its own; the README lists them.
- `examples/photos/`, `examples/test_photos/`, `results/` and `cache/` are ignored by git.
- Downloaded photos are for testing and demos only, never for training a model.
