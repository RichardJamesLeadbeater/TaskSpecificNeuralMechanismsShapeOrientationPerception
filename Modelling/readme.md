
# Overview of files
- This directory contains the model code and data analysis for the modelling data.
- For an overview of the model architecture, please see:
  - `Modelling Flow.ipynb`
- To see how best-fitting parameters are obtained, please see:
  - Formal modelling script in `ParamFits.py`
  - Differential evolution is a global search method. It explores widely across the parameter space and is less likely to become trapped in a local minimum. Across generations, candidate parameter values are gradually refined.
  - Best-fitting estimates are calculated in 50 independent optimisation runs.
- To see how the model graphs are created in practice, please see:
  - `fitGraphs.py`

**/mytools/** 
<br>Contains custom Python code supporting various scripts

**/Modelling/components/**
<br>Contains custom Python code supporting the model

# Running the model fits
## 1. Choose the fitting settings

Open `ParamFits.py` and check the analysis settings, including:

- Whether the script is running in quick-test or full-analysis mode.
- The fitting and simulation parameters.
- The master seed.
- Whether individual-participant fits are enabled.

These settings determine the name of the directory in which the results are saved.

For example, a results directory might be named:

```text
JoV_fits/deN50_p12_i10_MS101/
```

Your directory name may be different if you change the fitting settings or master seed.

## 2. Run a quick test

To test that the fitting pipeline works, set:

```python
QUICK_RUN = True
```

Then run:

```bash
python ParamFits.py
```

Quick-run results are for checking the pipeline only. They must not be used for scientific reporting.

## 3. Run the full analysis

For the full analysis, set:

```python
QUICK_RUN = False
```

Then run:

```bash
python ParamFits.py
```

The full analysis may take a considerable amount of time.

When the script finishes, note the name of the results directory created inside:

```text
JoV_fits/
```

The directory name is generated from the fitting settings and master seed.

Existing output files may be reused. Delete or move an old results directory before running the analysis if you require a completely new set of outputs.

## 4. Set the results directory in `fitGraphs.py`

Open `fitGraphs.py` and find the `DATA_DIR` setting.

Set `DATA_DIR` to the directory created by `ParamFits.py`.

For example:

```python
DATA_DIR = Path.cwd() / "JoV_fits" / "deN50_p12_i10_MS101"
```

Replace `deN50_p12_i10_MS101` with the actual directory name produced by your analysis.

The directory used by `fitGraphs.py` must match the settings and master seed used by `ParamFits.py`.

## 5. Generate the figures

After setting `DATA_DIR`, run:

```bash
python fitGraphs.py
```

The figures will be saved in the `graphs` subdirectory of the selected results directory:

```text
JoV_fits/<results-directory>/graphs/
```