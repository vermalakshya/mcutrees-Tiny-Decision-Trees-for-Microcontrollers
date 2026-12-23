# mcutrees

Train tree models on raw sensor recordings and write C for any microcontroller. The report measures them for the TI AM13E230x (Cortex-M33)
unless another device is chosen.
Tasks: classification (which class?), regression (which number?) and forecasting (the next values of a signal?). Algorithms for
all of them: `decision_tree`, `random_forest`, `gradient_boosting`.

```
python run.py experiments/generic_timeseries_classification.yaml
python run.py experiments/generic_timeseries_regression.yaml
python run.py experiments/generic_timeseries_forecasting.yaml
```

Each command splits the data, tunes the parameters, fits the best model, scores the test split once, and writes the
model, a test vector and a test report to `out/<experiment>/`. Needs Python 3.10+, numpy, scipy,
scikit-learn, PyYAML, jinja2 and matplotlib. Run it from this folder.

Options: `--no-tune` (use the parameters in the file as they are), `--trials N` (default 50).
Several experiment files can be given at once.

**Smaller multi-class models.** Add `--compress` to train a compressed version of gradient boosting for 3 or more classes.
It writes to `out/<experiment>_compressed/`; without the option nothing changes. How it works, in plain words, with
measured sizes: [docs/multiclass_compression.md](docs/multiclass_compression.md).

**Trees shared over time.** Add `--share` when the features have several time steps (8 FFT frames, raw samples, speech). The
same trees are then reused at every time step, which makes the model smaller and often more accurate. It writes to
`out/<experiment>_shared/`. `--compress --share` does both and writes to `out/<experiment>_compressed_shared/`. On a running
signal the generated `_live` function works out only the newest time step and gives the same answers. How it works:
[docs/shared_trees.md](docs/shared_trees.md).

**All datasets at once.** `experiments/` holds one file per dataset in `data/`, each with all three algorithms:

```
python run_all.py
```

It runs them one after another (same options as above), shows the stages of each on screen, carries on past one that
fails, and collects the results in `out/summary.md`.
Name experiments to run only those, for example after an interruption: `python run_all.py wisdm_dataset to_model_maker`.

## What a run does

1. Reads the dataset and splits it by recording into train / val / test.
2. Tunes by random search. Each trial is trained on train and scored on val: by `f1_macro` for classification, by `rmse` for
   regression and forecasting. The smallest model that is about as good as the best one wins: `tune.tolerance` is 0.003 below the highest F1, or
   2% above the lowest error. Parameters written under `model.params` are fixed and are not searched.
3. Fits the final model with the chosen parameters on train.
4. Scores the test split once. Scores come from the model's integer arithmetic, i.e. what the device computes.
5. Measures the generated C: memory footprint on the device and inference time on this PC (see below).
6. Writes a folder per algorithm with the model files, and one test vector and one report (see "Output").

## Data

`data/<dataset>/classes/<class>/<recording>.csv` (tensorlab's layout). One file is one recording, one column per signal
(a header row and a column named like "time" are skipped). Sound can be 16-bit `.wav` files instead, and large recordings `.npy` arrays (the first column is time and is skipped). Optional `annotations/instances_{train,val,test}_list.txt`
list the files of each split; without them the recordings of every class are split 60/30/10 at random.
Class indices follow the sorted folder names.

**Regression** (also tensorlab's layout): `data/<dataset>/files/<recording>.csv`, with the target in the last column. The lists in
`annotations/` are relative to `files/`. The target of a feature row is the mean of the target column over the samples the row is
made from.

## Experiment

`experiments/_template.yaml` lists every option with its default and what it does; copy it to start a new experiment.

```yaml
name: rf_waveform                  # C prefix, and the output folder name unless output.name is given
task: classification               # optional: classification (default) | regression | forecasting
dataset: data/generic_timeseries_classification
features: Generic_256Input_FFTBIN_16Feature_8Frame      # one of the presets in src/mcutrees/fe/presets.json
model:
  algorithm: random_forest         # decision_tree | random_forest | gradient_boosting
  params: {n_estimators: 20}       # optional: scikit-learn parameters that stay fixed
channels: 3                        # optional: the first n signal columns, or a list of column numbers (default: all)
split: {train: 0.6, val: 0.3, test: 0.1, seed: 0}       # optional
tune: false                        # optional: no search
output: {dir: out, name: rf_waveform}      # optional: where the results go: <dir>/<name>/
device: am13e2_m33                 # optional: src/mcutrees/hw/<device>.yaml, for the memory part of the report
```

Only `name`, `dataset`, `features` and `model.algorithm` are required.

**Several algorithms in one experiment.** Write a list, and every algorithm is tuned and tested on the same data, with one consolidated report:

```yaml
model:
  algorithm: [decision_tree, random_forest, gradient_boosting]
  params:
    random_forest: {n_estimators: 20}      # fixed values are keyed by algorithm (a tree knows nothing of n_estimators)
tune:
  space:
    gradient_boosting: {max_depth: [2, 4]} # so is a custom search space; algorithms without an entry use their default
```

The report compares the algorithms (quality, flash, RAM, inference time), marks the best one, and then has each
algorithm's section in full. The best is the smallest one within `tune.tolerance` of the best validation
score (`tune.metric`), never chosen by the test split.

**Regression.** Set `task: regression`. `features` is usually a raw window, tensorlab's SimpleWindow, and can also be a preset:

```yaml
name: motor_torque
task: regression
dataset: data/torque_measurement
features: {frame_size: 128, stride_size: 0.25}     # 128 samples per window, a new window every 0.25 * 128 samples
model:
  algorithm: [decision_tree, random_forest, gradient_boosting]
```

The metrics are R2, RMSE and MAE. `--compress` and `--share` are for classification only.

**Forecasting.** The dataset layout is the one of regression, but any column can be the target. The model gets a window of past
samples and gives the next `horizon` values of the target column:

```yaml
name: motor_temperature
task: forecasting
dataset: data/pmsm_rotor_temp
features: {frame_size: 10, stride_size: 0.1, downsample: 60}   # 10 samples, one every 60 samples of the file (30 s)
channels: [0, 1, 2, 3, 4, 5]                                   # optional: the input columns, the first one is 0
forecast: {target: 5, horizon: 10}                             # the next 10 values of column 5
model:
  algorithm: [decision_tree, random_forest, gradient_boosting]
```

- When the target is one of the inputs, the trees predict how far it moves from its newest sample and the C code adds that sample.
- The report compares every model with repeating the newest sample ("last value"). A model that is not better has no use.
- One tree answers all steps at once, also in gradient boosting, so a longer horizon mostly costs larger leaves.
- With `downsample: n` the application has to pass every n-th sample too.

**Search space.** Without a `tune:` block each algorithm searches its own default space. For classification: decision tree `max_depth`
(2-8), `min_samples_leaf`; random forest also `n_estimators` (5-40); gradient boosting `max_iter` (10-60),
`max_depth` (2-6), `learning_rate`, `min_samples_leaf`. For regression the trees go deeper and there are more of them
(`tasks/regression.py`). To use your own:

```yaml
tune:
  trials: 100
  metric: mcc            # accuracy | precision_macro | recall_macro | f1_macro | mcc | roc_auc_macro | pr_auc_macro
  space:
    max_depth: [3, 8]                                  # two integers: a whole number in this range
    learning_rate: [0.05, 0.5]                         # otherwise: a number in this range
    min_samples_leaf: {low: 1, high: 50, log: true}    # spread evenly on a log scale
    criterion: {choice: [gini, entropy]}               # one of these
```

## Output

Every experiment gives the same layout, with one algorithm or several. `output: {dir: out, name: <folder>}` chooses
where: `<dir>/<name>/`; both default (`out`, the experiment name).

```
out/<experiment>/
  report.md  report.json        one report for all the algorithms
  curves.png                    ROC and precision-recall on the test split, one row per algorithm (regression:
                                predictions.png, predicted against true values and the errors)
  inference_time.png            inference-time histogram, one per algorithm
  test_vector.c                 one test vector for all the algorithms, in tensorlab's format
  decision_tree/
    <name>_decision_tree_model.h, .c     the model: the 2 files to add to the CCS project
    user_input_config.h                  the settings of the SDK's feature_extract library
    best_params.yaml                     the chosen parameters and their validation score
  random_forest/  ...
  gradient_boosting/  ...
```

A run does not empty the folder: files of the same name are overwritten, and anything else there stays (for example the
folder of an algorithm you have since removed from the list).

The report compares the algorithms and shows both plots. Then each algorithm has its tuning table, validation and test
metrics, per-class table, confusion matrix, memory footprint and inference time. The screen shows the progress only.
To rebuild a model without searching again, copy `params` from its `best_params.yaml` into
`model.params` (keyed by algorithm if several are listed) and set `tune: false`.

### Any microcontroller

The two model files are plain C99 and include only `<stdint.h>`: no vendor library, no intrinsics, no FPU needed. The same files build without a
warning for Cortex-M0+, M4, M33 and R5F, TI C28x and C29x, and the PC (built only; not run on those chips). The processor needs
32-bit IEEE floats, which nearly every C compiler for microcontrollers has. The device only matters for the report, which gives flash and RAM as built by the
device's own compiler. To measure for another device, copy `src/mcutrees/hw/am13e2_m33.yaml` to `hw/<name>.yaml`, fill in the memory
sizes, the compiler and its flags (any compiler that takes GCC's options), and write `device: <name>` in the experiment. The model does not change.

`user_input_config.h` is only for TI's SDK. On another device the application has to compute the same features itself; raw windows
(`features: {frame_size: ...}`) need none.

**Where to put the model in memory.** This is set in the linker file of the firmware project, not in the model, and it can matter for speed:

- AM13E230x: flash needs wait states above 50 MHz and its cache is off after reset; SRAM has no wait states. Run the model (code and tables)
  from SRAM if there is room, else turn the flash cache on.
- Cortex-R5F: put the model in the tightly coupled memory (TCM).
- C28x: it has no 8-bit memory, so 8-bit tables take twice the space given in the report.

### Using the output in CCS

Add the two model files of one algorithm to the project and call the model with the feature vector the SDK's feature
extraction produces (floats, `<PREFIX>_N_FEATURES` of them; the prefix is `<name>_<algorithm>`):

```c
#include "<name>_random_forest_model.h"
int32_t cls = <name>_random_forest_predict(features);     /* class index; the header lists the class names */
```

For regression, `predict()` returns the value itself: `float y = ..._predict(features);`. For forecasting it
fills an array, the next step first: `float y[..._HORIZON]; ..._predict(features, y);`

`..._scores()` gives the raw integer scores. The model needs nothing but `<stdint.h>`. The prefixes differ, so several
of the models can sit in one firmware project. `user_input_config.h` is the file the SDK's AI examples have under the same
name: replace the example's with it, so the SDK feature extraction computes what the model was trained on. It is the same
for all algorithms. Do not define `SKIP_NORMALIZE` or `OUTPUT_INT` in it (the generated one does not).

The SDK's `feature_extract.h` includes `artifacts/tvmgen_default.h`. A project made from one of the SDK's AI examples
already has that file and can keep it (nothing in it matters for a float model); a project without it needs an empty file
of that name.

`test_vector.c` follows tensorlab: `raw_input_test` (the raw samples of the newest frame) and `model_test_input` (the
feature row; its earlier frames are the history the SDK library starts from), then for each algorithm
`golden_output_<algorithm>` (its integer scores) and `golden_class_<algorithm>`. There are two random samples per class,
one set each, picked among test rows that every model classifies correctly, away from a split threshold. For regression the
answer is `golden_value_<algorithm>` and the samples come from four ranges of the target. Set 0 is active;
comment it out and uncomment another to try it.

What was checked on the PC (not in a CCS build, not on a chip): the SDK's own `feature_extract.c` with CMSIS-DSP, built
with gcc, was run on `raw_input_test`. Its features match `model_test_input` to about 1e-7 relative, and each model's
scores and class match its golden values for every set. That held with one and three channels, two and four classes and
all three algorithms. `test_vector.c` and the models compile with the TI Arm compiler. The SDK's frame-concatenation step
calls `memcpy` on overlapping buffers; with this PC's C library that corrupted one value until it was built with
`memmove`, so if one feature differs on the target, look there first.

Metrics: accuracy, macro precision, recall and F1, MCC, ROC AUC and PR AUC (one class against the
rest); for regression R2, RMSE and MAE. There is no time-ordered split: recordings are independent, so there is no "later" to hold out.

## Memory footprint and inference time

Both are measured on the C that was just written, so they describe the model that ships. Neither includes the SDK
feature extraction or your application.

- **Memory footprint.** The compiler of the device (`compiler:` and `size_tool:` in `hw/am13e2_m33.yaml`: the TI Arm compiler) builds the
  model with the SDK's flags. The size tool gives flash (code + model tables) and static RAM, `-fstack-usage` gives the stack (the sum of the
  model's frames, an upper bound). The feature vector the application passes in is listed separately. Without the
  compiler the report gives the size of the model tables only and says so.
- **Inference time.** The same C is built for this PC (`gcc`, `clang` or `cc`, whichever is found) and every test row
  goes through `predict()`. A row is repeated until one timing lasts about 100 us, the whole set is timed 7 times, and
  each row keeps its fastest time, so interruptions by the operating system drop out. The report gives min, median,
  mean, p90, p99 and max, each also as a multiple of the median; `inference_time.png` has the histogram. The multiples
  are the part to carry over to the device: the time scale there will differ, and the shape should be similar. That
  is an expectation; nothing is run on the chip. The spread comes from rows following tree paths of different length and
  repeats from run to run; with `--share` every row walks the same number of steps, so it comes out flat.

## Features

Training computes tensorlab's features (`fe/timeseries.py`, adapted from its code: only the steps the presets use, with
bit-identical results on every preset) with one of its presets: FFT with binning, full FFT, raw samples, or the ones of its
example applications. The preset's steps run on every signal column, as in tensorlab: the channel count is read from the dataset, and a preset gives its features per channel (for example 128 features for one
channel and 384 for three). The SDK library implements the same steps in C, and `user_input_config.h` carries the channel
count (`FE_VARIABLES`).

`GoogleSpeechCommands_MFCC_Default` is for speech. TensorLab computes it with torchaudio; `fe/mfcc.py` does the same calculation
in numpy (checked on 318 recordings: at most 0.0006 apart, on values up to 340). Its `user_input_config.h` has the settings TensorLab
writes for its audio models.

## Layout

```
run.py                   entry point
docs/                    multiclass_compression.md: what --compress does; shared_trees.md: what --share does
data/  experiments/  out/
src/mcutrees/
  config.py              read and check the YAML
  experiment.py          run the steps above for each algorithm, write the output
  tune.py                random search and the default spaces
  measure.py             memory footprint (compiler of the device) and inference time (this PC, with timing.c)
  report.py              report text and plots, comparison of algorithms
  data.py                read and split a dataset
  tasks/                 what differs between kinds of problems: base.py lists it, classification.py, regression.py and forecasting.py fill it in
                         (dataset layout, target, metrics, algorithms and their search spaces, plots). A new kind of problem is
                         one more file here
  ir.py                  the model format between training and C; shared.py extends it for --share
  train/                 standard.py: the scikit-learn algorithms; joint_boosting.py: boosting for forecasts; compressed_boosting.py is behind --compress,
                         shared_boosting.py behind --share
  fe/                    tensorlab's features: timeseries.py, mfcc.py for speech, presets.json
  codegen/               the C layouts (compact; packed for --compress, shared for --share), templates, test_vector.py
  hw/am13e2_m33.yaml     the device that the memory footprint is measured for
```
