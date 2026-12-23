# Shared trees (`--share`)

A way to make gradient boosting models smaller and often more accurate when the features have **several time steps**. It is a
separate option: without `--share` nothing changes.

```
python run.py experiments/plaid_nilm_submetered_dataset.yaml                       normal run, as always
python run.py experiments/plaid_nilm_submetered_dataset.yaml --share               shared trees
python run.py experiments/plaid_nilm_submetered_dataset.yaml --compress --share    shared trees + multi-class compression
python run_all.py --share                                                          every dataset
```

The input features, the data split and the way you call the model in C stay the same.

## 1. The problem

Most presets give the model several time steps at once, for example 8 FFT frames of 16 bins. For a normal tree these are
128 unrelated numbers. "Is bin 5 loud?" has to be learned and stored again for each frame:

```
Normal:   frame 1, bin 5 > -40 ?     frame 2, bin 5 > -40 ?     frame 3, bin 5 > -40 ?   ...
```

## 2. The idea

A shared tree looks at a short piece of the recording, the **window**. The **same** tree is used at every position, and all
its scores are added up:

```
Shared:   bin 5 > -40 ?      asked in frame 1, 2, 3, ... 8 with one stored question

score = tree(frame 1) + tree(frame 2) + ... + tree(frame 8)
```

- The question is stored once instead of up to 8 times.
- Every recording gives 8 examples to learn from instead of 1.
- It does not matter when something happens in the recording.

This is the same trick a convolutional network uses.

**Windows.** For FFT frames the window is 1, 2 or 3 frames. For raw samples and speech it is a piece of the signal (an
eighth, a quarter or half of it), and the next position starts a third of a window later. The search picks the length.

**Questions.** A question is either "number a > t" or "number a - number b > t", for example "is bin 5 louder than bin 9?".
64 such differences are drawn at random for each model.

**4 bytes per question instead of 8.** The features are turned into 16-bit whole numbers first, and all paths of a tree have
the same length, so a question needs no pointer to the next one. If one time step has more than 254 numbers (for example 6
signals of 64 bins), a question takes 6 bytes. The limit is 1,024 numbers.

## 3. The options together

| | trees per round | score in a leaf |
|---|---|---|
| `--share` | one per class | 1 number of 8 bits |
| `--compress --share` | one for all classes | 4 bits for every class |

With 2 classes there is one tree per round anyway, so both give the same model. `--compress --share` uses the 4-bit scores of
[multiclass_compression.md](multiclass_compression.md), not its score patterns.

## 4. Using it

**Output.** The results go to folders of their own:

```
out/<experiment>/                        normal run
out/<experiment>_compressed/             --compress
out/<experiment>_shared/                 --share               (model: shared_boosting/)
out/<experiment>_compressed_shared/      --compress --share    (model: compressed_shared_boosting/)
```

**In C** nothing is special: `<name>_shared_boosting_predict(features)`. Python and C use the same whole-number arithmetic,
so they give the same scores.

**Live use: only the newest frame.** On a running signal, 7 of 8 frames are the same as in the last decision. The live function
keeps their scores and works out only the newest position:

```c
/* build the model with -D<NAME>_LIVE */
static <name>_live_t live;                          /* must start as 0 */
for (;;) {
    add_newest_frame(x);                            /* oldest frame out, newest in, as the SDK does */
    int32_t c = <name>_live(&live, x);              /* same answer as <name>_predict(x) */
}
```

- The answer is **exactly** the one `_predict` gives, not an approximation. The first call works out all positions.
- Call it each time `x` has moved on by `<NAME>_HOP` time steps. For FFT frames with a window of 1 to 3 that is every frame. For raw
  samples and speech it is a third of the window, so it only helps when your windows overlap by the rest.
- Set the struct to 0 again after a gap in the signal.
- If every decision uses completely new data, there is nothing to reuse: call `_predict`.
- It costs about 200 to 400 B more flash and a little RAM: 4 B per position and class (motor: 200 B). It is off by default.

Measured on this PC, not on the chip:

| model | positions | `_predict` | `_live` | faster |
|---|---|---|---|---|
| motor, window 1 | 8 | 10.4 us | 1.3 us | 8x |
| fan imbalance (dsh), window 3 | 6 | 6.6 us | 0.9 us | 8x |
| ecg 4 classes, window 64 | 21 | 17.2 us | 1.1 us | 16x |

These are test models, timed while other programs were running. The answers were compared in C over about 14,000 calls on 9
models, with a restart in the middle: no difference in any score.

**Settings.** The option replaces the algorithms in the experiment file with this one. It takes over what you wrote for
`gradient_boosting` under `model.params` and `tune.space`. It knows these parameters:

| parameter | meaning | searched by default |
|---|---|---|
| `window` | time steps a tree sees at once | 1, 2, 3; or 1/8, 1/4, 1/2 of the signal |
| `max_iter` | rounds | 3 to 30 with `--share`, 5 to 100 with both |
| `max_depth` | questions on every path (at most 8) | 2 to 5 |
| `learning_rate` | how strongly each tree corrects | 0.1 to 0.5 |
| `min_samples_leaf` | fewest windows in a leaf | 5 to 200 |
| `max_features` | share of the questions looked at | no: 0.5 |
| `l2_regularization` | keeps leaf scores small | no: 1.0 |

`grid` (channels, time steps, values per time step) is filled in from the feature preset. `max_leaf_nodes` and `leaf_patterns`
do not exist here, so remove them from an experiment that sets them. The C layout is `shared`.

**When it does nothing.** Presets with a single FFT frame (`..._FFT_..._1Frame`, `FFT1024Input_256Feature...`) have only one time
step. There is nothing to share, so the experiment is skipped. The same goes for one that does not list `gradient_boosting`.

## 5. Measured results

Search with 20 trials (22 Dec 2026), against the 50-trial results of the normal `gradient_boosting` run on the same split and
features. F1 is on the test split. Flash is code plus tables from the TI Arm compiler with the usual `-O3` flags.

3 or more classes:

| dataset | classes | test rows | normal: F1, flash | `--compress` | `--share` | `--compress --share` |
|---|---|---|---|---|---|---|
| ecg_classification_4class | 4 | 712 | 0.903, 54.5 KB | 0.880, 10.8 KB | 0.969, 8.2 KB | **0.979, 7.4 KB** |
| plaid_nilm_submetered | 11 | 12100 | 0.968, 51.0 KB | 0.943, 11.2 KB | 0.984, 23.3 KB | **0.986, 13.4 KB** |
| motor_fault_dsk | 6 | 6192 | 1.000, 11.4 KB | 0.996, 6.0 KB | 0.998, 2.4 KB | **0.9995, 1.9 KB** |
| pir_detection_dsk | 3 | 289 | 0.963, 7.8 KB | 0.953, 4.8 KB | **0.990, 1.6 KB** | 0.990, 1.7 KB |
| hand_gesture | 4 | 88 | 0.854, 13.8 KB | 0.765, 8.5 KB | 0.947, 8.0 KB | **0.982, 7.8 KB** |
| grid_fault | 5 | 520 | 0.981, 4.8 KB | 0.985, 2.1 KB | 0.977, 5.6 KB | **0.994, 2.5 KB** |
| fan_blade_fault_dsi | 4 | 2121 | 1.000, 2.2 KB | 1.000, 1.3 KB | 1.000, 0.7 KB | **1.000, 0.6 KB** |
| generic_timeseries | 3 | 180 | 1.000, 1.8 KB | 1.000, 1.2 KB | 1.000, 0.5 KB | **1.000, 0.5 KB** |
| gas_sensor | 3 | 972 | 1.000, 1.8 KB | **1.000, 1.0 KB** | not run | 1.000, 1.4 KB |
| esda_nilm | 4 | 222 | **0.970, 3.2 KB** | 0.941, 3.4 KB | 0.740, 0.6 KB | 0.932, 0.6 KB |
| google_speech_commands | 12 | 4557 | 0.660, 66.2 KB | 0.619, 39.9 KB | not run | **0.808, 16.3 KB** |
| mcc5_motor_a (unseen 40 Nm 2000 rpm) | 24 | 1128 | not run | not run | not run | 0.810, 28.9 KB |
| mcc5_motor_b (unseen 20 Nm 3000 rpm) | 24 | 1128 | not run | not run | not run | 0.628, 7.0 KB |
| mcc5_motor_c (unseen 20 Nm 2000 rpm) | 24 | 1128 | not run | not run | not run | 0.962, 13.6 KB |

2 classes, where both options give the same model:

| dataset | test rows | normal: F1, flash | `--share` |
|---|---|---|---|
| ac_arc_fault_log300 | 4266 | 0.946, 1.0 KB | **0.997, 0.6 KB** |
| fan_blower_imbalance_dsh | 5204 | 0.995, 2.2 KB | **0.998, 1.4 KB** |
| fall_detection | 2593 | 0.968, 3.6 KB | **0.967, 2.6 KB** |
| arc_fault_dsi | 3428 | 0.966, 0.9 KB | **0.966, 0.3 KB** |
| to_model_maker | 3930 | **0.994**, 0.9 KB | 0.992, 0.4 KB |
| ecg_classification_2class | 502 | **0.988, 1.0 KB** | 0.988, 1.3 KB |

Not run: datasets with 30 test rows or fewer. Skipped by the option: single-frame presets (gearbox, arc_fault_dsk, wisdm, ...).

**How to read this**

- **With 3 or more classes use both options.** That was the best or an equal choice on most datasets.
- **esda:** all models are perfect on its validation data, so the search takes the smallest one. The loss on test is in one class
  that has only 5 test rows.
- **Speech:** the network of TensorLab's example (`DSCNN_NPU`) reaches F1 0.928 there. Shared trees do not come close.
- On easy datasets a plain decision tree can still be the smallest (gas_sensor 0.2 KB, fan_blade 0.3 KB at F1 0.999).

**Speed: the price.** Every tree runs at every position, so shared trees are slower. Median time per decision on this PC, model
only:

| dataset | normal | `--share` or both | slower |
|---|---|---|---|
| gas_sensor | 0.1 us | 11.1 us | 95x |
| arc_fault_dsi | 0.03 us | 2.4 us | 69x |
| hand_gesture | 0.9 us | 43.0 us | 50x |
| ac_arc_fault_log300 | 0.07 us | 2.0 us | 29x |
| motor_fault_dsk | 0.9 us | 7.9 us | 9x |
| plaid_nilm_submetered | 1.4 us | 9.4 us | 7x |
| ecg_classification_4class | 2.0 us | 31.5 us | 15x |
| google_speech_commands | 8.2 us | 78.9 us | 10x |

Over all models it was 3 to 94 times slower. Raw signals are the slowest, because there are many positions.
On a running signal the live function of section 4 removes most of this.
Nothing was measured on the chip, where the times will be much longer. Check there whether a decision fits your time budget.
The time hardly depends on the input, because every tree walks the same number of steps.

**Checked:** for every model in these tables the generated C was run on all test rows and gives the same confusion matrix as
Python, and all sets of its `test_vector.c` give their exact values. In separate test builds every single score was compared
too, including rows with extreme values. Normal and `--compress` runs write the same models as before the option was added (one
dataset compared).

## 6. Where the code is

| file | what it does |
|---|---|
| `src/mcutrees/shared.py` | the window, the 16-bit numbers and the model format |
| `src/mcutrees/train/shared_boosting.py` | the training, for both options |
| `src/mcutrees/codegen/kernels.py`, `shared` | the C layout |
| `src/mcutrees/experiment.py`, `_use_mode` | what `--share` changes in a run |
| `src/mcutrees/tune.py`, `DEFAULT_SPACES`, `windows` | the default search ranges |

Training details: the questions of each tree are chosen from 20,000 random windows, drawn anew for every tree. The leaf
scores always use all training rows. A row reaches several leaves of the same tree, so all leaf scores of a tree are solved
together.

## 7. Background

Using one model at many positions is the idea behind convolutional networks. For trees, related ideas exist, for example
[gcForest's multi-grained scanning](https://arxiv.org/pdf/1702.08835). A short search found no boosted trees with scores
summed over time for microcontrollers. That does not prove it is new.
