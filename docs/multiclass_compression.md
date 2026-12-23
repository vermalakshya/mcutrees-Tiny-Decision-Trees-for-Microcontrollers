# Multi-class compression (`--compress`)

A way to make gradient boosting models smaller when there are **3 or more classes**. It is a separate mode: without
`--compress` nothing changes.

```
python run.py experiments/motor_fault_classification_dsk.yaml               normal run, as always
python run.py experiments/motor_fault_classification_dsk.yaml --compress    compressed model
python run_all.py --compress                                                every dataset
```

The input features, the data split and the way you call the model in C stay the same. It can be combined with `--share`, see
[shared_trees.md](shared_trees.md).

## 1. The problem

Gradient boosting builds its model in rounds. Each round adds small trees that correct the mistakes made so far.

With several classes, normal boosting needs **one tree per class in every round**, because each tree can only add to the
score of one class:

```
Normal, 6 classes                          54 rounds x 6 classes = 324 trees
round 1:  tree(class 0) tree(class 1) tree(class 2) tree(class 3) tree(class 4) tree(class 5)
round 2:  tree(class 0) tree(class 1) tree(class 2) tree(class 3) tree(class 4) tree(class 5)
...
```

So the model grows with the number of classes. Many of these trees also ask nearly the same questions about the signal.

## 2. The idea

### Step 1: one tree for all classes

Each round builds only **one** tree. Every leaf (end point) of the tree holds a score for **every** class:

```
Compressed, 6 classes                      1 tree per round
                 feature 12 > 3.5 ?
                 /              \
       [+2 -1 0 0 -1 0]    [-1 0 +3 -1 0 -1]      one score per class
```

The questions are now stored once instead of once per class. A few more rounds are needed, because one tree has to serve
all classes, but far fewer trees in total.

### Step 2: make the leaves small

Now the leaves are the problem: 8 leaves x 6 classes = 48 scores per tree. There are two ways to shrink them.

**A. 4-bit scores** (`leaf_patterns: 0`). Every score is a whole number from -7 to 7, so two scores fit in one byte. Each
tree also has one power of two that sets how big a step is. The rounding is done *while* training, so the next trees see
the rounding error and correct it.

**B. Shared score patterns** (`leaf_patterns: 16`, `32` or `64`). Many leaves end up with nearly the same scores. Similar
leaves are put into one group, and each group gets one row in a small table:

| pattern | class 0 | class 1 | class 2 |
|---|---|---|---|
| 0 | +90 | -20 | -70 |
| 1 | -40 | -45 | +85 |
| ... | | | |

(made-up numbers)

A leaf then stores only its pattern number: half a byte for up to 16 patterns, one byte for more. After grouping, the
table is trained once more, so that its rows are the best ones for the grouped leaves.

You do not have to choose between A and B: the search tries both.

### What one tree costs

A tree with 7 questions and 8 leaves, for 6 classes, in the `compact` layout (8 bytes per question):

| | bytes per round |
|---|---|
| Normal: 6 trees | 450 |
| One tree, 16-bit scores | 154 |
| One tree, 4-bit scores (A) | 83 |
| One tree, pattern numbers (B, 16 patterns) | 62, plus one 96-byte table for the whole model |

This is per round. The compressed model usually needs more rounds, so the whole model does not shrink by the same factor.
Section 5 has the measured sizes.

## 3. What happens in a `--compress` run

1. The data is read, split and turned into features exactly as in a normal run.
2. Random search tries 50 settings (`--trials` changes this): number of trees, tree size, learning rate and `leaf_patterns`.
   Each one is trained on train and scored on val.
3. The **smallest** model whose score is within `tune.tolerance` (0.003 by default) of the best score is chosen. In the
   "smallest" means the size of its tables in bytes.
4. The test split is scored once, the C code is written, and flash, RAM and time are measured as usual.

Training details, for those who want them:

- One tree is grown on the errors of all classes together (scikit-learn's multi-output regression tree). The leaf scores
  are then set with the usual boosting formula, for each class.
- On big datasets the questions of each tree are chosen from 10,000 random rows, drawn anew for every tree. The leaf
  scores always use all training rows.
- The grouping is k-means; the table is refitted with logistic regression on how often each group is hit.

## 4. Using it

**Output.** The results go to a folder of their own, so a normal run is not overwritten:

```
out/<experiment>/                normal run
out/<experiment>_compressed/     --compress: report.md, test_vector.c, ...
  compressed_boosting/           <name>_compressed_boosting_model.h and .c, best_params.yaml
```

`run_all.py --compress` writes its table to `out/summary_compressed.md`.

**In C** nothing is special:

```c
#include "<name>_compressed_boosting_model.h"
int32_t cls = <name>_compressed_boosting_predict(features);
```

Python and C use the same whole-number arithmetic, so they give the same scores.

**Settings.** `--compress` replaces the algorithms in the experiment file with this one. It takes over what you wrote for
`gradient_boosting` under `model.params` and `tune.space`. It knows these parameters:

| parameter | meaning | searched by default |
|---|---|---|
| `max_iter` | number of trees | 5 to 100 |
| `max_depth` | most questions on one path | 2 to 6 |
| `max_leaf_nodes` | most leaves in one tree | 4 to 31 |
| `learning_rate` | how strongly each tree corrects | 0.05 to 0.5 |
| `min_samples_leaf` | fewest rows in a leaf | 1 to 50 |
| `leaf_patterns` | 0 = 4-bit scores; otherwise the number of patterns | 0, 16, 32, 64 |
| `max_features` | features looked at per question | no: a tenth, at least 16 |
| `l2_regularization` | keeps leaf scores small | no: 1.0 |

`leaf_patterns` only exists in this mode, so an experiment file that sets it can only be run with `--compress`.
This mode has its own C layout, `packed` (the `compact` layout with small leaves).

**When it does nothing.** An experiment with 2 classes is skipped: with 2 classes normal boosting already uses one tree per
round. The same goes for an experiment that does not list `gradient_boosting`; random forests and decision trees already
share their trees between the classes.

## 5. Measured results

Full 50-trial search on every dataset with 3 or more classes (22 Dec 2026), against the normal `gradient_boosting` result on
the same split and features. Flash is code plus tables from the TI Arm compiler with the usual `-O3` flags.

| dataset | classes | test rows | normal: F1, flash | compressed: F1, flash | size |
|---|---|---|---|---|---|
| ecg_classification_4class | 4 | 712 | 0.903, 54.5 KB | 0.880, 10.8 KB | 5.0x smaller |
| plaid_nilm_submetered | 11 | 12100 | 0.968, 51.0 KB | 0.943, 11.2 KB | 4.6x smaller |
| grid_fault | 5 | 520 | 0.981, 4.8 KB | 0.985, 2.1 KB | 2.3x smaller |
| motor_fault_dsk | 6 | 6192 | 1.000, 11.4 KB | 0.996, 6.0 KB | 1.9x smaller |
| fan_blade_fault_dsi | 4 | 2121 | 1.000, 2.2 KB | 1.000, 1.3 KB | 1.8x smaller |
| fan_blower_imbalance_dsi | 4 | 20 | 1.000, 2.8 KB | 1.000, 1.6 KB | 1.8x smaller |
| gas_sensor | 3 | 972 | 1.000, 1.8 KB | 1.000, 1.0 KB | 1.8x smaller |
| pir_detection_dsk | 3 | 289 | 0.963, 7.8 KB | 0.953, 4.8 KB | 1.6x smaller |
| hand_gesture | 4 | 88 | 0.854, 13.8 KB | 0.765, 8.5 KB | 1.6x smaller |
| generic_timeseries | 3 | 180 | 1.000, 1.8 KB | 1.000, 1.2 KB | 1.5x smaller |
| esda_nilm | 4 | 222 | 0.970, 3.2 KB | 0.941, 3.4 KB | no gain |

Three more datasets have 30 test rows or fewer and scores too noisy to judge: electrical_fault_6class (4.4 to 1.3 KB),
radar_human_pose (3.0 to 5.3 KB, larger) and wisdm (5.0 to 7.3 KB, larger).

**How to read this**

- **Easy datasets** (F1 near 1.0): about half the size, no loss.
- **Large models** (ecg, plaid): 5 times smaller, but F1 drops by about 0.025.
- **It is a trade.** With more and larger trees the accuracy comes back, and most of the saving goes. Single runs, sizes are
  tables only:

| dataset | settings | test F1 | tables |
|---|---|---|---|
| ecg 4-class | `max_iter: 150, max_depth: 6, max_leaf_nodes: 31, learning_rate: 0.2, leaf_patterns: 128` | 0.921 | 40.9 KB |
| plaid | `max_iter: 150, max_depth: 6, max_leaf_nodes: 31, learning_rate: 0.3, leaf_patterns: 0` | 0.975 | 60.6 KB |
| motor | `max_iter: 100, max_depth: 4, max_leaf_nodes: 12, learning_rate: 0.3, leaf_patterns: 0` | 0.999 | 12.6 KB |

- To move towards accuracy, fix such values under `model.params`, or give a wider `max_iter` range under `tune.space`.
- **Always compare with the normal run** (`out/summary.md` and `out/summary_compressed.md`). A normal decision tree or random
  forest can be smaller still: on fan_blade a decision tree needs 0.3 KB.
- **Speed:** on this PC the compressed model was between 2.6 times faster and 10 times slower than the normal one, and about
  2 times slower on motor and plaid. Unpacking the class scores in every leaf takes time. Nothing was measured on the chip.

**Checked:** Python and the generated C gave the same scores on every test row in all test builds for motor, plaid, ecg and
esda, and every final model above gives the values in its `test_vector.c`. Normal runs write the same files as before the mode
was added.

## 6. Where the code is

| file | what it does |
|---|---|
| `src/mcutrees/train/compressed_boosting.py` | the training: one tree per round, 4-bit scores, score patterns |
| `src/mcutrees/codegen/kernels.py`, `compact` with `pack=True` | writes the small leaves as C |
| `src/mcutrees/experiment.py`, `_use_mode` | what `--compress` changes in a run |
| `src/mcutrees/tune.py`, `DEFAULT_SPACES` | the default search ranges |

The C writer stores the leaves in whichever of the two forms is smaller for the finished model. This never changes a score.

## 7. Background

Trees with a score for every class in each leaf are a known idea, for example in
[Compact Multi-Class Boosted Trees](https://arxiv.org/pdf/1710.11547). The shared pattern table was not found in a short
literature search, which does not prove that it is new.
