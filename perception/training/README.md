# Detector training record

How the seven-class YOLO26n detector in `../carla_yolo26_demo_results/mac_demo/best.pt` was trained. The notebooks ran on Google Colab (Tesla T4). The label-fix scripts ran on an Apple silicon Mac (`device='mps'`).

These files are the code as it was run. They read the team's working archives, not the unpacked OneDrive folder, so the paths need changing before a re-run (see [Paths](#paths)). They have not been re-run from this repository layout.

## Steps, in order

| Step | File | What it does | Result it reported |
| --- | --- | --- | --- |
| 1 | `notebooks/01_round1_baseline.ipynb` | Checks the Round 1 archive, splits it by blocks of time with buffer frames between splits, fine-tunes pretrained YOLO26n on four classes | Round 1 validation mAP50 0.642, test 0.647; yellow light was the weak class (test AP50 0.166) |
| 2 | `notebooks/02_round2_retrain.ipynb` | Adds the Round 2 capture (seven classes), split by whole episode, and retrains on both rounds | Yellow-light AP50 0.291 on Round 2 validation |
| 3 | `notebooks/03_finetune_1280.ipynb` | Fine-tunes at the native 1280 input, with yellow-light images shown three times per epoch | Yellow-light AP50 0.362 on Round 2 validation |
| 4 | `notebooks/04_two_stage_lights_not_adopted.ipynb` | Tests one merged light class plus a separate ResNet18 colour classifier | Yellow-light AP50 rose 0.025 against a required 0.050, so it was not adopted |
| 5 | `label_fix/fit_scale.py` | Compares labelled light boxes with the step 3 model's boxes, per annotator, to measure how the two annotators' box sizes differ | Annotator A boxed the whole housing with padding, annotator B the lit lamp. Scaling A's light boxes of 15 px or more to 0.78 width and 0.85 height brings them to B's convention |
| 6 | `label_fix/apply_fix.py` | Writes corrected copies of the training and validation labels (source labels are not changed) and the image lists, with yellow-light images listed three times | Lists for training, Round 1 validation and Round 2 validation |
| 7 | `label_fix/train_corrected.py` | Final retrain from the step 3 checkpoint on the corrected labels: AdamW, learning rate 0.0005, cosine schedule, batch 4, mosaic off, seed 3001, 100-minute limit | The shipped `best.pt` (the same weights, saved again for release) |
| 8 | `label_fix/compare.py` | Scores the step 3 and step 7 models on original and corrected validation labels, per annotator, with an episode bootstrap | Yellow-light AP50 0.388 to 0.456 on corrected Round 2 validation |

The held-out test splits were scored once, on 22 November 2026, after all of the above. Those results are in [../README.md](../README.md).

The corrected labels use scaling factors fitted to an earlier model's predictions, so step 8 is not an independent test of the final model.

## Other files

| File | Contents |
| --- | --- |
| `round2_split.json` | The Round 2 split by whole episode (70 train, 10 validation, 20 test) and the seeded search that chose it |
| `round2_manifest.json` | The 9,060 labelled Round 2 frames: file stem, episode, frame number and annotator (A or B) |

## Paths

| Path in the code | What it was | Where it is now |
| --- | --- | --- |
| `OneDrive_1_07-10-2026.zip` | Round 1 archive: `images/`, `labels/` | OneDrive `dataset/round1/` |
| `round2_bundle.zip` | Round 2 archive: `round2/images/`, `round2/labels/`, `round2/manifest.json` | OneDrive `dataset/round2/`; the manifest is `round2_manifest.json` here, with annotator names replaced by A and B |
| `notes/round2-retrain/round2_split.json` | Round 2 episode split | `round2_split.json` here |
| `demo/carla_yolo26_demo_results/dataset_audit_and_split.json` | Round 1 split written by step 1 | OneDrive `dataset/round1/split.json` |
| `/content/drive/MyDrive/AAI3001_CARLA_demo` | Colab working folder on Google Drive | Any folder holding the two archives |
| `S` (first argument of the label-fix scripts) | Scratch folder holding `ft1280.pt` (the step 3 checkpoint), `manifest.json` and the outputs | Any scratch folder |

OneDrive also has `dataset/data.yaml` and `train.txt`, `val.txt` and `test.txt`, which list the final split of both rounds (8,258 / 1,537 / 2,545 frames).

## Requirements

The scripts need `ultralytics`, `numpy` and `Pillow`. `compare.py` uses `np.trapezoid`, so it needs NumPy 2.0 or newer, which is newer than the version pinned in `requirements-perception.txt` for the demo. The notebooks install their own packages in their first cells.

`train_corrected.py` reads `fix/r2_val.yaml` and `compare.py` reads `fix/r1_val.yaml`. These two small dataset files were written by hand and are not produced by the scripts: each points `train` at `fix/train.txt`, `val` at the matching validation list, and lists the class names.
