# Crop protection: research evaluation

## Current evidence status

The supplied project includes COCO YOLO, YOLO-World and a fusion rule, but no
independently annotated animal test images, model weights or documented farm
trial. Existing stored detection snapshots and farmer reports are **not** a
ground-truth benchmark. Consequently no real mAP, precision, recall, superiority
claim, false-alert rate or farm efficacy can be reported from this package.

The testable contribution hypothesis is: **species-aware COCO + YOLO-World
fusion with a farmer-reported damage rule improves actionable farm alerts**.
This is a hypothesis until the same held-out examples and field sessions show
a useful gain over COCO only and YOLO-World only. If scores do not improve,
report that result as measured.

### Your one downloaded elephant video

This video can support a **single-video demonstration** after you provide its
local file. It cannot establish general mAP, precision across farms or real
field effectiveness: adjacent frames are correlated and contain only a narrow
set of conditions. Extract spaced frames (install `requirements.txt` first):

```bash
python evaluation/sample_video.py --video /path/elephant.mp4 --output-dir /path/elephant_frames --every-seconds 2
```

The output `annotations_UNLABELED.json` contains image metadata and **zero
ground-truth boxes**. Add boxes through a COCO annotation tool and save as
`test.json`, after reviewing every sampled frame. Do not report metrics until
annotations are independently checked. One video can demonstrate elephant
recall on that video, but without reviewed negative examples precision is not
representative, and without multiple species/classes a macro comparison is
incomplete. A downloaded YouTube video is a lab replay, not a farm deployment.

## 1. Create a held-out annotated set

### Your downloaded Animal_Intrusion dataset (Mac, offline)

The local dataset directory shown is **inside `backend`** and has `train`,
`val`, `test`, and `remaining samples`, with `test/images` and `test/labels`. The local folder
has **not been mounted in this editing workspace**, so class IDs and box
values could not be inspected here. Keep `test` separate; do not score
`remaining samples` before understanding their provenance. On your Mac, copy
this evaluation folder into `Complete/backend/evaluation` (the ZIP already
contains it when used as a whole), then run:

```bash
cd "/Users/inamulhaque/Downloads/Crop Protection/Complete/backend"
python3 evaluation/prepare_yolo_dataset.py inspect --dataset dataset --split test
```

This prints class IDs, counts, missing labels and possible YAML metadata. If
the original class mapping is absent, create visual review images:

```bash
python3 evaluation/prepare_yolo_dataset.py review --dataset dataset --output-dir results/class_review --per-class 3
```

The user's test split had 750 images and 750 label files. Each of its ten IDs
appeared with one filename animal prefix across 75 files: IDs 0–9 correspond
to CAT, CATTLE, CHICKEN, DEER, DOG, SQUIRREL, EAGLE, GOAT, MOUSE, SNAKE.
`class-map-animal-intrusion.json` maps these to the six supported app labels,
with `null` for unsupported squirrel, mouse, and snake. Duck was not observed
in this test split. Check multiple images under **every**
`results/class_review/id_*` folder before presenting research results. If a
class cannot be confirmed, correct the map instead of trusting filenames.
If `inspect` reports pixel boxes or non-box labels, examine their actual
format before running the converter.

After class IDs and normalization are verified:

```bash
python3 evaluation/prepare_yolo_dataset.py convert --dataset dataset --split test --class-map evaluation/class-map-animal-intrusion.json --output results/test_coco.json
python3 evaluation/run_detection.py --annotations results/test_coco.json --images dataset/test/images --output results/predictions.json
python3 evaluation/score_detection.py --annotations results/test_coco.json --predictions results/predictions.json --output results/detection_metrics.json
```

The conversion reports boxes extending beyond image boundaries and clips them
to the visible image before scoring. The inspector lists up to five examples;
review unusually frequent or large crossings against the source images. It
still rejects unverified classes, pixel-scale boxes, missing image
labels, and empty in-scope annotations. If missing `.txt` files are independently
confirmed as truly empty images, use `--allow-missing-labels` during conversion.
These images then count as negatives. This dataset covers only a subset of the
project's 19 animal labels and does not test elephant. The original `test`
split is useful only if its images were not used to train or tune the weights.

Record the farm/camera/date for each image or video. Include day/night,
occlusion, animal-free frames, humans, and confusing species. Sample videos
without placing near-duplicate frames in training and test; hold out whole
farms or recording dates if possible. A reviewer who did not see model output
must box **all target animals**. Write COCO JSON with `images` (`id`,
`file_name`, `width`, `height`), `categories` (`id`, canonical `name`),
`annotations` (`image_id`, `category_id`, `bbox` as `[x,y,width,height]`).
Use the canonical lower-case names in `config.py`, including classes you want
to count as false positives even if absent in a particular split. Empty images
belong in `images` with no matching annotation. Do not use crowd/ignore
annotations. Store images and annotations outside the distributable ZIP.

Freeze thresholds, weights, prompts, labels and test split before the final
evaluation. Do not tune settings on the held-out test set. Report dataset
size, species counts and how many animal-free images were reviewed.

## 2. Run the paired comparison

Install from `backend`: `python -m pip install -r requirements.txt`.
For reproducible results, replace the default weight names with local, pinned
weights via `MODEL_NAME` and `WORLD_MODEL_NAME`, and record the package version,
weight hashes, hardware and date. Both weights must load successfully.

```bash
cd backend
python evaluation/run_detection.py --annotations /path/test.json --images /path/images --output results/predictions.json
python evaluation/score_detection.py --annotations /path/test.json --predictions results/predictions.json --output results/detection_metrics.json
```

Outputs compare `coco`, `world`, and `ensemble` on **exactly the same images**.
Detection thresholds and minimum box area match the app's operational
configuration. `precision50` and `recall50` are micro totals over classes at
IoU >= 0.50; `map50` averages 101-point interpolated AP across classes that
appear in ground truth. `map50_95` averages this AP at IoUs 0.50:0.05:0.95.
Boxes are matched greedily in descending confidence within each class/image.
Classes without ground truth are excluded from mAP but their detections count
as false positives in micro precision. This is a **specified custom protocol**;
it does not implement all COCOeval rules (area ranges, crowd, max detections).
Call its output `mAP50 (custom protocol)`, not official COCO AP. A baseline that
cannot recognize a test class scores AP=0 for that class. Summarize per-class
scores and both false positives and missed detections. The timing sidecar is
illustrative only; measure warmed repeated latency separately on target hardware.

## 3. Collect field evidence

Before running the system, record consent and a trial plan. Run on a real farm
with the intended camera, connection and alert recipient. Review **all**
recorded periods independently; keep normal empty hours, connection failures,
false alarms and delayed or failed messages. Do not infer field truth from the
system's own alerts. Prepare three CSVs with these exact columns:

* `sessions.csv`: `session_id,start_utc,end_utc` (one continuously reviewed period
  per camera; do not overlap sessions for the same camera).
* `events.csv`: `event_id,session_id,start_utc,animal` (one verified animal
  entry; zero rows is valid for an animal-free session).
* `alerts.csv`: `session_id,trigger_utc,matched_event_id,delivered` (one alert
  per row, `yes` or `no` for delivery confirmed; empty event ID for false alarm).

Link an alert to an event only if it fires in the same session within 60 seconds
of the verified event start. Mark every other alert unmatched. Review logs
against video by a human. Report session coverage hours, event recall,
false alarms per reviewed hour, confirmed message delivery rate, and median
event-to-alert delay. The analyzer rejects zero known events because event
recall is undefined; separately report animal-free hours. Store records outside
the distributed project and remove personal location, names, phone numbers and
identifying imagery before sharing results.

```bash
python evaluation/score_field.py --sessions /path/sessions.csv --events /path/events.csv --alerts /path/alerts.csv --output results/field_metrics.json
```

Do the farm trial with COCO only, YOLO-World only and fusion under comparable
camera and observation conditions if claiming improved alert behavior; record
the same event definitions and alert settings. Detection mAP alone cannot
prove useful or safe farm alerts. Do not describe a lab replay as a live trial.

## Results table to complete after measurement

| Method | Images | mAP50 | mAP50:95 | Precision50 | Recall50 | Per-class results |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| COCO only | Pending | Pending | Pending | Pending | Pending | Pending |
| YOLO-World only | Pending | Pending | Pending | Pending | Pending | Pending |
| Fusion | Pending | Pending | Pending | Pending | Pending | Pending |

Farm trial: reviewed hours **pending**; event recall **pending**; false alerts
per hour **pending**; message delivery **pending**. Do not fill these with unit
test results, screenshots, or a synthetic demonstration.
