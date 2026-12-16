# Feature-Level Fusion Facial Recognition Analysis

An empirical study of how subject gender and ambient lighting conditions affect the accuracy of a feature-level fusion facial recognition pipeline. Rather than relying on deep embeddings, this system extracts geometric facial landmarks (interocular distance and lip area) using `face_recognition` and compares them across subjects to produce similarity scores.

Performance is evaluated using Equal Error Rate (EER), d-prime (d'), Receiver Operating Characteristic (ROC) curves, and Detection Error Tradeoff (DET) curves.

## Components

| File | Purpose |
|------|---------|
| `generate_metadata.py` | Prompts for gender labels (m/f), computes per-image lighting brightness, and writes the dataset to CSV. |
| `select_reference.py` | Selects a representative reference image per subject and copies it into `reference/`. |
| `analyze_face_features.py` | Extracts geometric landmark features and exposes a shared `compare_geometry()` similarity function. |
| `gender_test.py` | Runs reference-vs-probe comparisons grouped by gender. |
| `lighting_test.py` | Compares one random photo per person and records the brightness difference from the reference photo. |
| `evaluator.py` | Generates ROC, DET, and score-distribution plots for each condition. |
| `full_test.py` | Compares every photo with every reference face and reports EER with a 95% range. |

## Feature-Level Approach

For each image, the pipeline computes:

- **Interocular distance** — Euclidean distance between the left and right eye centroids.
- **Lip area** — combined polygon area of the upper and lower lip landmarks.
- **Lighting score** — mean pixel intensity (used for bucketing, not similarity).

The similarity between two images is a normalized inverse Euclidean distance over the geometric features:

```
similarity = 1 / (1 + sqrt((Δeye)^2 + (Δlip)^2))
```

Scores fall in (0, 1], with higher values indicating more similar geometry.

## Dataset

The Caltech Faces 1999 dataset is used; this project uses 445 of its images, covering 26 people (16 men, 10 women).

> California Institute of Technology. (1999). *Caltech Faces 1999 Dataset* [Data set]. CaltechDATA. <https://data.caltech.edu/records/6rjah-hdv18>

## Installation

Prerequisites: `dlib` with Python bindings, and `cmake` (e.g. `brew install cmake` on macOS).

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Folder Structure

```
faces/
  01/
    image_0001.jpg
    ...
  02/
    ...
reference/
  01.jpg
  02.jpg
  ...
results/
  gender/
  lighting/
  full/
faces_metadata.csv
generate_metadata.py
select_reference.py
analyze_face_features.py
gender_test.py
lighting_test.py
evaluator.py
full_test.py
```

## Running the Pipeline

Generate metadata (gender labels and per-image lighting scores):

```bash
python3 generate_metadata.py
```

Run the gender comparison:

```bash
python3 gender_test.py
```

Run the lighting comparison:

```bash
python3 lighting_test.py
```

Generate ROC, DET, and score-distribution plots:

```bash
python3 evaluator.py
```

Run the full test on every photo:

```bash
python3 full_test.py
```

## Output

Each test writes to its own subfolder under `results/`:

- `scores.csv` — per-pair similarity scores with ground-truth labels
- `score_distribution_[group].png`
- `roc_curve_[group].png`
- `det_curve_[group].png`

Example layout:

```
results/gender/
  score_distribution_male.png
  score_distribution_female.png
  roc_curve_male.png
  roc_curve_female.png
  det_curve_male.png
  det_curve_female.png
results/lighting/
  det_curve_low.png
  det_curve_medium.png
  det_curve_high.png
results/full/
  scores.csv
```

## Key Findings

Results from `full_test.py`, which compares every usable photo with every reference face:

| Group | Same-person comparisons | EER | 95% range |
|-------|------------------------:|----:|-----------|
| All | 415 | 0.297 | 0.257-0.338 |
| Men | 254 | 0.308 | 0.234-0.397 |
| Women | 161 | 0.290 | 0.253-0.343 |
| Small brightness difference (0-15) | 55 | 0.400 | 0.315-0.464 |
| Medium brightness difference (15-40) | 120 | 0.283 | 0.244-0.320 |
| Large brightness difference (40+) | 240 | 0.287 | 0.247-0.347 |

- **Gender:** error rates for men and women were similar, and their ranges overlap.
- **Lighting:** there was no clear pattern. Photos closer in brightness to the reference did not match better.
- **Overall:** an error rate near 30% shows that eye distance and lip area alone are not enough to identify people reliably.

### Why the results changed

The first version tested one random photo per person. That gave only about 25 same-person comparisons, or 6 to 15 per group, so the results changed on every run. An earlier version of this README said lighting mattered more than gender. The full test does not support that.

### Limitations

- Only 26 people are included, so the ranges are wide.
- Distances are in pixels and are not adjusted for how close the face is to the camera.
- Four photos were skipped because no face was detected.

## References

1. Abdi, H. (2007). *Signal Detection Theory (SDT).* In *Encyclopedia of Measurement and Statistics.*
2. Li, S. Z., & Jain, A. K. (2011). *Handbook of Face Recognition.* Springer.
3. Viola, P., & Jones, M. (2001). *Rapid Object Detection using a Boosted Cascade of Simple Features.* IEEE CVPR.
4. OpenCV / face_recognition Python documentation (2024).
5. DeepFace API documentation (2025).
6. California Institute of Technology. (1999). *Caltech Faces 1999 Dataset* [Data set]. CaltechDATA. <https://data.caltech.edu/records/6rjah-hdv18>
