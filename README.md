# Ink Triage

How often should a digit classifier ask for human review? This experiment measures both the number of images handled automatically and the mistakes left in that group.

**On 360 held-out digits, the default policy accepted 324, made one error and referred 36 for review.** A one-pixel shift broke that result. Training with translated images recovered much of the lost accuracy at a cost on clean inputs.

## Run locally

Use Python 3.12 from the repository root. The digits dataset ships with scikit-learn. Training runs on CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v triage
python triage.py > report.json
python triage.py --coverage 0.80
python -c "import json; from sklearn.datasets import load_digits; print(json.dumps(load_digits().images[0].tolist()))" > digit.json
python triage.py --input digit.json
```

On Windows use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`. The sample file illustrates the input format only. It may be a training image.

Supply eight arrays of eight numeric intensities each, with 0 for background and 16 for bright ink. Constant grids go to review. Malformed grids fail validation. The command fits the original model in memory and returns an action, a candidate digit and a score for nonconstant inputs. A review candidate is only a suggestion.

## Results

Reference run with Python 3.12.16, default target coverage 90%. Accuracy below uses only accepted images. Coverage uses all 360 test images.

| Model and input | Accepted | Review | Errors accepted | Coverage | Accuracy accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 nearest neighbours, clean | 360 | 0 | 5 | 100% | 98.61% |
| Logistic, clean | 360 | 0 | 14 | 100% | 96.11% |
| Logistic with review, clean | 324 | 36 | 1 | 90.0% | 99.69% |
| Same policy, shifted | 242 | 118 | 150 | 67.2% | 38.02% |
| Augmented with review, clean | 328 | 32 | 13 | 91.1% | 96.04% |
| Augmented with review, shifted | 327 | 33 | 19 | 90.8% | 94.19% |

Nearest neighbours wins on clean inputs at full coverage. The review policy catches 13 of the logistic model’s 14 mistakes, but the cost of reviewing 36 images matters. No human corrections are counted as successes. The two shifted rows have different acceptance rates, so compare both columns together.

## Experimental design

- **Data.** [Scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) contains 1,797 handwritten 8×8 images across ten classes. The stratified split uses seeds 42 and 43 for 1,077 training, 360 validation and 360 test images. It does not isolate writers.
- **Training.** Fit a standard scaler and multinomial logistic model on training rows only. The comparison uses three nearest neighbours on raw pixels.
- **Routing.** Rank validation images by maximum class probability. Set the threshold to the lowest score among the requested top fraction, rounding the count up. Accept ties. The default threshold was about 0.8413. Test coverage can vary. Scores are uncalibrated.
- **Stress test.** Shift each test digit one column right, crop the right edge and zero-fill the left. Reuse the original threshold. The follow-up model triples training rows with left and right translations and sets its own threshold using clean validation data. This targets a known shift and needs independent validation for other distortions.
- **Audit.** JSON includes counts by true digit for reviewed images and accepted confusion matrices with true labels in rows and predictions in columns, ordered 0–9. Zero accepted images yields null accuracy. Tests cover split integrity, ties, malformed inputs, blank images, zero acceptance and a training smoke test.

## Limits

A high score can survive severe input drift. This experiment supports a controlled comparison on small grayscale digits. Before processing camera images, validate alignment, measure performance per writer and test unseen rotations and lighting. A real review queue also needs a capacity limit and a measured cost per correction.
