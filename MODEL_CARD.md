# Model Card

## Purpose

The operational classifier routes English news headlines and short summaries
into World, Sports, Business, or Sci/Tech. It supports portfolio demonstration,
search indexing, and aggregate trend analysis.

It must not be used to infer truthfulness, political position, safety,
importance, or editorial quality.

## Training Data

Training uses the official AG News train split. The raw dataset and resulting
weights remain local because the supplied dataset documentation restricts use
to research and other non-commercial activity.

## Evaluation Protocol

Model candidates are compared on a stratified validation subset created only
from the official training split. The selected candidate is refit on the full
training split and evaluated once on the untouched official test split.
Accuracy and macro F1 are reported with per-class metrics.

The original coursework selected a scheduled multi-kernel Text CNN with 0.917
test macro F1. This repository trains a lighter operational model and documents
the accuracy-versus-cost trade-off in generated aggregate metrics.

The selected TF-IDF plus averaged SGD logistic classifier achieved 0.916
accuracy and 0.916 macro F1 on 7,600 official test examples. Class F1 scores
were 0.919 for World, 0.965 for Sports, 0.885 for Business, and 0.895 for
Sci/Tech. Its approximately 8.4 MB artifact trails the coursework CNN by only
0.001 macro F1 while requiring a substantially lighter serving environment.
The recorded local run refit in 20.6 seconds and processed the official test
set at approximately 12,200 articles per second; timings will vary by hardware.

## Human Review

Predictions below the configured confidence threshold are marked
`needs_review`. Confidence is not calibrated certainty and must not be
treated as one.

## Limitations

- AG News reflects historical English-language news and four broad topics.
- Live publishers, vocabulary, and events can drift over time.
- Feed summaries may be missing, truncated, promotional, or duplicated.
- A four-class model necessarily forces mixed-topic articles into one label.
- Source-section labels are weak monitoring signals, not ground truth.
