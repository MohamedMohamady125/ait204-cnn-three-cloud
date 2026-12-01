# Model Card: CIFAR-10 CNN Classifier

## Model details
- **Type:** Convolutional neural network image classifier, 10 classes
  (CIFAR-10: airplane, automobile, bird, cat, deer, dog, frog, horse,
  ship, truck).
- **Serving model:** the "improved" network: six convolutional layers in
  three blocks with batch normalization, a dropout-regularized
  classifier head, trained with data augmentation, weight decay, and a
  cosine learning-rate schedule.
- **Baseline:** a two-block CNN without any of those techniques, kept
  for comparison in the runs table and the Compare Models tab.
- **Developed for:** CST-435 (Search Engines and Data Mining), as a
  teaching demo of CNN behavior and Grad-CAM explainability.

## Intended use
Show a non-technical audience what a CNN attends to when it classifies
an image. It is a pedagogical tool, not a production vision system.
The central lesson: a CNN does not see the way a human does.

## Training data
CIFAR-10: 60,000 tiny (32x32) photographs, 50,000 train and 10,000
test, collected from web images. The split used here is 45,000 train /
5,000 validation / 10,000 test, seeded and reproducible.

## Evaluation
All metrics are computed on the held-out 10,000-image test split and
persisted to the Supabase `runs` table: top-1 accuracy, full confusion
matrix, and per-class precision and recall. The Streamlit app displays
these stored values; it never recomputes them.

## Explainability
Every prediction returns a Grad-CAM overlay showing which pixels
raised the predicted class score. Heat on the background rather than
the object means the model is right for the wrong reasons.

## Limitations
- Inputs are downscaled to 32x32 before classification: fine detail is
  gone before the model ever sees it. A high-resolution photo of
  anything outside the ten classes will still be forced into one of
  them, often with high confidence.
- CIFAR-10 images are web photos with their own biases of viewpoint,
  lighting, and background. Accuracy here says little about drone
  footage, medical imagery, or any other domain.
- Confidence is not calibrated truth: softmax probabilities can be
  high on inputs unlike anything seen in training.

## Privacy and data handling
Uploaded images are classified in memory and discarded. Supabase
stores only a SHA-256 hash, the dimensions, and the predicted label.
Raw pixels are never written to the database, object storage, or logs.

## Ethical considerations
Every classification, right or wrong, lands in the public Recent
Classifications wall (hash-anonymized). Nothing is cherry-picked. This
model must not be repurposed to classify images of people: it was
neither built nor evaluated for that, and such use is refused by
design, not just by policy.
