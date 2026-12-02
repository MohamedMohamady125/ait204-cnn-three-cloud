# Three-Cloud CNN Image Classifier (CST-435)

**Name:** Mohamed Mohamady
**Section:** CST-435, Search Engines and Data Mining Lecture & Lab
**GitHub:** https://github.com/MohamedMohamady125/ait204-cnn-three-cloud
**Streamlit Cloud URL:** https://ait204-cnn-three-cloud-jw9cb9vzytwwvvj9xnqxra.streamlit.app
**API URL (FastAPI tier):** https://api-production-7f3bbeaf.up.railway.app
**Hosting note:** The FastAPI service runs on Railway instead of Render.com. My Render account was auto-suspended at signup before any deploy; an appeal is filed. A ready `render.yaml` deploys the identical Docker service to Render once the account is restored.
**Supabase project ref:** `miegngdzxmipbnldwrbn`
**Migration:** [`db/migrations/001_init.sql`](db/migrations/001_init.sql)
**Product Presentation (video):** https://www.loom.com/share/da79958e5a61408e967bb34d8dbc606a
**Engineering Report:** in this README, [Engineering Report](#engineering-report) below
**Interactive docs:** https://api-production-7f3bbeaf.up.railway.app/docs

## Pitch: why CIFAR-10

I chose **CIFAR-10** over Fashion-MNIST. The product is pedagogy: visitors
must come away understanding that a CNN does not see the way a human does,
and that lesson needs real photographs. CIFAR-10 images are color photos of
objects in cluttered scenes, so Grad-CAM overlays show meaningful behavior
(heat on a green lawn instead of the deer lying on it). Fashion-MNIST is
grayscale clothing on a blank background; its saliency maps are almost
always "the whole garment," which teaches nothing. CIFAR-10 is also hard
enough that the gap between a plain baseline and a regularized model is
large and visible (70.8% vs 86.1% here), which makes the Compare Models tab
an honest demonstration instead of a rounding error. No template repository
URL was provided with the assignment, so the three-cloud layout was built
from scratch following the required structure.

## Architecture

```
Streamlit Cloud (ui/app.py)
   │  HTTPS multipart upload → /predict, JSON ← label + probs + Grad-CAM PNG
   ▼
FastAPI on Railway (api/main.py, api/inference.py, api/gradcam.py)
   │  service-role key: write predictions + image_metadata, read runs
   ▼
Supabase Postgres (runs, predictions, image_metadata; hashes only, never pixels)
   ▲
   └─ Streamlit "Recent Classifications": anon key, SELECT only (RLS)
```

## Repository layout

| Path | Purpose |
|---|---|
| `db/migrations/001_init.sql` | `runs`, `predictions`, `image_metadata` + read-only RLS |
| `shared/model.py` | Baseline and improved CNN architectures |
| `shared/preprocess.py` | Normalization and SHA-256 hashing shared by both tiers |
| `train/train.py` | Trains both models, exports metrics, plots, gallery |
| `train/persist_runs.py` | Writes both runs to the Supabase `runs` table |
| `api/` | FastAPI: `/predict`, `/runs`, `/predictions`, `/classes`, `/healthz`, `/version` |
| `api/gradcam.py` | Grad-CAM hooks and heatmap overlay |
| `models/` | Committed trained weights (the `runs.weights_pointer` target) |
| `ui/app.py` | Streamlit tabs: Concepts, Try It, Compare Models, Recent Classifications, Model Card |
| `tests/` | Pytest: upload smoke, Grad-CAM shape, reference regression, Supabase round-trip |
| `docs/report/` | Curves, confusion matrices, failure-case Grad-CAMs |
| `docs/gallery/` | Held-out compare gallery (6 correct + 6 incorrect) |

## Run locally

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=...
uvicorn api.main:app --reload --port 8000
# second terminal:
export API_URL=http://localhost:8000 SUPABASE_ANON_KEY=...
streamlit run ui/app.py
pytest            # round-trip test runs when SUPABASE_* vars are set
# retrain from scratch (writes models/, docs/):
python train/train.py && python train/persist_runs.py
```

---

## Engineering Report

### Quantitative analysis

Both models trained on the same budget: 15 epochs, batch size 128, Adam at
lr 0.001, on a seeded 45,000/5,000/10,000 train/validation/test split of
CIFAR-10. The baseline is two convolutional blocks with a fully connected
head and nothing else. The improved model adds five techniques: data
augmentation (random crop with padding 4 plus horizontal flip), batch
normalization after every convolution, dropout 0.3 in the head, weight
decay 5e-4, and cosine learning-rate scheduling.

**Top-1 test accuracy: baseline 70.82%, improved 86.07%.**

The training curves tell the real story. The baseline memorizes: by epoch
15 its training accuracy is 98.4% while validation accuracy stalls at
72.2%, and its validation loss climbs from 1.08 to 1.77 while training
loss falls toward zero. That widening gap is textbook overfitting. The
improved model's curves stay glued together (87.4% train, 87.2%
validation, validation loss still falling at 0.38), because augmentation
keeps showing it images it has never memorized and the regularizers punish
memorization directly.

![Baseline curves](docs/report/baseline_curves.png)
![Improved curves](docs/report/improved_curves.png)

The confusion matrices below show where the remaining errors live. For the
baseline, the worst cell block is the animal cluster: cat precision is
0.484, meaning more than half of everything it calls "cat" is not a cat,
and cats leak into dog, deer, and frog. The improved model lifts every
class: cat precision rises to 0.756 and recall to 0.708, still the hardest
class, while vehicles are nearly solved (automobile 0.929/0.944, ship
0.917/0.922, truck 0.909/0.917 precision/recall). The full per-class
precision and recall for both models is persisted in the Supabase `runs`
rows and in [`docs/report/metrics.json`](docs/report/metrics.json);
headline pairs: baseline airplane 0.791/0.645, bird 0.619/0.621, deer
0.720/0.608, frog 0.802/0.766, horse 0.788/0.753; improved airplane
0.871/0.858, bird 0.806/0.796, deer 0.825/0.884, frog 0.895/0.908, horse
0.901/0.877.

![Baseline confusion](docs/report/baseline_confusion.png)
![Improved confusion](docs/report/improved_confusion.png)

### Qualitative analysis: what Grad-CAM reveals

The overlays show the two models attend differently. The baseline's heat
is diffuse and often sits on textures; the improved model's heat is
tighter and more object-centered, which matches its three pooling stages
and larger receptive field. Two failures, argued from the saliency maps:

**Deer in grass, both models answer frog** (`docs/gallery/test_2128.png`).
A fawn lies curled in bright green grass. The Grad-CAM for both models
spreads across the green texture rather than the animal's body; the
baseline says frog at 99.4% confidence, the improved model says frog at
only 49.5%. This is primarily a **dataset failure**: CIFAR-10 frogs sit in
green vegetation so consistently that green texture became the frog
feature. The improved model's low confidence shows regularization weakened
the shortcut but could not remove what the data itself teaches.

**Dark eagle, improved model answers cat** (`docs/gallery/test_118.png`).
A dark bird perches against a near-black background. Interestingly the
baseline gets this right (bird, 93.4%). The improved model's heatmap
concentrates on the lower body and perch, a rounded dark silhouette, and
answers cat at 57%. This one is a **model failure**: the information to
answer correctly is in the image (the baseline found it), but the improved
model's attention landed on a shape fragment that matches sitting cats.
Augmentation crops may have taught it to classify from partial
silhouettes, which usually helps and here hurts.

### Ethical reflection

Classifiers from this family cause real harm when the cost of an error is
asymmetric and the subject cannot contest it: medical triage (a missed
finding delays care), content moderation (false positives silence people
at scale), and surveillance (misidentification becomes an accusation).
Two safeguards a responsible team would ship first: **a human-in-the-loop
threshold**, where predictions below a calibrated confidence are routed to
a person instead of acted on automatically, and **per-group error
auditing**, publishing per-class and per-subgroup false positive and false
negative rates before deployment, exactly the per-class tables above, so
failure is measured where it lands rather than averaged away. By design
this system **does not log raw images to Supabase**: only a SHA-256 hash,
width, height, and the predicted label are stored. Pixels are the
sensitive part of an image, hashes identify repeats without revealing
content, and a public "Recent Classifications" wall must not become a
public archive of whatever visitors uploaded.

### Worldview reflection

"So God created man in his own image" (Genesis 1:27, ESV). A classifier
pointed at people is an exercise of power over image-bearers, and the
power lands on the person photographed, not the person deploying it. I
would refuse to build a version of this model for facial recognition in
surveillance, scoring people for watchlists. The refusal is part of the
engineering, not separate from it: this repo already encodes it. The
schema stores hashes instead of faces, the model card states the people
restriction, and the training set contains no human identity classes.
Ethics that lives only in a policy document can be deleted by whoever
inherits the code; ethics built into the schema, the data choices, and
the published limitations has to be deliberately re-engineered away, and
that friction is the point.

*(Report word count: ~860)*

## Tests

```bash
pytest tests/ -v
```

- `test_predict_smoke.py`: multipart upload smoke test for `/predict` (plus non-image and empty-upload rejection)
- `test_gradcam_shape.py`: the Grad-CAM overlay matches the input image dimensions (three sizes)
- `test_regression_reference.py`: fixed reference image keeps its prediction (label, probability, hash)
- `test_supabase_roundtrip.py`: `/predict` logs a `predictions` row joined to a real `runs` row, then cleans up

## Individual contribution evidence

Completed as a solo submission; every task below is my own work.

- Chose CIFAR-10 and wrote the pitch justifying it
- Authored and applied the SQL migration (`runs`, `predictions`, `image_metadata`, RLS)
- Implemented the baseline CNN (two conv blocks) and trained it without augmentation
- Implemented the improved CNN with five techniques (augmentation, batch norm, dropout, weight decay, LR scheduling) under the same compute budget
- Built the FastAPI backend: `/predict` multipart with Grad-CAM PNG, `/runs`, `/predictions` joined to runs, `/classes`, `/healthz`, `/version`, tagged OpenAPI docs
- Implemented Grad-CAM from scratch (forward/backward hooks, heatmap overlay)
- Built the Streamlit frontend: Concepts (convolution, receptive field, Grad-CAM derivations in LaTeX), Try It, Compare Models gallery, Recent Classifications with histogram and run drill-down, Model Card
- Wrote all four pytest tests and the reference fixture
- Persisted both training runs with full metrics to Supabase
- Deployed all three clouds (Streamlit Cloud, Railway API, Supabase) and verified end to end
- Wrote the engineering report, model card, and this README
- Recorded the product presentation video
