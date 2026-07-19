# Plant Disease Classification — Baseline CNN vs. Transfer Learning

Classifying 38 plant-disease categories from ~54,000 leaf images
([PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)),
comparing a **CNN trained from scratch** against a **fine-tuned ResNet50**, and analyzing
*why* the models make the errors they do using per-class metrics, confusion analysis, and
Grad-CAM explainability.

<!-- Optional: add a badge or Colab link here later -->
<!-- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](PASTE_COLAB_LINK) -->

## Results

| Model | Test Accuracy | Test Loss |
|-------|:-------------:|:---------:|
| Baseline CNN (from scratch) | 93.4% | 0.221 |
| **ResNet50 (transfer learning)** | **98.9%** | **0.037** |

Transfer learning cut the error rate by **~83%** and converged far faster — matching the
baseline's best five-epoch score within a **single** epoch.

![Learning curves](assets/comparison_curves.png)

*Left: ResNet reaches an accuracy in one epoch that the baseline never achieves in five.
Right: train vs. validation curves for overfitting inspection.*

## Key Findings

**Errors are almost entirely within-species confusions.** The most-confused class pairs are
visually similar diseases of the *same* plant (e.g. two corn leaf blights, two grape
diseases). The model never confuses a grape disease with a tomato one — evidence that it
learned robust plant-level features and only struggles on fine-grained distinctions that
challenge human experts too.

**The model looks in the right place — even when wrong.** Grad-CAM heatmaps land on the
actual diseased lesions, including on misclassified samples. The errors come from
fine-grained disease similarity, not from the model exploiting background artifacts: it
learned *where* to look correctly, and only struggled with *what* to call the most visually
similar diseases.

![Grad-CAM examples](assets/gradcam_examples.png)

## Approach

- **Data pipeline** — stratified 70/15/15 train/val/test split (preserving class
  proportions despite a 36:1 imbalance); ImageNet normalization; on-the-fly augmentation
  (random flip + rotation) on the training set only.
- **Baseline** — a 3-block convolutional network trained end-to-end with dropout, Adam,
  and `lr=1e-3`.
- **Transfer learning** — ResNet50 pretrained on ImageNet, with early layers frozen
  (feature extraction) and the final block `layer4` fine-tuned; the classifier head
  replaced for 38 classes; trained with a smaller `lr=1e-4` to adapt the pretrained
  weights gently.
- **Evaluation** — accuracy/loss on a held-out test set, per-class precision/recall/F1,
  most-confused pair analysis, and Grad-CAM explainability.

## Tech Stack

Python · PyTorch · torchvision · scikit-learn · pytorch-grad-cam · Matplotlib · NumPy

## How to Run

The project is designed for **Google Colab** with a free T4 GPU.

1. Open `notebooks/plant_disease_classification.ipynb` in Colab.
2. Set the runtime to GPU: **Runtime → Change runtime type → T4 GPU**.
3. Run the cells top to bottom. When prompted, paste your
   [Kaggle API token](https://www.kaggle.com/settings) to download the dataset.
4. (Optional) The notebook saves trained weights to Google Drive; adjust `save_dir` if you
   are not on Colab.

To run locally instead, install the dependencies and download the dataset manually:

```bash
pip install -r requirements.txt
```

## Repository Structure

```
plant-disease-classifier/
├── notebooks/
│   └── plant_disease_classification.ipynb   # full end-to-end notebook
├── assets/
│   ├── comparison_curves.png                # learning-curve comparison
│   └── gradcam_examples.png                 # Grad-CAM heatmaps
├── requirements.txt
└── README.md
```

Trained model weights (`.pth`, ~90–100 MB) are not committed to the repo. Re-run the
notebook to reproduce them, or host them via GitHub Releases / cloud storage if needed.

## Possible Extensions

- Early stopping / best-checkpoint saving (validation accuracy peaks around epoch 4).
- Progressive unfreezing of more ResNet blocks with discriminative learning rates.
- Evaluation on real-field images — PlantVillage is relatively clean, so field conditions
  with cluttered backgrounds would be substantially harder.
- Deploying the model as a REST API (a natural MLOps follow-up).

## Dataset

PlantVillage (color subset), 38 classes, 54,305 images. Available on
[Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset).
