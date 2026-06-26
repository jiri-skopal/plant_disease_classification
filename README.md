# Plant Disease Classification

Image-based classification of plant leaf diseases using transfer learning on the [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) dataset. Course project (Faculty of Informatics, Masaryk University).

**Co-authors:** Hugo Hežel (učo 569015) & Dominik Liberda (učo 572264) & Matej Vadovič (učo 567809)

## Task

Given photographs of plant leaves, train a computer-vision model that recognizes the disease (or healthy state) of the plant. The goal is to compare established CNN architectures and explore a hybrid design that combines convolutional feature extraction with a Vision Transformer.

## Approach

Everything lives in a single notebook — [`project.ipynb`](project.ipynb) — from data download through training, evaluation, and model export.

| Stage | What we did |
|-------|-------------|
| **Dataset** | [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) — 38 classes, ~54k leaf images (color and segmented variants) |
| **Split** | 80 / 20 train / test; class-balanced sampling via `WeightedRandomSampler` |
| **Augmentation** | Random rotation (±90°) and random erasing on the training set |
| **Models** | VGG16 · ResNet50 · custom **ResNet50 → ViT** hybrid |
| **Metrics** | Accuracy, macro precision / recall / F1, per-class accuracy, confusion matrices |

### ResNet + ViT hybrid

The best-performing architecture pipes ResNet50 spatial features through a 1×1 projection into ViT-base patch embeddings, then classifies from the CLS token. ResNet backbone layers are mostly frozen; the last ResNet block, ViT encoder, and classifier head are fine-tuned with separate learning rates.

## Results (test set)

| Model | Accuracy |
|-------|----------|
| ResNet50 | 91.7 % |
| ResNet50 + ViT | **97.4 %** |

VGG16 experiments on both color and segmented subsets are included in the notebook for comparison. Full metric tables and confusion matrices are produced inline during evaluation.

## Getting started

### Requirements

- Python 3.10+
- CUDA-capable GPU recommended (CPU works but training is slow)
- Packages listed in [`requirements.txt`](requirements.txt)

```bash
pip install -r requirements.txt
```

Optional: install [Weights & Biases](https://wandb.ai/) (`wandb`) if you want experiment logging — the notebook supports it but runs without it.

### Run

1. Open [`project.ipynb`](project.ipynb) in Jupyter, VS Code, or [Google Colab](https://colab.research.google.com/).
2. Run cells top to bottom. The notebook downloads and extracts the PlantVillage dataset on first run (~1.5 GB).
3. Training sections can be run independently once the data loaders are set up.

Trained weights can be saved as `.pth` checkpoints at the end of the notebook (not included in this repository due to size).

## Project layout

```
.
├── project.ipynb      # Full pipeline — data, models, training, evaluation
├── requirements.txt   # Python dependencies
└── README.md
```
