# PawSight
## Few-Shot Canine Eye Disease Classification Using Fine-Tuned ResNet-18 and Prototype-Based Learning

PawSight is a computer vision research prototype for canine eye disease classification. It combines supervised transfer learning, normalized feature embeddings, cosine-similarity prototype classification, and Grad-CAM visualization.

### Classes
- Conjunctivitis
- Entropion
- Eyelid lump
- Healthy

### Methodology
1. Read YOLO annotations and crop the annotated eye region.
2. Group exported images by original filename and check train/test group overlap.
3. Resize to 224 × 224 and apply ImageNet normalization.
4. Fine-tune ImageNet-pretrained ResNet-18 (layer3, layer4 and classification head) for 10 epochs using Adam and cross-entropy.
5. Extract L2-normalized 512-dimensional embeddings.
6. Construct normalized class prototypes from K randomly sampled support examples per class.
7. Classify test embeddings by cosine similarity.
8. Evaluate 20 episodes per K and visualize the fine-tuned classifier with Grad-CAM.

### Dataset
[Dog Eye Problems Detection — Roboflow Universe](https://universe.roboflow.com/jonathan-chandra/dog-eye-problems-detection)

The saved notebook reports 1,857 unique training groups and 264 unique test groups, with zero filename-derived group overlap. Training groups per class: 486 conjunctivitis, 488 entropion, 504 eyelid lump, 379 healthy. Dataset files are not redistributed here.

### Experimental results
Saved notebook outputs (mean accuracy ± standard deviation, percentage points; 20 episodes per setting):

| K | Accuracy |
|---:|---:|
| 1 | 91.31% ± 0.58 |
| 5 | 91.55% ± 0.32 |
| 10 | 91.65% ± 0.51 |
| 20 | 91.46% ± 0.33 |
| 50 | 91.69% ± 0.47 |
| 100 | 91.44% ± 0.25 |
| 200 | 91.33% ± 0.11 |
| 300 | 91.33% ± 0.11 |
| 379 | 91.29% ± 0.00 |

At 50 shots, the pooled classification report gives macro precision 92.47%, macro recall 91.02%, and macro F1 91.37%.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Conjunctivitis | 94.43% | 98.53% | 96.44% |
| Entropion | 93.43% | 74.74% | 83.05% |
| Eyelid lump | 98.20% | 95.00% | 96.57% |
| Healthy | 83.84% | 95.80% | 89.42% |

### Running the experiment
Use Python with PyTorch, torchvision, NumPy, pandas, Pillow, scikit-learn, matplotlib and Jupyter. A CUDA GPU is recommended. Attach the dataset in Kaggle or adjust the DATASET path to a local dataset containing train/images, train/labels, test/images and test/labels. ImageNet weights must be available. Open [the original experiment notebook](notebooks/pawsight_experiment.ipynb) and run its cells sequentially. The notebook includes the saved Kaggle run outputs and figures.

### Limitations
- The feature extractor is supervised on the full training pool before K-shot sampling. This is K-shot prototype classification, not strict end-to-end few-shot training.
- Cropping uses ground-truth YOLO annotations, not a learned localization model.
- The same 264 test images are reused across episodes; 5,280 pooled predictions are not independent images.
- Filename-based grouping does not prove patient-level independence.
- Grad-CAM explains the supervised classifier, not directly the prototype decision.
- No clinical or external validation is established. Research use only; not a veterinary diagnostic tool.

### Future work
Evaluate strict K-shot training, frozen-backbone baselines, independent validation, automatic eye localization, patient-level splits, and improved entropion recall.

### Reproducibility
Results above are transcribed from saved notebook outputs; no independent rerun is claimed. The [original experiment notebook](notebooks/pawsight_experiment.ipynb) is included with its saved outputs. All nine K-shot accuracy and standard-deviation pairs match [the results CSV](results/few_shot_results.csv). Python syntax was checked for all code cells; this does not constitute a fresh training or evaluation run.


### Original dataset attribution
Jonathan Chandra, *Dog Eye Problems Detection Dataset*, Roboflow Universe, July 2024, CC BY 4.0. The notebook uses a Kaggle-hosted copy; the original source is [Roboflow Universe](https://universe.roboflow.com/jonathan-chandra/dog-eye-problems-detection).
