# Plant Leaf Disease Classification: Capsule Network vs MobileNetV2 vs ResNet50

Binary **healthy vs diseased** leaf classification on the
[PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset), comparing a
Capsule Network, MobileNetV2 and ResNet50 trained under the same pipeline and tested on the
same held-out images.

Built for the CSC 407 Group 22 project. See [Author and group](#author-and-group).

## Results

Test set: 7,802 images (2,161 healthy, 5,641 diseased). "Diseased" is the positive class.

| Model | Input | Init | Params | Accuracy | Macro-F1 | ROC-AUC | Test errors (FN / FP) |
|---|---|---|---|---|---|---|---|
| Capsule Network | 64×64 | from scratch | 0.90M | 99.24% | 0.9906 | 0.9993 | 59 (30 / 29) |
| MobileNetV2 | 224×224 | ImageNet | 2.23M | 99.83% | 0.9979 | 1.0000 | 13 (7 / 6) |
| **ResNet50** | 224×224 | ImageNet | 23.51M | **99.87%** | **0.9984** | 1.0000 | **10** (4 / 6) |

- **MobileNetV2 and ResNet50 are statistically tied.** McNemar's exact test on the paired test
  predictions gives p = 0.65, and MobileNetV2 has about 11× fewer parameters.
- **Both CNNs beat the Capsule Network significantly** (p < 10⁻⁸), though the setups differ
  (see [Limitations](#limitations)).
- **Training CapsNet longer helped.** Raising its budget from 10 to 30 epochs cut its test
  errors from 143 to 59. Early stopping ended that run at epoch 29, with the best epoch at 26.

![Test-set metrics by model](results/comparison/metrics_comparison.png)

![Confusion matrices, normalised by true class](results/comparison/confusion_matrices_all_models.png)

### ROC-AUC on each data split

| Model | Training | Validation | Test |
|---|---|---|---|
| Capsule Network | 0.99978 | 0.99939 | 0.99934 |
| MobileNetV2 | > 0.99999 | > 0.99999 | 0.99999 |
| ResNet50 | > 0.99999 | > 0.99999 | 0.99999 |
| CapsNet, 10-epoch baseline | 0.99845 | 0.99732 | 0.99841 |

Training images are scored without augmentation. Test AUC stays close to training AUC, so there
is little sign of overfitting on this dataset. ROC curves per model:
[CapsNet](results/models/capsnet/capsnet_roc_by_split.png),
[MobileNetV2](results/models/mobilenetv2/mobilenetv2_roc_by_split.png),
[ResNet50](results/models/resnet50/resnet50_roc_by_split.png),
[CapsNet baseline](results/models/capsnet_baseline_10ep/capsnet_baseline_10ep_roc_by_split.png).

Full write-up: [term paper](paper/Group22_PlantLeaf_TermPaper.docx) and [results report](results/Group22_PlantLeaf_Results_Report.docx). Slides: [presentation](presentation/Group22_PlantLeaf_Presentation.pptx). Per-model
metrics, predictions and curves are in [`results/`](results/).

**Trained weights** for all four models are attached to the
[v1.0 release](https://github.com/EvansYennumahDuut/plant-leaf-disease-classification/releases/tag/v1.0),
together with loading instructions and SHA-256 checksums. To test one, download it and run
`python evaluate.py --checkpoint resnet50_best.pt`.

## What makes the evaluation trustworthy

- **Split by physical leaf.** PlantVillage contains several photos of the same leaf. Using the
  dataset's `leaf-map.json`, all photos of a leaf go into the same split, so the test set has
  no near-duplicates of training images. That gives 20,015 leaf groups, none shared between
  splits.
- **Balanced 70/15/15 split.** The split is stratified on the original 38 crop/disease
  classes, saved to CSV, and reused by every model.
- **The test set is used once.** Each model's checkpoint is chosen on validation macro-F1 and
  then tested a single time.

## Project layout

```
├── data.py          dataset scan, leaf-grouped stratified split, transforms, loaders
├── models.py        CapsNet (dynamic routing + margin loss), MobileNetV2, ResNet50
├── train.py         training loop (AdamW, cosine LR, AMP, early stopping), then test
├── evaluate.py      metrics, confusion matrix, ROC curve, per-image predictions
├── compare.py       side-by-side table, AUC per split and comparison charts
├── roc_by_split.py  per-model ROC curves on the train, val and test splits
├── countimages.py   image counts per class / label
├── common.py        seeding, device selection, parameter counting
├── notebooks/
│   └── Group22_PlantLeaf_Colab.ipynb   end-to-end Colab runner (T4 GPU)
├── paper/           term paper (Word)
├── presentation/    slides with speaker notes (PowerPoint)
└── results/         final metrics, charts and report (see results/README.md)
```

## Quick start

Requires Python 3.10+ and a CUDA GPU for full-size training (CPU works with `--subset`).

```bash
pip install -r requirements.txt

# Get the colour images (~1 GB) and leaf-map.json
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git
cd PlantVillage-Dataset && git sparse-checkout set raw/color && cd ..

python train.py --model capsnet --epochs 30 --batch-size 64
python train.py --model mobilenetv2 --epochs 10 --batch-size 64
python train.py --model resnet50 --epochs 10 --batch-size 64

# ROC curves on train, val and test: one chart per model
for m in capsnet mobilenetv2 resnet50; do
  python roc_by_split.py --checkpoint runs/$m/best.pt --name $m --out runs/$m
done
python compare.py          # writes runs/comparison/

# Quick CPU smoke test on 10% of the data
python train.py --model resnet50 --subset 0.1 --img-size 128 --epochs 3
```

Each run writes `runs/<model>/` with `best.pt`, `history.json`, `training_curves.png`,
`test_metrics.json`, `classification_report.txt`, `test_predictions.csv`,
`confusion_matrix.png` and `roc_curve.png`.

**On Google Colab:** open `notebooks/Group22_PlantLeaf_Colab.ipynb`, choose a T4 GPU runtime
and run the cells in order. Results are saved to Google Drive.

## Training setup

| | Capsule Network | MobileNetV2 / ResNet50 |
|---|---|---|
| Architecture | 2 conv layers → 32×8-D primary capsules → 16-D class capsules, 3 routing iterations | torchvision backbone, new 2-class head, all layers fine-tuned |
| Loss | margin loss | cross-entropy |
| Input / LR | 64×64, 1e-3 | 224×224, 1e-4 |
| Shared | AdamW (wd 1e-4), cosine schedule, batch 64, early stopping (patience 3 on val macro-F1), seed 42 | |
| Augmentation | random resized crop (0.8–1.0), H/V flips, ±15° rotation, colour jitter | |

## Limitations

- **The comparison isn't like-for-like.** CapsNet trains from scratch on 64×64 images, while
  the CNNs start from ImageNet weights at 224×224. Part of the gap comes from input size and
  pretraining, not just architecture.
- **Lab images only.** PlantVillage shows single leaves on plain backgrounds, so expect lower
  accuracy on field photos.
- **One training run per model** (seed 42), so there's no measure of run-to-run variance.
- **`inference_ms_per_image` includes data loading.** It times the whole test loop, including
  JPEG decoding and resizing, so it reflects throughput rather than pure model latency.
- **CapsNet scores aren't calibrated probabilities.** They are normalised capsule lengths.
  ROC-AUC and the thresholded metrics are unaffected.

## Author and group

Implemented by **Evans Yennumah Duut**
([@EvansYennumahDuut](https://github.com/EvansYennumahDuut)) for the CSC 407 (AI Essentials)
Group 22 project.

Group 22 members:

- Aliyu Muhammed Kamil
- Faith Lambon Niburman
- Shaban Kwao Manoh
- Kopaal Isaac
- Evans Yennumah Duut

## Acknowledgements

- Dataset: Hughes & Salathé, *An open access repository of images on plant health to enable
  the development of mobile disease diagnostics* (2015), via
  [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset).
- Capsule Network: Sabour, Frosst & Hinton, *Dynamic Routing Between Capsules* (2017).

## License

Code: MIT (see [LICENSE](LICENSE)). The PlantVillage images are not included and keep their
original license.
