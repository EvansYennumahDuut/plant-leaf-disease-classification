# Results

Final outputs of the runs summarised in the main README. The full write-up is in
[`Group22_PlantLeaf_Results_Report.docx`](Group22_PlantLeaf_Results_Report.docx).

```
results/
  Group22_PlantLeaf_Results_Report.docx
  comparison/
    model_comparison.csv / .md          side-by-side metrics table
    metrics_comparison.png              grouped bar chart
    roc_curves_all_models.png
    confusion_matrices_all_models.png
  models/
    capsnet/                            final Capsule Network (max 30 epochs)
    mobilenetv2/
    resnet50/
    capsnet_baseline_10ep/              first Capsule Network run, kept for comparison
      <model>_test_metrics.json         accuracy, macro-F1, precision, recall, ROC-AUC, confusion matrix
      <model>_classification_report.txt
      <model>_test_predictions.csv      y_true and p_diseased for every test image
      <model>_training_history.json     per-epoch loss / accuracy / val macro-F1 and run config
      <model>_training_curves.png
      <model>_confusion_matrix.png
      <model>_roc_curve.png
  data_split/
    split_color_seed42.csv              train/val/test assignment of every image (leaf-grouped)
```

Naming: lowercase snake_case, and every file starts with its model name.

The model weights (`*_best.pt`) are not in the repository. ResNet50's is about 94 MB, close to
GitHub's 100 MB file limit. Retrain them with `train.py`, or get them from the project's GitHub
Releases if they have been attached there.
