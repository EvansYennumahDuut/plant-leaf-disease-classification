# Results

Final outputs of the runs summarised in the main README. The full write-up is in
[`Group22_PlantLeaf_Results_Report.docx`](Group22_PlantLeaf_Results_Report.docx).

```
results/
  Group22_PlantLeaf_Results_Report.docx
  comparison/
    model_comparison.csv / .md          side-by-side metrics table
    roc_auc_by_split.csv                ROC-AUC of every model on train, val and test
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
      <model>_train_predictions.csv     same for the training images (no augmentation)
      <model>_val_predictions.csv       same for the validation images
      <model>_training_history.json     per-epoch loss / accuracy / val macro-F1 and run config
      <model>_training_curves.png
      <model>_confusion_matrix.png
      <model>_roc_curve.png             test set only
      <model>_roc_by_split.png          train, val and test, one panel each
  data_split/
    split_color_seed42.csv              train/val/test assignment of every image (leaf-grouped)
```

Naming: lowercase snake_case, and every file starts with its model name.

The model weights (`*_best.pt`) are not in the repository itself. Download them from the
[v1.0 release](https://github.com/EvansYennumahDuut/plant-leaf-disease-classification/releases/tag/v1.0).
