# GPR pavement defect detection

Source code for the technical validation of a GPR pavement defect dataset.

Train with `python -m gpr_public.train --help`. Supply separate training and
validation ID lists, the model configuration in `configs/`, a trusted COCO
checkpoint, and a new output directory. Run once per seed. The training
command writes the best validation checkpoint to the output directory.

Faster R-CNN expects the official torchvision COCO V1 state dictionary.
YOLOv8s expects the official Ultralytics checkpoint.

Export predictions with `python -m gpr_public.predict --help`. Run once for
validation IDs and once for test IDs using the same selected checkpoint.
The CSV files use original waveform coordinates and can be read with
`gpr_public.metrics.read_predictions`.

Evaluate one run with `python -m gpr_public.metrics --help`. Supply the
validation and test ID lists and prediction CSVs, along with the data root
and a new JSON output path. T-Recall uses the threshold that maximizes
pooled tolerance F1 on validation. Scores are on the 0–1 scale.
