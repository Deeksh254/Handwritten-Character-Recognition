# Legacy material

Everything here is archived material from before the research pipeline. Nothing in
this folder is imported by `research/` or by `hcr/crnn.py` and `hcr/datasets/`.

| Path | What it is |
|---|---|
| `Handwritten_Character_Recognition_Research_Paper.pdf` | Earlier paper (pre-research-pipeline). |
| `app.py` | Old Gradio demo. Not maintained; removed from the research workflow. |
| `smoke_test.py` | Old smoke checks for the CharCNN/CRNN/HOG/TrOCR code; they import modules that now live under `legacy/` or were removed. |
| `charcnn/data.py` | MNIST/EMNIST loading and augmentation (old character pipeline). |
| `charcnn/model.py`, `train.py`, `evaluate.py` | Old SE-ResNet CharCNN baseline. |
| `charcnn/predict.py`, `preprocess.py`, `calibrate_char.py` | Old character CLI, OpenCV preprocessing and calibration. |
| `hog_svm/train_hog_svm.py` | Old HOG + linear SVM benchmark. |
| `synthetic_data/compare_crnn.py` | Old synthetic EMNIST-word BiLSTM/BiGRU comparison. |
| `trocr/evaluate_htr.py`, `htr.py`, `train_htr.py` | Old TrOCR line-recognition baselines. |

The old checkpoint `runs/crnn/best.pt` and the benchmark files under
`runs/benchmarks/` are no longer tracked in Git. They stay on your disk (the `runs/`
folder is ignored), so nothing is deleted.
