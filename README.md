BiGRU vs BiLSTM in a CRNN for Offline Handwriting Recognition

Does a bidirectional GRU match a bidirectional LSTM at the same parameter budget, and does any advantage depend on model capacity? This project studies that question with a CNN + bidirectional RNN + CTC recognizer on IAM line images.

Status: work in progress. The final experiments are not finished. The web app, prediction and calibration scripts and old smoke test currently fail to import.

Study design
Variants: CNN only, BiGRU on raw pixels, CNN + BiGRU and CNN + BiLSTM.
Budgets: about 0.5M, 1M, 2M and 4M parameters. The CNN alone has about 0.96M, so only 2M and 4M give a meaningful RNN comparison.
Dataset: Teklia/IAM-line, with 6,482 training, 976 validation and 2,915 test lines.
Training: AdamW, learning rate 1e-3, batch size 32, 30 epochs, five seeds.
Metrics: character error rate (CER) and word error rate (WER), with greedy decoding. Latency measurement is planned.
Setup

Use Python 3.12 or newer. Install the packages in requirements.txt, plus opencv-python. A CUDA GPU is recommended. The experiment scripts are in research/.

Preliminary result

One 1M-budget BiGRU run reached 21.44% test CER and 56.58% WER. It is a pipeline check, not a final result.

Earlier work

Character classification on EMNIST ByClass reached 78.83% accuracy with HOG + SVM and 87.33% with an SE-ResNet. See the paper for details.

To do
Fix the broken imports and add OpenCV to the requirements
Make the CNN width configurable
Run the full experiment grid
Add latency measurements, statistical tests and figures
License

MIT. See LICENSE. The IAM dataset has its own terms of use.
