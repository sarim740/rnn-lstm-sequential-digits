# Sequential digits — RNN vs LSTM

Deep Learning 6A & 6B · Assignment 3, Part B
[Open the live demo](https://digit-sequence-lab-6ab-261215.sarimpoint.chatgpt.site) · [Report](Report.pdf) · [Presentation](Presentation.mp4)


Download [index.html](index.html) and open it locally in a browser. The embedded JavaScript runs both trained networks on the selected image. Click **Find disagreement** to jump to the next example with different predictions. Bar heights show softmax probabilities. The label comes from the dataset and is never an input to either model.

## Results

| Model | Test accuracy | Macro F1 | Cross-entropy | Parameters | Training time |
|---|---:|---:|---:|---:|---:|
| Tanh RNN | 96.67% | 0.9664 | 0.0967 | 1,642 | 2.864 s |
| LSTM | 97.22% | 0.9719 | 0.1061 | 5,578 | 8.443 s |

The LSTM got two additional digits right. The RNN trained faster and achieved lower loss. This is a single run on short spatial sequences with equal hidden widths and unequal parameter counts.

## Reproduce

Use Python 3.12 in a fresh virtual environment. From this directory run

    python -m pip install -r requirements.txt
    python verify.py

To retrain, overwrite results.json and rebuild the standalone demo, run

    python train.py
    python verify.py
    python build.py

Training uses the [scikit-learn Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Each input has eight ordered rows with eight features each. See [Report.pdf](Report.pdf) for splits, optimizer, validation curves and error analysis. The JSON includes validation and training histories, confusion matrices (actual rows, predicted columns), weights, predictions and test indices. Timings vary by hardware. The report, video and demo footer describe the original run.

[Presentation video](Presentation.mp4) · [Transcript](Narration.txt)
