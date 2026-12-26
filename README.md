# AI Handwritten Digits Recognition

A web app that reads handwritten numbers of any length. Draw or upload 7, 42, 305 or a 50-digit number,
and two convolutional neural networks trained on MNIST tell you what it says, how confident they are,
and how likely every digit is.

On the 10,000 single MNIST test digits, accuracy is **99.57%** (average precision 99.57%, recall
99.57%, F1 99.57%). For whole numbers:

| Digits in the number | Read fully correctly, clear gaps | Read fully correctly, every digit touching |
| ---: | ---: | ---: |
| 1 | 99.0% | not applicable |
| 2 | 99.3% | 87.3% |
| 3 | 98.0% | 79.3% |
| 5 | 96.0% | 69.0% |
| 10 | 94.0% | 49.0% |

Whole numbers were built by placing MNIST test digits side by side. A number only counts as correct
when every digit is right, so long numbers are harder. Real handwriting will differ from these tests.

The trained models are included, so you can run the app straight away.

New to the topic? The [project guide](docs/PROJECT_GUIDE.md) explains every idea and file, and has 40
interview questions with answers.

## Run it on Windows with VS Code

You need 64-bit [Python](https://www.python.org/downloads/) 3.11, 3.12, 3.13 or 3.14. Open the
project folder in VS Code, then open **Terminal > New Terminal** and run
these one at a time:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/Home.py
```

The app opens at http://localhost:8501. Press `Ctrl+C` in the terminal to stop it. On macOS or Linux,
activate with `source venv/bin/activate`.

### Train the model yourself (optional)

```
python -m src.models.train
```

This downloads MNIST (11 MB) the first time, trains both models, tests them, and replaces the files in
`artifacts/`. It took about 20 minutes on 4 CPU cores. For a quick
try, add `--epochs 3`. Your scores will differ slightly from the ones above.

To repeat only the evaluation: `python -m src.models.evaluate`

### Run the tests

```
python -m pytest
```

## Pages

| Page | What you can do |
| --- | --- |
| Home | See what the app does and start |
| Draw a number | Write any number of digits, on one row or several, with a mouse or finger |
| Upload an image | Upload a PNG or JPG, or pick a sample, and see how it was split |
| Model performance | See scores, training curves, the confusion matrix and every mistake |
| Dataset explorer | Browse MNIST images with their labels |
| Prediction history | Review, download or clear your predictions |
| Any page | Switch between the light and dark theme in the sidebar |
| About the project | Read about the network and its limits |

## How it works

**Dataset.** MNIST has 60,000 training images and 10,000 test images. This project trains on 54,000
of the first group and holds back 6,000 for validation, with an equal share of each digit. The test
images are used once, after training.

**Preprocessing.** A drawing or photo is converted to grayscale, inverted if the paper is light, and
cleaned of shadows and noise. After splitting, each digit is scaled to fit a 20 x 20 box, centred by
its centre of mass on a 28 x 28 canvas, and divided by 255. This repeats how MNIST was made.

**Splitting numbers.** The ink is cut into many small pieces. Every group of neighbouring pieces is a
candidate digit. A small CNN, the digit checker, scores whether a candidate is exactly one whole digit,
and the digit CNN scores how clearly it can be read. The app keeps the best combination, so digits may
touch and there is no limit on how many there are.

**Architecture of the digit CNN.**

```
Input 28 x 28 x 1
Conv 32 (3x3, ReLU) > Conv 32 (3x3, ReLU) > MaxPool 2x2 > Dropout 25%
Conv 64 (3x3, ReLU) > Conv 64 (3x3, ReLU) > MaxPool 2x2 > Dropout 25%
Flatten > Dense 128 (ReLU) > Dropout 50% > Dense 10 (softmax)
```

**Training.** The digit CNN learns from the 54,000 MNIST images plus about 23,000 digits cut out of
practice numbers. Those numbers are built from the same 54,000 images, never from test images. Adam minimises categorical cross-entropy in batches of 128. Training images get small
random rotations, shifts and zooms. The learning rate is halved when validation loss stalls, and the
weights from the epoch with the lowest validation loss are saved.

![Training and validation accuracy and loss](artifacts/training_curves.png)

Training scores are lower than validation scores because they are measured on the altered images with
dropout switched on.

![Confusion matrix](artifacts/confusion_matrix.png)

## Project structure

```
Handwritten-digit-recognition/
    app/            Streamlit pages, shared components and fonts
    src/data/       Loading MNIST, preprocessing, and splitting numbers
    src/models/     Both CNNs, training, evaluation and prediction
    src/utils/      Image operations, settings and error types
    artifacts/      Trained models, metrics and figures
    samples/        Digits and numbers made of MNIST test digits, to try
    notebooks/      Data exploration, cell by cell
    tests/          Unit tests and page tests
    docs/           Project guide
```

## Get the code from GitHub

```
git clone https://github.com/Manisha3009/Handwritten-digit-recognition.git
cd Handwritten-digit-recognition
```

After changing something, publish it with:

```
git add .
git commit -m "Describe the change"
git push
```

The `venv` folder, `.env` and the dataset are ignored. The models total about 3 MB, far
below GitHub's limit of 100 MB per file, so commit them normally. If you later train a much larger model, use
[Git LFS](https://git-lfs.com) (`git lfs track "*.keras"`) or host it on
[Hugging Face Hub](https://huggingface.co) and download it when the app starts.

## Deploy to Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub and select **Create app**.
2. When asked if you already have an app, select **Yup, I have an app**.
3. Enter the repository `Manisha3009/Handwritten-digit-recognition`, its default branch, and the main
   file path `app/Home.py`.
4. Open **Advanced settings**, choose Python 3.12 and select **Save**. No secrets are needed.
5. Select **Deploy**. The first build takes a few minutes, because TensorFlow is large.

Every later `git push` updates the app. Linux servers automatically get the smaller CPU-only
TensorFlow from `requirements.txt`.

## Settings

All settings are optional. Copy `.env.example` to `.env` to change the model path, the confidence
below which a result is marked uncertain, or the upload limit. To allow uploads above 10 MB, also
raise `maxUploadSize` in `.streamlit/config.toml`.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| `python` is not recognised | Install Python and tick "Add python.exe to PATH", or use `py` instead of `python`. |
| "Running scripts is disabled on this system" | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. Or use a Command Prompt terminal. |
| No matching distribution found for tensorflow | Check `python --version`. You need 64-bit Python 3.11 to 3.14. |
| "DLL load failed" when TensorFlow starts | Install the [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe) and restart. |
| Installation fails because a path is too long | Move the project to a short path such as `C:\projects`, or turn on Windows long paths. |
| `No module named src` | Run the command from the project folder, the one that contains `requirements.txt`. |
| `streamlit` is not recognised | Activate the environment first, or run `python -m streamlit run app/Home.py`. |
| Port 8501 is already in use | Add `--server.port 8502`. |
| "No trained model was found" | Run `python -m src.models.train`. |
| MNIST cannot be downloaded | Check your connection. If it still fails, delete `mnist.npz` from `.keras\datasets` in your user folder. |
| TensorFlow prints messages about oneDNN or CUDA | They are harmless. The app runs on the CPU. |

## Limits

The app reads digits only. It does not understand letters, minus signs, commas or decimal points, and
will usually turn them into digits or ignore them. Leave a small gap between digits when you can,
because digits that touch are misread more often. Confidence is the models' own estimate, not a
guarantee. Clear, dark writing on plain paper works best.

## Credits

MNIST was created by Yann LeCun, Corinna Cortes and Christopher J.C. Burges. The fonts Figtree and
Bricolage Grotesque are used under the SIL Open Font License; the licences are in `app/static`.
