# Project guide

How the project works, explained from the ground up, with interview questions at the end.

- [Part 1: The ideas](#part-1-the-ideas)
- [Part 2: Architecture](#part-2-architecture)
- [Part 3: Every folder and file](#part-3-every-folder-and-file)
- [Part 4: Python concepts used](#part-4-python-concepts-used)
- [Part 5: 30 technical interview questions](#part-5-30-technical-interview-questions)
- [Part 6: 10 questions about this project](#part-6-10-questions-about-this-project)

## Part 1: The ideas

### 1. What is handwritten digit recognition?

It is the task of looking at a picture of a handwritten digit and deciding which digit, 0 to 9, it
shows. It is hard to write rules for, because everyone writes differently. Instead of rules, we show
a program many labelled examples and let it learn the patterns. Banks use it to read cheques and
postal services use it to read postcodes.

### 2. What is the MNIST dataset?

MNIST is a public collection of 70,000 labelled digits written by several hundred people: 60,000 for
training and 10,000 for testing. Each image is 28 x 28 pixels in grayscale, with a white digit on
black. The digit is fitted into a 20 x 20 box and centred by its centre of mass.

### 3. What is a CNN?

A convolutional neural network is a neural network designed for images. Its first layers slide small
filters over the picture to find simple features such as edges. Later layers combine those into
curves, loops and whole shapes. The final layers use the shapes to choose a class. The filters are
not designed by hand; training finds them.

### 4. Why is a CNN suitable for image recognition?

- **It looks at neighbourhoods.** Nearby pixels belong together, and a small filter uses that.
- **It reuses its filters.** The same edge detector works everywhere in the image, so the network
  needs far fewer weights than one that connects every pixel to every neuron.
- **It tolerates movement.** A feature is still found when the digit moves a little.
- **It builds up detail.** Edges become strokes, and strokes become digits.

### 5. What is convolution?

A small grid of weights, here 3 x 3, slides over the image. At each position the weights are
multiplied with the pixels beneath them and added up. The results form a new image called a feature
map, which is bright wherever the pattern was found. For example, this filter responds to vertical
edges:

```
-1  0  1
-1  0  1
-1  0  1
```

### 6. What is pooling?

Pooling shrinks a feature map. Max pooling with a 2 x 2 window keeps the largest value in each block
of four, so 28 x 28 becomes 14 x 14. This cuts the amount of work and makes the exact position of a
feature matter less.

### 7. What is ReLU?

ReLU is the function `max(0, x)`: negative numbers become 0 and positive numbers stay the same.
Without a non-linear step like this, any stack of layers would behave like one single linear layer.
ReLU is also quick to compute and helps gradients stay strong in deep networks.

### 8. What is softmax?

Softmax turns the ten raw scores of the last layer into ten positive numbers that add up to 1:

```
softmax(z_i) = exp(z_i) / (exp(z_0) + exp(z_1) + ... + exp(z_9))
```

The largest score gets the largest share. The app shows that share as the confidence.

### 9. What is image preprocessing?

Preprocessing turns any input into the format the model learned from. A photo of a digit on paper
looks nothing like an MNIST image, so without this step even an excellent model fails. The app's
steps, in order:

1. Convert to grayscale, and place transparent images on a visible background.
2. Shrink very large images to at most 640 pixels.
3. Check whether the border is light or dark, and invert if needed, so ink is bright on black.
4. Subtract the paper, which removes shadows.
5. Smooth out noise.
6. Find the ink with Otsu's threshold and drop small specks.
7. Split the ink into digits (see Part 2), then crop to each digit and stretch the contrast.
8. Thicken very thin pen lines.
9. Resize so the longest side is 20 pixels, keeping the proportions.
10. Centre by centre of mass on a 28 x 28 canvas.
11. Divide by 255, so values run from 0 to 1.

### 10. How does model training work?

1. Take a batch of 128 images and predict their digits.
2. Measure how wrong the predictions are with a loss function, here categorical cross-entropy.
3. Work out how each weight affected the loss. This is backpropagation.
4. Move each weight a little in the direction that lowers the loss. Adam decides how far.
5. Repeat for every batch. One pass over all images is an epoch.

After each epoch the model is scored on 6,000 validation images it does not learn from. When the
validation loss stops improving, the learning rate is halved, and later training stops. The weights
from the best epoch are kept.

### 11. How does prediction work?

The image is cleaned and split into digits. Each digit image passes through the layers once, with
dropout switched off. The output is ten probabilities per digit. The position of the largest one is
the predicted digit and its value is the confidence. The digits are then written side by side to form
the number. Its confidence is the digits' confidences multiplied together. No weights change.

### 12. How is accuracy calculated?

`accuracy = correct predictions / all predictions`. If 9,900 of 10,000 test images are right, the
accuracy is 99%. It must be measured on images the model never trained on. Otherwise it could simply
have memorised the answers.

### 13. What is a confusion matrix?

A table with true digits as rows and predicted digits as columns. Correct answers lie on the
diagonal. Every other cell counts one kind of mistake, such as "a 4 read as a 9". Accuracy says how
often the model is wrong; the confusion matrix says how.

### 14. How does Streamlit communicate with the Python model?

Both run in the same Python program, so there is no separate API between them.

1. The browser shows the page and sends events, such as a drawing or a click, over a WebSocket.
2. Streamlit runs the page's script again from top to bottom with the new values.
3. The script calls `read_numbers(models, image)`, an ordinary Python function.
4. Streamlit sends the changed parts of the page back to the browser.

`st.cache_resource` keeps the loaded models in memory between runs, and `st.session_state` keeps each
visitor's results and history.

### 15. How do I deploy the application?

Push the project to GitHub, then create an app at [share.streamlit.io](https://share.streamlit.io)
with `app/Home.py` as the main file. The [README](../README.md#deploy-to-streamlit-community-cloud)
has the exact steps.

## Part 2: Architecture

```
TRAINING (once, on your computer)

  MNIST -> load_dataset.py -> preprocess.py -> train.py -> digit_cnn.keras
           split 54k/6k/10k   normalize        CNN + fit      |
                                                              v
  synthetic.py -> segment.py -> train_checker.py -> digit_checker.keras
  makes numbers   makes pieces  small CNN + fit               |
                                                              v
                                               evaluate.py -> metrics.json, figures

PREDICTION (every time, in the app)

  canvas or upload -> image_utils.py -> segment.py -> preprocess.py -> predict.py -> result
                      read and clean    split         28x28x1, 0-1     both CNNs     -> history
```

### How a number of any length is split

Splitting is the hard part, because people write digits that touch and digits with loose strokes.

1. **Rows.** Shapes at the same height form a row, so several numbers can be written on one page.
2. **Pieces.** Every wide shape is cut from top to bottom along paths that cross as little ink as
   possible. There are too many cuts on purpose. A 0 may be cut in three pieces.
3. **Candidates.** Every run of neighbouring pieces that is not too wide could be a digit.
4. **Scores.** The digit checker gives the chance that a candidate is exactly one whole digit. The
   digit CNN gives its highest probability. Together they score the candidate.
5. **Best path.** Dynamic programming finds the set of candidates that uses every piece once and has
   the best total. Nothing limits how many digits that may be.

The digit checker is needed because softmax always shares 100% among 0 to 9. Shown half of an 8, the
digit CNN may answer "3" with high confidence. The checker learned from thousands of numbers built
out of MNIST training digits. We placed those digits, so we know which pieces belong together.

### The digit network

| Layer | Output shape | Weights |
| --- | --- | ---: |
| Input | 28 x 28 x 1 | 0 |
| Conv2D, 32 filters, 3 x 3, ReLU | 28 x 28 x 32 | 320 |
| Conv2D, 32 filters, 3 x 3, ReLU | 28 x 28 x 32 | 9,248 |
| MaxPooling2D, then Dropout 25% | 14 x 14 x 32 | 0 |
| Conv2D, 64 filters, 3 x 3, ReLU | 14 x 14 x 64 | 18,496 |
| Conv2D, 64 filters, 3 x 3, ReLU | 14 x 14 x 64 | 36,928 |
| MaxPooling2D, then Dropout 25% | 7 x 7 x 64 | 0 |
| Flatten | 3,136 | 0 |
| Dense, 128 neurons, ReLU, then Dropout 50% | 128 | 401,536 |
| Dense, 10 neurons, softmax | 10 | 1,290 |
| **Total** | | **467,818** |

`src/` knows nothing about Streamlit. `app/` only displays things and calls `src/`. That is why the
same code can be trained from a terminal, tested by pytest and used by the website.

## Part 3: Every folder and file

### `app/`: the website

| File | What it does |
| --- | --- |
| `Home.py` | Start page and entry point: introduction, steps, start button, measured results |
| `pages/1_Digit_Recognition.py` | Canvas, Predict, Clear and Add a row buttons, result |
| `pages/2_Upload_Image.py` | File upload or sample, preview, result |
| `pages/3_Model_Performance.py` | Scores for digits and whole numbers, training curves, confusion matrix, report, mistakes |
| `pages/4_Dataset_Explorer.py` | MNIST samples with labels, class counts, pixel values |
| `pages/5_Prediction_History.py` | Table of predictions, CSV download, clear option |
| `pages/6_About_Project.py` | Network summary, limits, technology |
| `components/ui.py` | Page setup, all CSS, cards, tiles, digit grids, friendly error messages |
| `components/theme.py` | The colours of the light and dark theme |
| `components/theme_switch.py` | The Light and Dark buttons |
| `components/sidebar.py` | The navigation |
| `components/canvas.py` | Wraps the drawing canvas; clearing gives it a new key |
| `components/charts.py` | Every Plotly chart, in one shared style |
| `components/recognition.py` | Caches the models, stores history, draws the results |
| `components/dataset.py` | Caches MNIST for the pages that show it |
| `static/` | The two fonts and their licences |

### `src/`: the machine learning

| File | What it does |
| --- | --- |
| `data/load_dataset.py` | Downloads MNIST, makes the training, validation and test split, picks samples |
| `data/segment.py` | Cuts ink into pieces, lists candidate digits, finds the best combination |
| `data/synthetic.py` | Builds pictures of longer numbers from MNIST digits, for training and testing |
| `data/preprocess.py` | Runs the preprocessing steps in order, normalizes pixels, prepares labels |
| `models/cnn_model.py` | Defines both CNNs, the loss and optimizer, and the random augmentation |
| `models/train.py` | Trains, keeps the best epoch, saves the model and history, starts evaluation |
| `models/train_checker.py` | Trains the digit checker on pieces of built-up numbers |
| `models/evaluate.py` | Calculates every score on the test set and saves the figures |
| `models/predict.py` | Loads both models and reads numbers of any length |
| `utils/image_utils.py` | One function per image step: read, invert, clean, crop, resize, centre |
| `utils/helpers.py` | Paths, settings from `.env`, the app's error classes, JSON files |

### Everything else

| Path | What it is |
| --- | --- |
| `artifacts/digit_cnn.keras` | The trained digit model |
| `artifacts/digit_checker.keras` | The trained digit checker |
| `artifacts/training_history.json` | Accuracy and loss for every epoch |
| `artifacts/metrics.json` | Test scores, confusion matrix, report and list of mistakes |
| `artifacts/*.png` | Training curves and confusion matrix as pictures |
| `samples/` | Single digits and longer numbers made of MNIST test digits, to try on the upload page |
| `notebooks/exploration.py` | A cell-by-cell look at the data and preprocessing |
| `tests/test_preprocessing.py` | Reading, colours, noise, resizing, normalization, bad files |
| `tests/test_segment.py` | Rows, order, cutting touching shapes, best path |
| `tests/test_prediction.py` | Model loading, numbers of 1 to 50 digits, probabilities |
| `tests/test_app.py` | Opens the pages and follows a prediction into the history |
| `.streamlit/config.toml` | Theme, fonts and upload limit |
| `.env.example` | Optional settings with explanations |
| `requirements.txt` | The packages to install |

## Part 4: Python concepts used

| Concept | Where to see it |
| --- | --- |
| **Dataclasses** hold related values with little code | `DigitReading` in `predict.py`, `ProcessedImage` in `preprocess.py` |
| **Properties** look like values but are calculated | `NumberReading.text` in `predict.py` |
| **Custom exceptions** separate expected problems from bugs | `DigitAppError` and its children in `helpers.py` |
| **Exception chaining** (`raise ... from error`) keeps the original cause | `read_image_bytes` in `image_utils.py` |
| **Context managers** wrap a block of code | `friendly_errors()` in `ui.py` |
| **Decorators** add behaviour to a function | `@st.cache_resource` in `recognition.py` |
| **Type hints** document what goes in and out | Every function |
| **`pathlib`** handles paths on Windows and Linux alike | `helpers.py` |
| **NumPy vectorization** works on whole arrays without loops | `center_on_canvas` in `image_utils.py` |
| **Modules run with `python -m`** can import the project's packages | `train.py` |
| **Pytest fixtures and parametrization** share setup and repeat a test | `test_prediction.py` |

## Part 5: 30 technical interview questions

**1. What is the difference between AI, machine learning and deep learning?**
AI is the broad goal of making machines do tasks that need intelligence. Machine learning is a way
to reach it by learning from data. Deep learning is machine learning with many-layered neural
networks.

**2. What is supervised learning?**
Learning from examples that come with the right answer. MNIST is supervised because every image has
a label.

**3. Is digit recognition classification or regression?**
Classification, because the answer is one of ten categories. Regression predicts a quantity. Digits
look like numbers, but here an 8 is not "more" than a 3.

**4. What does a neuron compute?**
A weighted sum of its inputs plus a bias, passed through an activation function.

**5. Why do networks need activation functions?**
Without them, several linear layers collapse into one linear layer, which cannot learn curved
decision boundaries.

**6. What are a filter, a stride and padding?**
A filter is the small grid of learned weights. The stride is how far it moves each step. Padding
adds a border, so the output can keep the input's size.

**7. How do you calculate the output size of a convolution?**
`(input - filter + 2 x padding) / stride + 1`, rounded down. For 28 pixels, a 3 x 3 filter, padding 1
and stride 1: `(28 - 3 + 2) / 1 + 1 = 28`.

**8. How many weights does a Conv2D layer have?**
`(filter height x filter width x input channels + 1) x filters`. With 32 filters of 3 x 3 on one
channel: `(3 x 3 x 1 + 1) x 32 = 320`.

**9. What is weight sharing?**
A filter uses the same weights at every position. It keeps the network small and lets it find a
feature anywhere.

**10. What is a receptive field?**
The part of the input that can affect one output value. It grows with depth, so deeper layers see
larger shapes. Two stacked 3 x 3 convolutions see a 5 x 5 area.

**11. What is the difference between max pooling and average pooling?**
Max pooling keeps the strongest response in each window. Average pooling keeps the mean, which is
smoother. Max pooling suits questions like "is this stroke here?".

**12. What does Flatten do?**
It turns a stack of feature maps into one long vector so a dense layer can read it. It has no
weights.

**13. Why use softmax and not sigmoid in the output layer?**
A digit belongs to exactly one class. Softmax makes the classes compete and add up to 1. Sigmoid
scores each class separately, which suits images that can have several labels.

**14. What is categorical cross-entropy?**
The negative logarithm of the probability given to the correct class. It is close to 0 for a
confident right answer and very large for a confident wrong one.

**15. What is the difference between categorical and sparse categorical cross-entropy?**
The formula is the same. The first expects one-hot labels, the second expects integers.

**16. What is backpropagation?**
Applying the chain rule from the loss backwards through the layers to find how each weight affects
the loss.

**17. What is gradient descent?**
Repeatedly moving the weights a small step against the gradient, so the loss goes down. With
mini-batches, each step uses only a few examples.

**18. What is Adam?**
An optimizer that keeps running averages of the gradients and their squares, and uses them to adapt
the step size for each weight. It usually works well without much tuning.

**19. What happens if the learning rate is too high or too low?**
Too high, and the loss jumps around or grows. Too low, and training is slow or gets stuck.

**20. What are an epoch, a batch and an iteration?**
An epoch is one pass over the training data. A batch is the group of examples used for one update.
An iteration is one update.

**21. What is overfitting, and how do you spot it?**
The model memorises training examples and does worse on new ones. Training loss keeps falling while
validation loss rises.

**22. How can you reduce overfitting?**
More data, data augmentation, dropout, weight decay, early stopping or a smaller model.

**23. How does dropout work?**
During training it randomly sets a share of the values to zero and scales up the rest, so the network
cannot depend on any single neuron. It is off during prediction.

**24. What is data augmentation?**
Making altered copies of training examples that keep the same label, such as small rotations. Flips
are wrong for digits, because the result is no longer the same digit.

**25. What does batch normalization do?**
It rescales a layer's values within each batch, which often makes training faster and steadier. This
project does not need it, because the network is shallow and trains well without it.

**26. Why do we need training, validation and test sets?**
Training data adjusts the weights. Validation data guides choices such as when to stop. Test data is
used once at the end. If you make choices using the test set, its score becomes too optimistic.

**27. What is data leakage?**
Information from the test data reaching the training process. Examples are duplicates in both sets,
or preprocessing values calculated on all data together.

**28. What are precision, recall and F1?**
Precision is `TP / (TP + FP)`: how many of the positive answers are right. Recall is
`TP / (TP + FN)`: how many of the real positives are found. F1 is their harmonic mean.

**29. When is accuracy misleading?**
When classes are unbalanced. If 99% of emails are not spam, always answering "not spam" is 99%
accurate and useless.

**30. Why might a model do well on the test set but badly in real use?**
Real data differs from the test data. This is called distribution shift. Photos have shadows, other
pens and other positions, so preprocessing and testing on real input matter.

## Part 6: 10 questions about this project

**1. How do you make a user's drawing match MNIST?**
The app repeats how MNIST was made: bright ink on black, the longest side scaled to 20 pixels, then
centred by centre of mass in 28 x 28. Training images and user images also share the same
`normalize_pixels` function, so the number range cannot differ.

**2. How do you handle both black-on-white and white-on-black?**
The border of the picture is nearly always paper. If its median brightness is above the midpoint
between the darkest and lightest parts, the paper is light and the image is inverted. A test checks
that both versions give identical pixels.

**3. How do you handle shadows in photos?**
A morphological opening with a window wider than any stroke erases the ink and leaves an estimate of
the paper. Subtracting it leaves mostly ink. Otsu's method then finds the threshold.

**4. Why is training accuracy lower than validation accuracy in your charts?**
Training accuracy is measured on augmented images with dropout on. Validation uses clean images and
the whole network. It is an easier test, not a mistake.

**5. How did you choose which weights to save?**
`EarlyStopping` watches validation loss and restores the best epoch's weights. The test set plays no
part in the choice.

**6. Why is the saved model so small?**
It has 467,818 weights of 4 bytes each, about 1.9 MB. The weights are copied into an uncompiled model
before saving, which leaves out Adam's stored averages. Those would make the file about three times
as large and are only needed to continue training.

**7. How do you know the preprocessing does not hurt accuracy?**
`evaluate.py` enlarges and inverts all 10,000 test images, sends them through the full app pipeline
and scores the result. It is saved as `pipeline_accuracy` next to the normal test accuracy.

**8. What happens if someone uploads a letter or a cat?**
The model still answers with a digit, because softmax must share 100% among ten classes. The app
marks answers below 60% confidence as uncertain, but some nonsense still scores high. A real fix is
to train with an extra "not a digit" class or to add out-of-distribution detection.

**9. How do you keep the app fast, and visitors separate?**
`st.cache_resource` loads the model once for everyone. Results and history are kept in
`st.session_state`, which is separate for every browser session.

**10. How do you read a number with any number of digits, and how would you improve it?**
The ink is cut into many small pieces, every possible grouping is scored by two networks, and dynamic
programming picks the best grouping. The length is never fixed. To improve it, collect real drawings
with permission and train on them, try a sequence model such as a CNN with CTC loss, calibrate the
confidence values, and convert the models to LiteRT so the app needs less memory.
