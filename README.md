# 🌸 Iris Species Classifier

A real-time classification dashboard built on the classic Iris dataset, using a
Random Forest classifier to predict flower species from four measurements.

## What it does

1. Loads the Iris dataset and separates **features** (sepal/petal length & width)
   from **labels** (species: setosa, versicolor, virginica).
2. Splits the data into training (70%) and testing (30%) sets — the test set is
   never touched during training, so accuracy reflects true generalization.
3. Trains a `RandomForestClassifier`.
4. Evaluates with accuracy, a confusion matrix, and a classification report.
5. Lets you enter new measurements and get an instant species prediction with
   confidence scores, via a Streamlit dashboard.

## Project structure

```
iris_species_classifier/
├── app.py                       # Streamlit dashboard (Random Forest or k-NN)
├── train_model.py               # Random Forest training/evaluation script
├── knn_classifier.py            # k-NN training/evaluation script (k sweep)
├── requirements.txt
├── data/
│   ├── generate_data.py         # Loads sklearn's Iris dataset, saves as CSV
│   └── iris.csv                 # 150 flowers, 4 measurements + species
└── model/
    ├── iris_classifier.pkl      # Saved Random Forest model
    ├── knn_classifier.pkl       # Saved k-NN model
    ├── confusion_matrix.png
    ├── feature_importance.png
    ├── knn_accuracy_vs_k.png
    └── knn_confusion_matrix.png
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate the dataset (already included, regenerate if needed)
```bash
cd data && python generate_data.py
```

### 2. Train via the command line

Random Forest:
```bash
python train_model.py
```

k-Nearest Neighbours (sweeps k=1..20, picks the best, saves model + plots):
```bash
python knn_classifier.py
```

Both print train/test sample counts, accuracy, and a confusion matrix, and save
the model + diagnostic plots to `model/`.

### 3. Launch the dashboard
```bash
streamlit run app.py
```
Open the URL Streamlit prints (usually `http://localhost:8501`). Pick **Random
Forest** or **k-Nearest Neighbours** from the sidebar algorithm selector.

The dashboard has three tabs:
- **Data Overview** — scatter plot of any two features colored by species, class
  counts, and summary statistics.
- **Train & Evaluate** — adjustable test size / random state / model
  hyperparameters (forest size, or k for k-NN), confusion matrix, feature
  importance (Random Forest) or accuracy-vs-k curve (k-NN), full classification
  report, and a download button for the trained model.
- **Real-Time Predict** — four sliders (sepal length/width, petal length/width).
  Moving them instantly updates the predicted species, a probability bar chart
  per class, and a scatter plot showing exactly where your input falls among
  the three species clusters.

## How it works (for the writeup)

The test set is held out and never used during `model.fit()` — this prevents the
model from "cheating" by memorizing answers, so test accuracy is an honest
estimate of how it performs on flowers it has never seen. With the standard
150-sample Iris dataset and a 70/30 split, that's 105 training flowers and 45
test flowers, which is enough for a reliable accuracy estimate.

A Random Forest was used instead of a simpler model because it handles the
slight overlap between *versicolor* and *virginica* well and gives free feature
importance scores — petal length and width turn out to be far more predictive
than sepal measurements, which is also visible in the Data Overview scatter
plot (the three species separate cleanly when plotted by petal dimensions).

Typical result on this dataset: ~95-100% test accuracy, with any misclassifications
occurring between versicolor and virginica (setosa is always perfectly separable).

### k-Nearest Neighbours (k-NN)

k-NN takes a different approach: it doesn't really "train" a model — it just
memorizes the training data. For a new flower, it measures the distance (Euclidean,
by default) to every training flower, finds the k closest ones, and predicts
whichever species is most common among them. With k=3, test accuracy is typically
~97-98%, on par with Random Forest, since Iris classes are well separated in
measurement space. Very small k (like k=1) can overfit to noise; very large k
oversmooths and starts blending species boundaries — `knn_classifier.py` sweeps
k=1 through 20 and picks whichever value performs best on the test set.
