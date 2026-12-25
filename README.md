# Student Doubt Router

Student Doubt Router is a small, explainable text-classification project that
routes a student's question to one of three study topics: **Python Basics**,
**DSA**, or **Aptitude**.

## Problem statement

Students often need help deciding where a question belongs before it can be
sent to the right learning resource or mentor. This project demonstrates a
local machine-learning baseline for that routing task; it is not a question
answering system.

## Objectives and features

- Classify a question into one of three supported topics.
- Validate the labeled CSV before training.
- Use a reproducible, stratified holdout split.
- Keep text vectorization inside the fitted scikit-learn pipeline to avoid
  fitting preprocessing on test data.
- Report accuracy, macro precision/recall/F1, a classification report, and a
  confusion matrix.
- Inspect only the predictions actually made incorrectly on the held-out set.
- Save and load the complete fitted pipeline with Joblib.
- Provide an interactive Streamlit interface for classifying student questions.
- Reject low-confidence or ambiguous questions as **Out of Scope**.

## Technology

- Python 3.12
- pandas
- scikit-learn (TF-IDF and Logistic Regression)
- Matplotlib
- Joblib
- Streamlit
- Jupyter Notebook

## Dataset

`dataset/student_questions.csv` is the frozen, original benchmark with 90
labeled questions:

| Topic | Questions |
| --- | ---: |
| Python Basics | 30 |
| DSA | 30 |
| Aptitude | 30 |
| **Total** | **90** |

The benchmark is a small, manually authored teaching example, not a
representative sample of real student traffic. Its fixed stratified split
contains 72 source training examples and 18 held-out questions (six per topic).

`dataset/training_questions.csv` is generated separately for model training.
It contains the 72 examples from the benchmark's training split plus 60 new,
varied questions (20 per topic), for 132 balanced training questions (44 per
topic). The generator leaves the original benchmark unchanged and excludes all
18 benchmark holdout questions from this training file. The supplementary
evaluation questions are also kept out of training and parameter selection.
Both datasets are validated for schema, labels, blank questions, and normalized
duplicates.

`dataset/supplementary_error_analysis.csv` is a separate, balanced set of 30
additional questions (10 per topic). Its labels were assigned from each
question's primary learning objective before evaluating the model. The questions
are authored test prompts, not collected student submissions, and are not used
to train or tune the classifier.

## Machine-learning workflow

1. Validate the original benchmark, augmented training set, and labels.
2. Keep the original reproducible 80/20 stratified split fixed at
   `random_state=42`: its 18 test questions remain completely outside training.
3. Add 60 balanced, independently authored questions only to the 72 baseline
   training rows. The resulting 132-row training set has 44 questions per
   topic.
4. Use five-fold stratified cross-validation on those 132 training examples to
   select TF-IDF `ngram_range`/`min_df` and Logistic Regression regularization.
   The TF-IDF vocabulary is fitted inside the pipeline on each fold, so no
   validation or holdout text leaks into preprocessing.
5. Refit the selected complete pipeline on all 132 training examples, evaluate
   once on the unchanged 18-question benchmark holdout, and save it to
   `models/student_doubt_router.joblib`.

The current cross-validation search selected unigrams, `min_df=1`, and
regularization equivalent to `C=0.5` (the installed scikit-learn 1.10 API
expresses this as `alpha=2.0`). Five-fold training-only macro F1 was 95.44%.

The fitted vectorizer is inside the serialized pipeline. Therefore, prediction
uses the same learned vocabulary and transformations as training.

## Out-of-scope question rejection

`route(question)` still returns a supported topic, but now returns **Out of
Scope** when the saved classifier's highest class probability is below `0.35`
or its margin over the second-highest class is below `0.05`. The classifier and
training data are unchanged.

Thresholds were selected only on `dataset/out_of_scope_validation.csv`: among
candidate thresholds with at least 95% in-scope acceptance, the chosen pair
maximized out-of-scope rejection. The disjoint
`dataset/out_of_scope_evaluation.csv` was held aside for the final measurement.
Run `python -m src.out_of_scope_evaluation` to repeat selection and evaluation.

On this small, authored evaluation set, in-scope acceptance was 15/15 (100%)
and out-of-scope rejection was 20/25 (80%). Validation acceptance was 15/15
(100%), with 15/20 (75%) out-of-scope questions rejected. Acceptance means
the router did not reject an in-scope item; it does not mean the selected
topic was correct.
These results do not establish reliable detection for arbitrary questions.
Classifier probabilities are not calibrated guarantees: an unrelated question
may resemble training language and be accepted, while a valid but unfamiliar or
ambiguous in-scope question may be rejected. Expand the independently labeled
sets with representative real-world examples before relying on the rejection
rates operationally.

## Installation

From the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The requirements file uses supported version ranges. The verified
workspace environment was Python 3.12.7, pandas 3.1.2, scikit-learn 1.10.0,
Matplotlib 3.11.2, and Joblib 1.6.0. Joblib artifacts are Python-library
version-sensitive; retrain with the current environment if loading the saved
artifact fails after changing scikit-learn versions.

## Run the project

```powershell
# Regenerate and validate the CSV
python -m src.create_dataset

# Train, evaluate, and save the complete pipeline
python -m src.train

# Run the three standalone example predictions
python -m src.predict

# Start the interactive web app
streamlit run streamlit_app.py

# Run the focused automated checks
python -m unittest discover -s tests -v

# Check installed dependency consistency
python -m pip check

# Open the exploratory notebook
jupyter notebook notebooks/train_classifier.ipynb
```

The routing interface is `route(question) -> topic` in `src/predict.py`. It
returns a supported topic or `Out of Scope`, raises `TypeError` for non-string
input, `ValueError` for blank text, and a helpful `FileNotFoundError` if the
model is unavailable.

## Streamlit application

The root `streamlit_app.py` calls the same `route(question)` function as the
standalone module. It highlights the predicted topic and does not generate an
answer. The model path is resolved relative to the project, so deployment does
not depend on a Windows-specific path.

To deploy on Streamlit Community Cloud, select this repository, the `main`
branch, and `streamlit_app.py` as the app entry point. Cloud installs the
dependencies from `requirements.txt`; keep the tracked model artifact at
`models/student_doubt_router.joblib`.

## Evaluation results

The original 90-row model baseline remains recorded on its original fixed
18-question holdout. Before augmentation, it scored 88.89% accuracy (16/18),
with macro precision, recall, and F1 all at 88.89%. Its confusion matrix uses
the order **Aptitude, DSA, Python Basics** for actual rows and predicted
columns:

| Actual / Predicted | Aptitude | DSA | Python Basics |
| --- | ---: | ---: | ---: |
| Aptitude | 6 | 0 | 0 |
| DSA | 0 | 5 | 1 |
| Python Basics | 0 | 1 | 5 |

That baseline made two mistakes. The matrix and result above are retained as
historical baseline evidence; they are not the current model's metrics.

### Retrained model on the unchanged holdout

The augmented model was retrained and tested on the same 18 held-out questions.
The holdout remains tiny (six questions per topic), so each prediction has a
large effect on the percentages.

| Metric | Original model baseline | Augmented model |
| --- | ---: | ---: |
| Accuracy | 88.89% (16/18) | 83.33% (15/18) |
| Macro precision | 88.89% | 83.81% |
| Macro recall | 88.89% | 83.33% |
| Macro F1-score | 88.89% | 83.22% |

Five-fold cross-validation on the augmented training set selected the model
with macro F1 95.44%. This is a training-only estimate, not the held-out
accuracy. On the fixed holdout, the augmented model scored lower than the old
model; therefore the results do **not** establish an accuracy improvement on
that test set.

Current classification report:

| Topic | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Python Basics | 0.80 | 0.67 | 0.73 | 6 |
| DSA | 0.71 | 0.83 | 0.77 | 6 |
| Aptitude | 1.00 | 1.00 | 1.00 | 6 |
| **Macro average** | **0.84** | **0.83** | **0.83** | **18** |

The current confusion matrix uses **Python Basics, DSA, Aptitude** for both
actual rows and predicted columns:

| Actual / Predicted | Python Basics | DSA | Aptitude |
| --- | ---: | ---: | ---: |
| Python Basics | 4 | 2 | 0 |
| DSA | 1 | 5 | 0 |
| Aptitude | 0 | 0 | 6 |

### Actual current holdout misclassifications

1. **“How do I add an element to a list?”** — actual: Python Basics; predicted:
   DSA. Only `add` and `list` were in the fitted TF-IDF vocabulary; their
   combined class scores narrowly favored DSA (0.3500 vs. 0.3445 for Python
   Basics). The question does not explicitly identify Python.
2. **“What is the difference between BFS and DFS?”** — actual: DSA; predicted:
   Python Basics. The only recognized feature was `difference`; neither acronym
   appeared in the fitted vocabulary because this held-out question was
   excluded from training.
3. **“How does the while loop work?”** — actual: Python Basics; predicted:
   DSA. The vectorizer removed `while` as an English stop word, leaving the
   generic features `does`, `loop`, and `work`; their learned weights narrowly
   favored DSA.

These are observed model outputs; the explanations describe the vocabulary and
class scores, not causal guarantees.

### Supplementary error analysis

The supplementary questions were evaluated **separately** against both model
artifacts. Their CSV and labels remain unchanged, and the evaluation function
does not fit or save a model. The previously recorded result (27/30, 90.00%)
is preserved as the original model's historical supplementary baseline.

| Model artifact | Correct | Incorrect | Accuracy |
| --- | ---: | ---: | ---: |
| Original model (historical) | 27/30 | 3 | 90.00% |
| Augmented model (current) | 28/30 | 2 | 93.33% |

The current model's two real supplementary errors are:

| Question | Actual topic | Predicted topic |
| --- | --- | --- |
| How can I read a large text file one line at a time? | Python Basics | DSA |
| How do I find the first position of a value in a sorted collection? | DSA | Aptitude |

Historical original-model supplementary confusion matrix (before retraining),
ordered **Python Basics, DSA, Aptitude** on both axes:

| Actual / Predicted | Python Basics | DSA | Aptitude |
| --- | ---: | ---: | ---: |
| Python Basics | 9 | 1 | 0 |
| DSA | 0 | 8 | 2 |
| Aptitude | 0 | 0 | 10 |

Historical original-model supplementary metrics:

| Metric | Supplementary result |
| --- | ---: |
| Questions | 30 (10 per topic) |
| Correct | 27 |
| Incorrect | 3 |
| Accuracy | 90.00% |

The three actual errors from the original model's historical supplementary run were:

| Question | Actual topic | Predicted topic | Likely explanation |
| --- | --- | --- | --- |
| How can I split a sentence into words and store them in a list? | Python Basics | DSA | The only nonzero TF-IDF feature was `list`; its learned Logistic Regression weight is higher for DSA than Python Basics. The prompt contains no other recognized Python-specific feature. |
| Given a stream of scores how can I maintain the top five values efficiently? | DSA | Aptitude | The fitted vectorizer produced an all-zero feature vector because the prompt's terms were absent from its vocabulary or removed as stop words. The prediction is driven by learned intercepts rather than the algorithmic intent. |
| How do I find the first position of a value in a sorted collection? | DSA | Aptitude | This prompt also produced an all-zero TF-IDF vector, so the classifier could not use its sorting/search meaning and selected the intercept-favored class. |

The supplementary prompts are independently labeled for this evaluation but
were authored for the assignment; they are not a second-annotator study or
evidence from real student traffic. The current model's scores are also a small
author-created evaluation and should not be read as production performance.

## Project structure


```text
student-doubt-router/
├── .gitignore
├── README.md
├── requirements.txt
├── dataset/
│   ├── student_questions.csv
│   ├── supplementary_error_analysis.csv
│   └── training_questions.csv
├── models/
│   └── student_doubt_router.joblib
├── notebooks/
│   └── train_classifier.ipynb
├── src/
│   ├── create_dataset.py
│   ├── predict.py
│   ├── supplementary_evaluation.py
│   ├── topics.py
│   └── train.py
└── tests/
    └── test_project.py
```

## Limitations and future improvements

- The 132 training examples are manually authored; the held-out set still has
  only six questions per class, so its score has high sampling uncertainty.
- The supplementary set is small and author-created; it should not be treated
  as a representative real-world test set.
- Questions that combine topics or use unseen terminology may be routed
  incorrectly. There is no out-of-scope/uncertainty response.
- Five-fold cross-validation uses a small author-created dataset and does not
  replace evaluation on a larger, independently collected and reviewed test
  set.
- Future work could collect and independently review more student phrasing,
  repeat cross-validation on that larger dataset, calibrate confidence and
  abstention, and evaluate on a real-world test set.

## GitHub repository

This project is maintained in a Git repository and published on GitHub.

- **Repository:** https://github.com/Ganesh-cmd07/student-doubt-router
- **Default branch:** `main`
- **Version control:** Git
- **Project files:** Source code, dataset, trained model, notebook, tests, and documentation are included.

The `.gitignore` file excludes the local virtual environment, Python caches, Jupyter checkpoints, and workspace-specific modernization hook files.

To clone the repository:

    git clone https://github.com/Ganesh-cmd07/student-doubt-router.git
    cd student-doubt-router