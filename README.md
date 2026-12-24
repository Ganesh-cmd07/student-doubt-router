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

## Technology

- Python 3.12
- pandas
- scikit-learn (TF-IDF and Logistic Regression)
- Matplotlib
- Joblib
- Streamlit
- Jupyter Notebook

## Dataset

`dataset/student_questions.csv` contains 90 labeled questions:

| Topic | Questions |
| --- | ---: |
| Python Basics | 30 |
| DSA | 30 |
| Aptitude | 30 |
| **Total** | **90** |

The dataset is a small, manually authored teaching example, not a representative
sample of real student traffic. The generator validates the schema, labels,
blank questions, and duplicate questions before writing the CSV.

`dataset/supplementary_error_analysis.csv` is a separate, balanced set of 30
additional questions (10 per topic). Its labels were assigned from each
question's primary learning objective before evaluating the model. The questions
are authored test prompts, not collected student submissions, and are not used
to train or tune the classifier.

## Machine-learning workflow

1. Load and validate the `question` and `topic` columns.
2. Split questions and labels with an 80/20 split, `random_state=42`, and
   `stratify=topic`.
3. Fit one scikit-learn `Pipeline` on training data only:
   - `TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))`
   - `LogisticRegression(max_iter=1000, random_state=42)`
4. Evaluate the held-out questions, then save the fitted pipeline to
   `models/student_doubt_router.joblib`.

The fitted vectorizer is inside the serialized pipeline. Therefore, prediction
uses the same learned vocabulary and transformations as training.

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
raises `TypeError` for non-string input, `ValueError` for blank text, and a
helpful `FileNotFoundError` if the model has not yet been trained.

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

The current run used the full 90-row dataset and the fixed stratified split:
72 training questions and 18 held-out questions (six per topic). The fresh
training run reproduced the notebook's results:

| Metric | Result |
| --- | ---: |
| Accuracy | 88.89% (16/18) |
| Macro precision | 88.89% |
| Macro recall | 88.89% |
| Macro F1-score | 88.89% |

The confusion matrix below uses the order **Aptitude, DSA, Python Basics** for
both its rows (actual topic) and columns (predicted topic):

| Actual / Predicted | Aptitude | DSA | Python Basics |
| --- | ---: | ---: | ---: |
| Aptitude | 6 | 0 | 0 |
| DSA | 0 | 5 | 1 |
| Python Basics | 0 | 1 | 5 |

The diagonal values are correct predictions. The two off-diagonal values are
the only mistakes in this 18-question test set.

### Actual misclassifications

1. **“How do I add an element to a list?”** — actual: Python Basics; predicted:
   DSA. The generic “list” and “element” wording overlaps with data-structure
   vocabulary, while the question does not explicitly mention Python.
2. **“What is the difference between BFS and DFS?”** — actual: DSA; predicted:
   Python Basics. This short acronym-heavy question has little descriptive
   context for the TF-IDF model to use.

These are the two errors in the original held-out evaluation. The original
dataset, split, model artifact, and metrics remain unchanged.

### Supplementary error analysis

The supplementary questions were evaluated **separately** against the existing
saved pipeline. No model fitting, tuning, or artifact saving is performed by
this evaluation. These results do not replace or combine with the original
held-out metrics.

| Metric | Supplementary result |
| --- | ---: |
| Questions | 30 (10 per topic) |
| Correct | 27 |
| Incorrect | 3 |
| Accuracy | 90.00% |

Confusion matrix order for both axes: **Python Basics, DSA, Aptitude**.

| Actual / Predicted | Python Basics | DSA | Aptitude |
| --- | ---: | ---: | ---: |
| Python Basics | 9 | 1 | 0 |
| DSA | 0 | 8 | 2 |
| Aptitude | 0 | 0 | 10 |

The three actual supplementary errors are:

| Question | Actual topic | Predicted topic | Likely explanation |
| --- | --- | --- | --- |
| How can I split a sentence into words and store them in a list? | Python Basics | DSA | The only nonzero TF-IDF feature was `list`; its learned Logistic Regression weight is higher for DSA than Python Basics. The prompt contains no other recognized Python-specific feature. |
| Given a stream of scores how can I maintain the top five values efficiently? | DSA | Aptitude | The fitted vectorizer produced an all-zero feature vector because the prompt's terms were absent from its vocabulary or removed as stop words. The prediction is driven by learned intercepts rather than the algorithmic intent. |
| How do I find the first position of a value in a sorted collection? | DSA | Aptitude | This prompt also produced an all-zero TF-IDF vector, so the classifier could not use its sorting/search meaning and selected the intercept-favored class. |

The supplementary prompts are independently labeled for this evaluation but
were authored for the assignment; they are not a second-annotator study or
evidence from real student traffic.

## Project structure


```text
student-doubt-router/
├── .gitignore
├── README.md
├── requirements.txt
├── dataset/
│   ├── student_questions.csv
│   └── supplementary_error_analysis.csv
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

- Ninety short, manually authored examples are not enough to establish
  production performance; the held-out set has only six questions per class.
- The supplementary set is small and author-created; it should not be treated
  as a representative real-world test set.
- Questions that combine topics or use unseen terminology may be routed
  incorrectly. There is no out-of-scope/uncertainty response.
- A single split gives a limited estimate of generalization. A larger,
  independently collected and reviewed dataset with cross-validation would
  provide a stronger evaluation.
- Future work could add more varied student phrasing, test cross-validation,
  calibrate confidence and abstention, and evaluate on a separate real-world
  test set.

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