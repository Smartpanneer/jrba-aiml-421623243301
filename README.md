# JRBA AI/ML Developer Practical Assessment

**Name:** PANNERSELVAM S  
**Register Number:** 421623243301  
**College Code:** 1412

## Project Overview

This project is part of the JRBA Section 2 AI/ML Developer practical assessment. It covers customer data cleaning, churn prediction, fairness evaluation, support ticket classification, debugging and automated testing.

## Project Structure

```text
jrba-aiml-421623243301/
│
├── data/
│   ├── customers.csv
│   └── tickets.csv
│
├── tests/
├── prep.py
├── train.py
├── tickets.py
├── ml_utils.py
├── MODEL_CARD.md
├── BUGS.md
├── requirements.txt
└── README.md
```

## Installation

Create and activate a virtual environment, then install the required packages:

```bash
python -m venv .venv
```

**Windows:**

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

| Task                                 | Command                                             |
| ------------------------------------ | --------------------------------------------------- |
| Clean customer data and generate EDA | `python prep.py`                                    |
| Train and evaluate churn models      | `python train.py`                                   |
| Classify a support ticket            | `python tickets.py "Net not working since morning"` |
| Run automated tests                  | `python -m pytest -v`                               |

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- TF-IDF and Multinomial Naive Bayes
- Pytest
- Git and GitHub Actions

## Project Status

Tasks 1, 2 and 3 have been implemented and their expected output checks have been verified. Task 4 covers debugging, automated testing and version control.

## Testing

Automated tests are implemented using Pytest.

Run the tests using:

```bash
python -m pytest -v
```

All 18 tests passed in the local environment.

## Learning Outcomes

Through this assessment, I gained practical experience in:

- Cleaning and preprocessing customer datasets.
- Building and evaluating machine learning models.
- Understanding customer churn prediction.
- Evaluating model performance and fairness.
- Classifying support tickets using NLP techniques.
- Writing and executing automated tests using Pytest.
