
import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train
from sklearn.dummy import DummyClassifier


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


# Existing starter tests

def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    pipe = train.build_pipeline(
        DummyClassifier(strategy="most_frequent")
    ).fit(X_train, y_train)

    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ML utility tests

def test_encode_labels():
    assert ml_utils.encode_labels(
        ["Yes", " no ", "YES", "No"]
    ) == [1, 0, 1, 0]


def test_encode_labels_invalid_value():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_split_and_scale_training_mean():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12

    X_train, X_test, y_train, y_test, scaler = (
        ml_utils.split_and_scale(X, y)
    )

    assert len(X_train) == 30
    assert len(X_test) == 10
    assert sum(y_test) == 3
    assert X_train.mean(axis=0).tolist() == pytest.approx(
        [0, 0], abs=1e-6
    )


def test_threshold_general():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]


def test_confusion_counts():
    actual = [1, 0, 1, 1, 0, 0, 1, 0]
    predicted = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.confusion_counts(actual, predicted) == (3, 1, 2, 2)


def test_precision_recall():
    actual = [1, 0, 1, 1, 0, 0, 1, 0]
    predicted = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.precision_recall(actual, predicted) == (0.667, 0.5)


def test_precision_recall_zero_denominators():
    assert ml_utils.precision_recall(
        [1, 1, 0], [0, 0, 0]
    ) == (0.0, 0.0)


def test_f1_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0


# Data preparation tests

def test_cleaning_does_not_mutate_input():
    raw = prep.load_raw("data/customers.csv")
    before = raw.copy(deep=True)

    prep.clean_customers(raw)

    pd.testing.assert_frame_equal(raw, before)


def test_churn_rate_sorted(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert list(rates.index) == sorted(rates.index)


# Ticket classification tests

def test_ticket_prediction_confidence():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df.text, df.category)

    category, confidence = tickets.predict_ticket(
        model, "bill amount double this month"
    )

    assert category == "billing"
    assert 0 <= confidence <= 1


def test_ticket_unknown_human():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df.text, df.category)

    assert tickets.predict_ticket(
        model, "hello", min_confidence=0.99
    )[0] == "needs_human"


# Model reporting test

def test_group_report(customers):
    result = train.group_report(
        [0, 1, 1],
        [0, 1, 0],
        ["Rural", "Urban", "Urban"]
    )

    assert "customers" in result.columns
    assert "actual_churn_pct" in result.columns
    assert "predicted_churn_pct" in result.columns
    assert "recall" in result.columns
    assert len(result) == 2


# Output and temporary directory test

def test_prep_main_outputs(tmp_path, monkeypatch, capsys):
    import os
    import shutil
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    os.makedirs("data")

    source = Path(__file__).parents[1] / "data" / "customers.csv"
    shutil.copy(str(source), "data/customers.csv")

    assert prep.main([]) == 0
    assert (tmp_path / "out" / "eda.png").exists()
    assert "Clean rows: 600" in capsys.readouterr().out
