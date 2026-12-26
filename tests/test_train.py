from sklearn.base import is_classifier

from src.training.train import load_local_data, train_and_evaluate


def test_train_and_evaluate_local_dataset():
    df = load_local_data()
    assert "target" in df.columns
    assert "mean_radius" in df.columns
    assert df.shape == (569, 31)

    model, acc, f1 = train_and_evaluate(df, n_estimators=100, max_depth=10)

    assert is_classifier(model)
    assert hasattr(model, "estimators_")  # fitted
    assert acc > 0.9
    assert 0.0 <= f1 <= 1.0
