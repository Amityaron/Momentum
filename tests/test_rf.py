"""Independent RF arithmetic, frozen source regression and artifact integration."""
import ast
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from production.rf_dataset import LABELS, TARGET, RFSettings, build_training_dataset, feature_matrix, prepare_events
from production.rf_evaluation import confusion_html, evaluate_rf
from production.rf_model import build_rf_model, predict_rf, train_rf
from tests.reference_tools.pipeline_inputs import fingerprint, verify_fingerprints
from tests.reference_tools.rf_artifacts import load_model, save_model
from tests.reference_tools.run_rf import ROOT, run_rf_predict, run_rf_train


def events():
    return pd.DataFrame({"security_key": ["00662577"] * 4, "target_date": ["2026-01-08"] * 4, "event_id": [1, 2, 3, 4], "event_start": ["2026-01-08 10:20", "2026-01-08 10:21", "2026-01-08 10:22", "2026-01-08 10:30"], "diff1": [np.nan, -3., -2., -1.], "vwap_slope1": [-1., -2., np.nan, -4.], "Stage_time_B": [0., 30., 60., 0.], "dummy_A": [0, 1, 0, 1], "Y_hat": [-2, 0, 2, 99]})


def minutes():
    return pd.DataFrame({"security_key": ["00662577"] * 4, "time": ["2026-01-08 10:22", "2026-01-08 10:24", "2026-01-08 10:25", "2026-01-09 10:32"], "Y": [-2, 1, 2, -2], "price_1m": [100., 101., 102., 100.]})


def frozen_namespace(settings):
    source = (ROOT / "tests/fixtures/legacy/RF_model_plot_original.py").read_text(encoding="utf-8-sig")
    names = {"map_y_to_y_hat", "safe_divide", "fbeta_from_precision_recall", "make_confusion_tables", "simple_extreme_score", "build_rf_model"}
    tree = ast.parse(source)
    definitions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
    assert len(definitions.body) == len(names)
    namespace = {"pd": pd, "np": np, "Pipeline": Pipeline, "SimpleImputer": SimpleImputer, "RandomForestClassifier": RandomForestClassifier, "classification_report": classification_report, "confusion_matrix": confusion_matrix, "accuracy_score": accuracy_score, "LABELS": LABELS, "TARGET_COL": settings.target, "FORWARD_MINUTES": settings.forward_minutes, "SELECTED_FEATURES": list(settings.features), "display": lambda *_: None, "print": lambda *_: None}
    for name, value in {"RF_N_ESTIMATORS": settings.n_estimators, "RF_MAX_DEPTH": settings.max_depth, "RF_MAX_FEATURES": settings.max_features, "RF_MIN_SAMPLES_LEAF": settings.min_samples_leaf, "CLASS_WEIGHT_CHOICE": settings.class_weight, "RF_CRITERION": settings.criterion, "RANDOM_STATE": settings.random_state}.items():
        namespace[name] = value
    exec(compile(definitions, "frozen_rf_pure_functions", "exec"), namespace)
    return source, namespace


def test_target_uses_event_start_forward_tolerance_and_preserves_price_columns():
    frame = events()
    frame["p_t_plus_2_requested_time"] = "original_price_request"
    accepted, rejected = build_training_dataset(frame, minutes(), RFSettings(), "00662577")
    assert accepted["event_id"].tolist() == [1, 2, 3]
    assert accepted[TARGET].tolist() == [-2, 0, 0]
    assert accepted["rf_target_actual_time"].dt.strftime("%H:%M").tolist() == ["10:22", "10:24", "10:24"]
    assert accepted["p_t_plus_2_requested_time"].eq("original_price_request").all()
    assert rejected["event_id"].tolist() == [4]
    assert rejected["rejection_reason"].tolist() == ["missing_target"]


@pytest.mark.parametrize("target", [TARGET, "Y_hat"])
def test_exact_target_alignment_against_frozen_source(target):
    settings = RFSettings(target=target)
    source, namespace = frozen_namespace(settings)
    first = source.index("# 3. CLEAN event_result_df")
    last = source.index("# 7. PREPARE ALL DATA")
    namespace.update(event_result_df=minutes(), event_agg_df=events())
    exec(compile(ast.parse(source[first:last]), "frozen_rf_dataset_only", "exec"), namespace)
    actual, _ = build_training_dataset(events(), minutes(), settings, "00662577")
    expected = namespace["model_df"]
    assert actual["event_id"].tolist() == expected["event_id"].tolist()
    assert actual[target].tolist() == expected[target].tolist()
    pd.testing.assert_frame_equal(actual[list(settings.features)].reset_index(drop=True), expected[list(settings.features)].reset_index(drop=True), check_exact=True)


def test_forward_target_rejects_duplicate_minutes_and_other_security():
    frame = pd.concat([minutes(), minutes().iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"): build_training_dataset(events(), frame, RFSettings(), "00662577")
    frame = minutes()
    frame.loc[0, "security_key"] = "00000001"
    with pytest.raises(ValueError, match="security"): build_training_dataset(events(), frame, RFSettings(), "00662577")


@pytest.mark.parametrize("defect", ["duplicate", "security", "date", "event_id", "prediction"])
def test_event_identity_defects_fail(defect):
    frame = events()
    if defect == "duplicate": frame = pd.concat([frame, frame.iloc[:1]])
    elif defect == "security": frame.loc[0, "security_key"] = "bad"
    elif defect == "date": frame.loc[0, "target_date"] = "2026-01-09"
    elif defect == "event_id": frame.loc[0, "event_id"] = 0
    elif defect == "prediction": frame["RF_prediction"] = 0
    with pytest.raises(ValueError): prepare_events(frame, "00662577")


@pytest.mark.parametrize("values", [{"features": ()}, {"features": ("Y_hat",)}, {"features": ("a", "a")}, {"target": "invalid"}, {"n_estimators": 0}, {"class_weight": {-2: 1, 0: 0, 2: 1}}, {"class_weight": "wrong"}])
def test_invalid_settings_fail(values):
    with pytest.raises(ValueError): RFSettings(**values)


def test_missing_feature_values_are_imputed_but_invalid_columns_fail():
    with pytest.raises(ValueError): feature_matrix(events().drop(columns="diff1"), RFSettings().features)
    frame = events()
    frame["diff1"] = np.nan
    with pytest.raises(ValueError, match="Entirely missing"): feature_matrix(frame, RFSettings().features, training=True)
    frame["diff1"] = "not_numeric"
    with pytest.raises(ValueError): feature_matrix(frame, RFSettings().features)


def test_confusion_matrix_independent_counts_absent_class_and_scores():
    result = evaluate_rf([-2, -2, 0, 2], [-2, 2, 0, 2])
    assert result["counts"].to_numpy().tolist() == [[1, 0, 1], [0, 1, 0], [0, 0, 1]]
    assert result["normalized"].iloc[0].tolist() == [.5, 0., .5]
    assert result["metrics"]["accuracy"] == .75
    assert "IN_SAMPLE" in confusion_html(result)
    absent = evaluate_rf([0, 0], [0, 0])
    assert absent["normalized"].iloc[0].isna().all()
    assert absent["counts"].shape == (3, 3)


def test_metrics_and_estimator_match_frozen_script():
    settings = RFSettings(target="Y_hat", n_estimators=9, class_weight={-2: 8., 0: 1., 2: 8.})
    _, namespace = frozen_namespace(settings)
    true, pred = [-2, -2, 0, 0, 2, 2], [-2, 0, 2, 0, 2, -2]
    actual = evaluate_rf(true, pred)
    expected = namespace["simple_extreme_score"](true, pred)
    assert actual["metrics"] == pytest.approx(expected, abs=1e-15)
    frame, _ = build_training_dataset(events(), None, settings, "00662577")
    model = train_rf(frame, settings)
    legacy = namespace["build_rf_model"]()
    legacy.fit(feature_matrix(frame, settings.features), frame["Y_hat"])
    np.testing.assert_array_equal(model.predict(feature_matrix(frame, settings.features)), legacy.predict(feature_matrix(frame, settings.features)))
    np.testing.assert_array_equal(model.predict_proba(feature_matrix(frame, settings.features)), legacy.predict_proba(feature_matrix(frame, settings.features)))


def test_saved_model_reload_prediction_without_targets_and_empty_input(tmp_path):
    settings = RFSettings(target="Y_hat", n_estimators=5)
    frame, _ = build_training_dataset(events(), None, settings, "00662577")
    model = train_rf(frame, settings)
    save_model(model, settings, "00662577", "unit", tmp_path, {})
    restored, _, _ = load_model(tmp_path / "model.joblib")
    unlabeled = frame.drop(columns="Y_hat")
    a, b = predict_rf(model, unlabeled, settings.features), predict_rf(restored, unlabeled, settings.features)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert predict_rf(restored, unlabeled.iloc[:0], settings.features).empty
    assert b.filter(like="RF_probability_").sum(axis=1).eq(1).all()
    with (tmp_path / "model.joblib").open("ab") as stream: stream.write(b"changed")
    with pytest.raises(ValueError, match="hash"): load_model(tmp_path / "model.joblib")


def test_single_class_still_exports_three_probability_columns():
    settings = RFSettings(target="Y_hat", n_estimators=3)
    frame, _ = build_training_dataset(events(), None, settings, "00662577")
    frame["Y_hat"] = 2
    result = predict_rf(train_rf(frame, settings), frame, settings.features)
    assert result["RF_probability_2"].eq(1).all()
    assert result["RF_probability_-2"].eq(0).all()


def test_feature_order_and_parallel_training_settings_remain_fixed():
    settings = RFSettings(target="Y_hat", n_estimators=4, n_jobs=-1)
    frame, _ = build_training_dataset(events(), None, settings, "00662577")
    model = train_rf(frame, settings)
    original = predict_rf(model, frame, settings.features)
    permuted = frame[list(reversed(frame.columns))]
    pd.testing.assert_frame_equal(original, predict_rf(model, permuted, settings.features), check_exact=True)
    assert model.named_steps["model"].n_jobs == -1
    with pytest.raises(ValueError, match="order"):
        predict_rf(model, frame, tuple(reversed(settings.features)))


def test_training_dates_do_not_limit_target_lookup_and_invalid_range_fails():
    from tests.reference_tools.run_rf import filter_dates
    frame = events()
    assert len(filter_dates(frame, "2026-01-08", "2026-01-08")) == 4
    with pytest.raises(ValueError, match="start"):
        filter_dates(frame, "2026-01-09", "2026-01-08")


def test_real_adapter_artifacts_imputation_reload_and_no_overwrite(tmp_path):
    config = yaml.safe_load((ROOT / "tests/fixtures/config/rf00662577.yaml").read_text())
    config["rf"]["n_estimators"] = 5
    from tests.reference_tools.run_outliers import event_math_hashes
    from production.artifact_io import file_sha256
    events_path, minutes_path = tmp_path / "events.csv", tmp_path / "minutes.csv"
    events().assign(Y_agg=events()["Y_hat"]).to_csv(events_path,index=False)
    minutes().to_csv(minutes_path,index=False)
    manifest = tmp_path / "outlier_manifest.json"
    manifest.write_text(json.dumps(dict(security="00662577",output_path=str(events_path),
        output_sha256=file_sha256(events_path),output_rows=4,math_hashes=event_math_hashes(),
        artifacts={"minute_rows":str(minutes_path)})))
    config["input_manifest"] = str(manifest)
    config_path = tmp_path / "rf.yaml"
    config_path.write_text(yaml.safe_dump(config))
    result = run_rf_train(config_path, output=tmp_path / "trained", debug=True)
    assert result["execution_status"] == "COMPLETED" and result["reload_predictions_exact"]
    assert (tmp_path / "trained/reports/confusion_matrix_counts.csv").is_file()
    assert (tmp_path / "trained/reports/confusion_matrix_normalized.csv").is_file()
    assert (tmp_path / "trained/reports/confusion_matrix.html").is_file()
    verify_fingerprints(result["input_fingerprints"])
    counts = pd.read_csv(tmp_path / "trained/reports/confusion_matrix_counts.csv", index_col=0)
    assert counts.to_numpy().sum() == result["training_rows"]
    source = json.loads(Path(config["input_manifest"]).read_text())
    unlabeled = pd.read_csv(source["output_path"], dtype={"security_key": "string"}).drop(columns=["Y_hat", "Y_agg"])
    path = tmp_path / "unlabeled.csv"
    unlabeled.to_csv(path, index=False)
    before = fingerprint(Path(result["model_path"]), content=True)
    predicted = run_rf_predict(Path(result["model_path"]), path, output=tmp_path / "predicted")
    assert predicted["output_rows"] == len(unlabeled)
    verify_fingerprints([before])
    with pytest.raises(FileExistsError): run_rf_train(config_path, output=tmp_path / "trained")
