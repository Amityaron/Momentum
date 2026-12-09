"""Independent reader examples, failure policies and regression checks."""
import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from production.data_reader import BOOK_NUMERIC, CsvDataReader, DataValidationError, main, normalize_security


def deal(identifier="1", timestamp="2026-01-05 10:20:00", security="662577", **changes):
    return {"id": identifier, "created_at": timestamp, "security": security, "price": "100.25", "qty": "4", "turnover": "400", "jumbo": "0", "time": "exchange time retained", "comment": "unmodified", **changes}


def book(identifier="1", **changes):
    values = {"id": identifier, "created_at": "2026-01-05 10:20:00.123", "security_number": "662577", "security_status": "A", "trading_phase": "T", **{column: "10" for column in BOOK_NUMERIC}}
    return {**values, **changes}


def save(path: Path, rows: list[dict], *, fields=None) -> Path:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def reader(tmp_path: Path, rows: list[dict], kind="deals", **options) -> CsvDataReader:
    path = save(tmp_path / f"{kind}.csv", rows)
    return CsvDataReader(path, path, **options)


def test_deal_values_and_identifiers_are_preserved(tmp_path):
    data = reader(tmp_path, [deal(identifier="00012", security="00662577.0")]).read_deals("662577")
    assert data.iloc[0]["id"] == "00012"
    assert data.iloc[0]["source_id_key"] == "12"
    assert data.iloc[0]["security"] == "00662577.0"
    assert data.iloc[0]["security_key"] == "00662577"
    assert data.iloc[0]["price"] == 100.25
    assert data.iloc[0]["qty"] == 4
    assert data.iloc[0]["comment"] == "unmodified"
    assert data.iloc[0]["time"] == "exchange time retained"
    assert data.iloc[0]["created_at"] == pd.Timestamp("2026-01-05 10:20:00")


def test_books_keep_auction_rows_zero_levels_and_all_source_fields(tmp_path):
    data = reader(tmp_path, [book(trading_phase="P", bid_quantity_1="0", ask_price_1="0")], kind="books").read_books("00662577")
    assert len(data) == 1
    assert data.iloc[0]["trading_phase"] == "P"
    assert data.iloc[0]["bid_quantity_1"] == 0
    assert data.iloc[0]["created_at"] == pd.Timestamp("2026-01-05 10:20:00.123")
    assert set(BOOK_NUMERIC) <= set(data.columns)


@pytest.mark.parametrize("value", ["00662577", "662577", "+662577", "662577.000"])
def test_security_normalization(value):
    assert normalize_security(value) == "00662577"


@pytest.mark.parametrize("value", ["", "0", "-1", "1.5", "NaN", "inf", "123456789", None])
def test_invalid_requested_security(value):
    with pytest.raises(ValueError, match="Security"):
        normalize_security(value)


def test_chronological_order_and_equal_time_source_order(tmp_path):
    result = reader(tmp_path, [deal("10", "2026-01-06 10:20:00"), deal("2"), deal("1")]).read_deals("00662577")
    assert result["id"].tolist() == ["2", "1", "10"]
    assert result["created_at"].is_monotonic_increasing
    assert result.index.tolist() == [0, 1, 2]


def test_security_date_filters_and_inclusive_day_end(tmp_path):
    rows = [deal("1", "2026-01-04 23:59:59"), deal("2", "2026-01-05 00:00:00"), deal("3", "2026-01-05 23:59:59.999999999"), deal("4", "2026-01-06 00:00:00"), deal("5", security="123")]
    instance = reader(tmp_path, rows)
    result = instance.read_deals("00662577", start="2026-01-05", end="2026-01-05")
    assert result["id"].tolist() == ["2", "3"]
    exact = instance.read_deals("00662577", start="2026-01-05 00:00:00", end="2026-01-05 00:00:00")
    assert exact["id"].tolist() == ["2"]
    assert instance.read_deals("123")["id"].tolist() == ["5"]
    assert result.attrs["reader"]["input_rows"] == 5
    assert result.attrs["reader"]["output_rows"] == 2


@pytest.mark.parametrize("start,end", [("bad", None), (None, "bad"), ("NaT", None), ("2026-01-06", "2026-01-05"), ("2026-01-05T00:00:00+02:00", None)])
def test_invalid_bounds(tmp_path, start, end):
    with pytest.raises(ValueError):
        reader(tmp_path, [deal()]).read_deals("662577", start=start, end=end)


@pytest.mark.parametrize("template,method", [(deal, "read_deals"), (book, "read_books")])
def test_header_only_empty_csv_retains_schema(tmp_path, template, method):
    path = save(tmp_path / "empty.csv", [], fields=list(template()))
    result = getattr(CsvDataReader(path, path), method)("662577")
    assert result.empty
    assert set(template()) <= set(result.columns)
    assert str(result["created_at"].dtype) == "datetime64[ns]"
    assert str(result["security_key"].dtype) == "string"


def test_no_matching_security_returns_typed_empty(tmp_path):
    result = reader(tmp_path, [deal()]).read_deals("999")
    assert result.empty
    assert "price" in result


@pytest.mark.parametrize("column,value,reason", [("price", "bad", "missing_or_nonfinite_numeric"), ("price", "NaN", "missing_or_nonfinite_numeric"), ("price", "inf", "missing_or_nonfinite_numeric"), ("turnover", "-inf", "missing_or_nonfinite_numeric"), ("qty", "", "missing_or_nonfinite_numeric"), ("qty", "-1", "negative_numeric"), ("price", "-1", "negative_numeric"), ("qty", "1.5", "nonintegral_quantity"), ("jumbo", "bad", "missing_or_nonfinite_numeric"), ("created_at", "2026-02-30 10:20:00", "invalid_or_non_naive_timestamp"), ("created_at", "", "invalid_or_non_naive_timestamp"), ("created_at", "2026-01-05T10:20:00Z", "invalid_or_non_naive_timestamp"), ("created_at", "2026-01-05T10:20:00+02:00", "invalid_or_non_naive_timestamp"), ("id", "1.2", "invalid_positive_integer_identifier"), ("id", "", "invalid_positive_integer_identifier"), ("security", "no", "invalid_security_identifier")])
def test_invalid_values_are_reported_not_dropped(tmp_path, column, value, reason):
    with pytest.raises(DataValidationError) as error:
        reader(tmp_path, [deal(**{column: value})]).read_deals("662577")
    issues = error.value.issues
    assert reason in issues["reason"].tolist()
    assert issues.iloc[0]["source_record"] == 1
    assert issues.iloc[0]["column"] == column


def test_invalid_other_security_and_out_of_range_rows_still_fail(tmp_path):
    instance = reader(tmp_path, [deal(), deal("2", "2027-01-05 10:20:00", "123", price="bad")])
    with pytest.raises(DataValidationError):
        instance.read_deals("662577", end="2026-01-05")


@pytest.mark.parametrize("kind,rows,method", [("deals", [deal("1"), deal("01")], "read_deals"), ("books", [book("1"), book("1")], "read_books"), ("deals", [deal("1"), deal("1", security="123")], "read_deals")])
def test_duplicate_source_ids_are_rejected(tmp_path, kind, rows, method):
    with pytest.raises(DataValidationError) as error:
        getattr(reader(tmp_path, rows, kind), method)("662577")
    assert error.value.issues["reason"].eq("duplicate_source_identifier").sum() == 2


def test_all_issues_are_retained(tmp_path):
    with pytest.raises(DataValidationError) as error:
        reader(tmp_path, [deal("1", price="bad", qty="bad"), deal("2", price="inf")]).read_deals("662577")
    assert len(error.value.issues) == 3
    assert set(error.value.issues["source_record"]) == {1, 2}


@pytest.mark.parametrize("column", ["id", "created_at", "security", "price", "qty", "turnover", "jumbo"])
def test_missing_deal_columns(tmp_path, column):
    row = deal()
    del row[column]
    with pytest.raises(ValueError, match="missing="):
        reader(tmp_path, [row]).read_deals("662577")


def test_missing_book_column_and_preserved_blank_category(tmp_path, caplog):
    row = book()
    del row["ask_price_5"]
    with pytest.raises(ValueError, match="ask_price_5"):
        reader(tmp_path, [row], "books").read_books("662577")
    result = reader(tmp_path, [book(trading_phase="")], "books").read_books("662577")
    assert len(result) == 1
    assert result.iloc[0]["trading_phase"] == ""
    assert result.attrs["reader"]["missing_source_categories"]["trading_phase"] == 1
    assert "Blank Book categories preserved" in caplog.text


def test_missing_empty_and_duplicate_header_files(tmp_path):
    path = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError, match="Required input"):
        CsvDataReader(path, path).read_books("662577")
    path.write_text("")
    with pytest.raises(ValueError, match="missing="):
        CsvDataReader(path, path).read_deals("662577")
    path.write_text("id,id,created_at\n1,1,bad\n")
    with pytest.raises(ValueError, match="duplicate_headers="):
        CsvDataReader(path, path).read_deals("662577")


def test_reserved_columns_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="reserved_columns="):
        reader(tmp_path, [deal(security_key="custom")]).read_deals("662577")


def test_repeated_reads_equal_and_input_is_not_modified(tmp_path):
    instance = reader(tmp_path, [deal("2"), deal("1")])
    before = instance.deals_path.read_bytes()
    first = instance.read_deals("662577")
    first.iloc[0, first.columns.get_loc("price")] = 999
    expected = instance.read_deals("662577")
    assert expected.iloc[0]["price"] == 100.25
    assert_frame_equal(expected, instance.read_deals("662577"))
    assert before == instance.deals_path.read_bytes()


@pytest.mark.causal
def test_adding_valid_future_records_does_not_change_prefix(tmp_path):
    first = reader(tmp_path, [deal()]).read_deals("662577", end="2026-01-05")
    later = reader(tmp_path, [deal(), deal("2", "2026-01-06 10:20:00", price="1000")]).read_deals("662577", end="2026-01-05")
    assert_frame_equal(first, later)


def test_missing_minutes_and_day_boundaries_are_not_filled(tmp_path):
    result = reader(tmp_path, [deal("1", "2026-01-05 16:59:59"), deal("2", "2026-01-06 10:25:00")]).read_deals("662577")
    assert len(result) == 2
    assert "Y" not in result
    assert "stage_ready" not in result


def test_debug_is_opt_in_bounded_and_never_overwrites(tmp_path):
    debug = tmp_path / "debug"
    instance = reader(tmp_path, [deal("1"), deal("2")])
    instance.read_deals("662577")
    assert not debug.exists()
    debug_reader = CsvDataReader(instance.books_path, instance.deals_path, debug, 1)
    debug_reader.read_deals("662577")
    debug_reader.read_deals("662577")
    exports = list(debug.glob("*.csv"))
    assert len(exports) == 2
    assert all(len(pd.read_csv(path)) == 1 for path in exports)


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_invalid_debug_limits(tmp_path, limit):
    with pytest.raises(ValueError, match="debug_max_rows"):
        CsvDataReader(tmp_path / "books", tmp_path / "deals", debug_max_rows=limit)


def test_cli_logs_success_failure_and_protects_outputs(tmp_path):
    path = save(tmp_path / "deals.csv", [deal()])
    output = tmp_path / "result.csv"
    args = ["--kind", "deals", "--path", str(path), "--security", "662577", "--output", str(output), "--log-dir", str(tmp_path / "logs")]
    assert main(args) == 0
    before = output.read_bytes()
    assert main(args) == 2
    assert output.read_bytes() == before
    logs = [json.loads(line) for log in (tmp_path / "logs").glob("*.jsonl") for line in log.read_text().splitlines()]
    assert any(record["validation_status"] == "PASS" and record["output_rows"] == 1 for record in logs)
    assert any(record["validation_status"] == "FAIL" for record in logs)


@pytest.mark.regression
def test_known_literal_csv_regression(tmp_path):
    path = tmp_path / "literal.csv"
    path.write_text('id,created_at,security,price,qty,turnover,jumbo\n9007199254740993,2026-01-05 10:20:00.123,00662577,12.75,3,38.25,0\n9007199254740994,2026-01-05 10:21:00,123,9,1,9,0\n', encoding="utf-8")
    result = CsvDataReader(path, path).read_deals("662577")
    assert result[["source_id_key", "security_key", "price", "qty", "turnover"]].to_dict("records") == [{"source_id_key": "9007199254740993", "security_key": "00662577", "price": 12.75, "qty": 3, "turnover": 38.25}]


def test_report_alignment_and_every_mismatch():
    from tests.reference_tools.validate_reader import compare_frames
    a = pd.DataFrame({"security_key": ["00662577"] * 2, "source_id_key": ["2", "1"], "created_at": pd.to_datetime(["2026-01-05 10:21:00", "2026-01-05 10:20:00"]), "price": [20, 10], "flag": ["A", "N"]})
    b = a.iloc[::-1].copy()
    report, mismatch = compare_frames(a, b, ["price", "flag"], input_rows=2, scope="fixture", run_id="test")
    assert report.iloc[-1]["status"] == "PASS"
    assert mismatch.empty
    b.loc[b["source_id_key"].eq("1"), "price"] = 11
    b.loc[b["source_id_key"].eq("2"), "flag"] = "W"
    report, mismatch = compare_frames(a, b, ["price", "flag"], input_rows=2, scope="fixture", run_id="test")
    assert report.iloc[-1]["status"] == "FAIL"
    assert set(zip(mismatch["source_id_key"], mismatch["column"])) == {("1", "price"), ("2", "flag")}
    assert report.iloc[-1]["max_absolute_difference"] == 1
    assert report.iloc[-1]["unexpected_label_differences"] == 1


def test_report_missing_extra_duplicate_and_large_integer_values():
    from tests.reference_tools.validate_reader import compare_frames
    a = pd.DataFrame({"security_key": ["00662577"], "source_id_key": ["1"], "created_at": pd.to_datetime(["2026-01-05 10:20:00"]), "qty": [9007199254740993]})
    b = a.copy()
    b["qty"] = 9007199254740992
    report, mismatch = compare_frames(a, b, ["qty"], input_rows=1, scope="fixture", run_id="test")
    assert report.iloc[-1]["status"] == "FAIL"
    assert mismatch.iloc[0]["absolute_difference"] == 1
    b["source_id_key"] = "2"
    report, mismatch = compare_frames(a, b, ["qty"], input_rows=1, scope="fixture", run_id="test")
    assert report.iloc[-1]["missing_rows"] == 1
    assert report.iloc[-1]["extra_rows"] == 1
    assert set(mismatch["reason"]) == {"missing_actual_row", "extra_actual_row"}
    report, mismatch = compare_frames(pd.concat([a, a]), b, ["qty"], input_rows=2, scope="fixture", run_id="test")
    assert report.iloc[-1]["status"] == "FAIL"
    assert len(mismatch) == 2
    assert set(mismatch["reason"]) == {"duplicate_comparison_key"}


@pytest.mark.regression
@pytest.mark.parametrize("kind,expected_count,price_column", [("books", 651014, "bid_price_1"), ("deals", 1872773, "price")])
def test_real_source_regression(kind, expected_count, price_column):
    import itertools
    import yaml
    root = Path(__file__).resolve().parents[1]
    settings = yaml.safe_load((root / "tests/fixtures/config/settings.yaml").read_text())
    path = root / settings["paths"][kind]
    if not path.is_file():
        pytest.skip(f"Configured real source unavailable: {path}")
    before = path.stat()
    actual = getattr(CsvDataReader(path, path), f"read_{kind}")(settings["security"])
    assert len(actual) == expected_count
    assert actual["created_at"].is_monotonic_increasing
    assert actual["source_id_key"].is_unique
    keyed = actual.set_index("source_id_key")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        samples = list(itertools.islice(csv.DictReader(stream), 20))
    for row in samples:
        output = keyed.loc[str(int(row["id"]))]
        assert output["id"] == row["id"]
        assert output["created_at"] == pd.Timestamp(row["created_at"])
        assert output[price_column] == float(row[price_column])
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
