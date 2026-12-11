"""Edge cases where the polars code has to behave as the pandas version did.

Each expected value or error here is what the pandas version of the package
gave for the same input.
"""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from pfun_cma_model.engine.data_utils import (
    downsample_data,
    format_data,
    interp_missing_data,
    to_decimal_hours,
    to_decimal_secs,
)
from pfun_cma_model.engine.fit import estimate_mealtimes
from pfun_cma_model.misc.frames import as_frame, read_csv, to_csv, to_html, to_json

HOURLY = [f"2024-01-01T0{h}:00:00+00:00" for h in range(6)]


def _epoch_ns(column: pl.Series) -> list:
    return column.cast(pl.Datetime("ns", "UTC")).cast(pl.Int64).to_list()


# -- reading times ----------------------------------------------------------


def test_format_data_keeps_nanoseconds_of_iso_text():
    records = {
        "time": [
            "2024-01-01T00:00:00.730570673Z",
            "2024-01-01T00:00:00.781523107+00:00",
            "2024-01-01T00:00:02.432903953Z",
        ],
        "value": [80.0, 85.0, 90.0],
    }
    out = format_data(records, N=3)
    # the span is 1.702333280 s; pandas cut it to whole microseconds and then
    # halved it, so each bin is 0.851166499 s wide
    assert _epoch_ns(out["time"]) == [
        1704067200000000000,
        1704067200851166499,
        1704067201702332998,
    ]
    assert out["value"].to_list() == pytest.approx([82.5, 86.25, 90.0], abs=1e-4)


def test_decimal_hours_and_seconds_accept_numpy_datetimes():
    times = np.array(
        ["2024-03-01T01:02:03", "2024-03-01T02:32:03", "2024-03-01T04:02:03"],
        dtype="datetime64[us]",
    )
    assert to_decimal_hours(times).tolist() == [
        17731705.034166668,
        17731706.534166668,
        17731708.034166668,
    ]
    assert to_decimal_secs(times).tolist() == [
        63834138123.0,
        63834143523.0,
        63834148923.0,
    ]
    assert to_decimal_secs(times.astype("datetime64[ns]")).tolist() == [
        63834138123.0,
        63834143523.0,
        63834148923.0,
    ]


def test_decimal_seconds_count_elapsed_time_across_a_dst_change():
    # 01:30 EST to 03:30 EDT on the day the clocks go forward is one hour
    local = pl.Series(
        [
            datetime(2024, 3, 10, 6, 30),
            datetime(2024, 3, 10, 7, 30),
            datetime(2024, 3, 10, 8, 30),
        ]
    )
    local = local.dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    assert [t.hour for t in local.to_list()] == [1, 3, 4]
    assert to_decimal_secs(local).tolist() == [
        63834917400.0,
        63834921000.0,
        63834924600.0,
    ]


# -- glucose values that are not numbers ------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        [100.0, "oops", 120.0, 130.0, 140.0, 150.0],
        ["100", "oops", "120", "130", "140", "150"],
        ["", "110", "120", "130", "140", "150"],
    ],
)
def test_format_data_rejects_a_reading_that_is_not_a_number(values):
    with pytest.raises(ValueError, match="could not convert string to float"):
        format_data({"time": HOURLY, "value": values}, N=4)


@pytest.mark.parametrize(
    "values",
    [
        ["100", "110", "120", "130", "140", "150"],
        [100.0, "110", 120.0, 130.0, 140.0, 150.0],
    ],
)
def test_format_data_does_not_average_text_readings(values):
    with pytest.raises(TypeError, match="does not support operation 'mean'"):
        format_data({"time": HOURLY, "value": values}, N=4)


def test_format_data_still_fills_a_missing_reading():
    out = format_data(
        {"time": HOURLY, "value": [100.0, None, 120.0, 130.0, 140.0, 150.0]}, N=6
    )
    assert out["value"].to_list() == [100.0, 110.0, 120.0, 130.0, 140.0, 150.0]


def test_as_frame_keeps_a_mixed_column_as_text():
    df = as_frame({"a": [1.5, "x", None], "b": [1, 2, 3]})
    assert df["a"].to_list() == ["1.5", "x", None]
    assert df["b"].to_list() == [1, 2, 3]


def test_as_frame_raises_value_error_for_columns_of_different_lengths():
    with pytest.raises(ValueError, match="All arrays must be of the same length"):
        as_frame({"time": HOURLY[:3], "value": [1.0, 2.0]})


def test_fit_route_answers_400_for_columns_of_different_lengths():
    from fastapi.testclient import TestClient

    from pfun_cma_model.app import app

    client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))
    response = client.post(
        "/model/fit",
        json={
            "data": {"time": HOURLY[:3], "value": [100.0, 110.0]},
            "config": json.dumps({"N": 24}),
        },
    )
    assert response.status_code == 400
    assert response.json()["exception_type"] == "ValueError"
    assert response.json()["exception"] == "All arrays must be of the same length"


# -- missing data and downsampling ------------------------------------------


def test_interp_missing_data_leaves_a_complete_text_column_alone():
    times = [datetime(2024, 1, 1, 0, i) for i in range(3)]
    df = pl.DataFrame({"time": times, "a": [1.0, None, 3.0], "sensor": ["x", "y", "z"]})
    out = interp_missing_data(df)
    assert out["a"].to_list() == [1.0, 2.0, 3.0]
    assert out["sensor"].to_list() == ["x", "y", "z"]
    gap = pl.DataFrame({"time": times, "sensor": ["x", None, "z"]})
    with pytest.raises(TypeError):
        interp_missing_data(gap)


@pytest.mark.parametrize(
    "zone, offset_hours",
    [("Etc/GMT-1", 1), ("America/New_York", -5), ("UTC", 0)],
)
def test_downsample_counts_bins_from_local_midnight(zone, offset_hours):
    # hourly readings 0..4 from local midnight through 04:00
    start = datetime(2024, 1, 1) - timedelta(hours=offset_hours)
    times = pl.Series("time", [start + timedelta(hours=i) for i in range(5)])
    times = times.dt.replace_time_zone("UTC").dt.convert_time_zone(zone)
    out = downsample_data(
        pl.DataFrame({"time": times, "v": [0.0, 1.0, 2.0, 3.0, 4.0]}), N=3
    )
    assert out["v"].to_list() == [0.5, 2.5, 4.0]
    assert out["time"].dtype.time_zone == zone
    assert [(t.hour, t.utcoffset()) for t in out["time"].to_list()] == [
        (h, timedelta(hours=offset_hours)) for h in (0, 2, 4)
    ]


def test_downsample_keeps_naive_times_naive():
    times = [datetime(2024, 1, 1, h) for h in range(5)]
    out = downsample_data(
        pl.DataFrame({"time": times, "v": [0.0, 1.0, 2.0, 3.0, 4.0]}), N=3
    )
    assert out["time"].to_list() == [datetime(2024, 1, 1, h) for h in (0, 2, 4)]
    assert out["v"].to_list() == [0.5, 2.5, 4.0]


def test_downsample_steps_in_elapsed_time_across_a_dst_change():
    # nine readings 53 minutes apart from 22:10 EST on 9 March 2024
    first = datetime(2024, 3, 10, 3, 10, tzinfo=timezone.utc)
    times = pl.Series("time", [first + timedelta(minutes=53 * i) for i in range(9)])
    times = times.dt.convert_time_zone("America/New_York")
    out = downsample_data(
        pl.DataFrame({"time": times, "v": [float(i) for i in range(9)]}), N=4
    )
    assert [t.isoformat() for t in out["time"].to_list()] == [
        "2024-03-09T21:12:00-05:00",
        "2024-03-09T23:33:20-05:00",
        "2024-03-10T01:54:40-05:00",
        "2024-03-10T05:16:00-04:00",
    ]
    assert out["v"].to_list() == [0.5, 3.0, 5.5, 7.5]


# -- meal time estimates ----------------------------------------------------


def test_estimate_mealtimes_reads_compound_frequencies():
    t = np.linspace(0, 23.9, 200)
    data = pl.DataFrame({"t": t, "G": np.sin(t / 3.0) + 0.1 * np.cos(t * 2)})
    expected = [1.45, 17.95, 19.45, 20.95]
    for freq in ("90min", "1h30min", "1h 30min", "1.5h"):
        assert estimate_mealtimes(data, tm_freq=freq).tolist() == pytest.approx(
            expected
        )
    assert estimate_mealtimes(data, tm_freq="1h30min15s").tolist() == pytest.approx(
        [1.4541666666666666, 18.0, 19.504166666666666, 21.008333333333333]
    )
    with pytest.raises(ValueError):
        estimate_mealtimes(data, tm_freq="1h30")


# -- CSV and HTML -----------------------------------------------------------


def test_read_csv_reads_whole_numbers_with_gaps_as_floats(tmp_path):
    path = tmp_path / "gaps.csv"
    path.write_text("x,y,z\n1,a,true\nNA,b,\n3,c,false\n", encoding="utf-8")
    df = read_csv(path)
    assert df["x"].dtype == pl.Float64
    assert to_json(df) == (
        '{"x":{"0":1.0,"1":null,"2":3.0},"y":{"0":"a","1":"b","2":"c"},'
        '"z":{"0":true,"1":null,"2":false}}'
    )
    assert to_csv(df) == "x,y,z\n1.0,a,True\n,b,\n3.0,c,False\n"
    cells = [line.strip() for line in to_html(df).splitlines() if "<td>" in line]
    assert cells == [
        "<td>1.0</td>",
        "<td>a</td>",
        "<td>True</td>",
        "<td>NaN</td>",
        "<td>b</td>",
        "<td>NaN</td>",
        "<td>3.0</td>",
        "<td>c</td>",
        "<td>False</td>",
    ]
    full = tmp_path / "full.csv"
    full.write_text("x\n1\n2\n", encoding="utf-8")
    assert read_csv(full)["x"].dtype == pl.Int64


def test_read_csv_keeps_a_line_of_other_whitespace(tmp_path):
    path = tmp_path / "nbsp.csv"
    path.write_text("v\n \n \t\nword\n", encoding="utf-8")
    assert read_csv(path)["v"].to_list() == [" ", "word"]


def test_to_html_writes_long_text_in_full():
    long_text = "w" * 80
    html = to_html(pl.DataFrame({"s": [long_text, "short"], "n": [1, 2]}))
    assert f"<td>{long_text}</td>" in html
    assert "..." not in html
