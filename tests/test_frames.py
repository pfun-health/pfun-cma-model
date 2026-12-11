"""Tests for the polars table helpers and the tables the model hands out.

The expected JSON, CSV and HTML text in this file is what the pandas version
of the package produced for the same tables.
"""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from pfun_cma_model.engine.cma import CMASleepWakeModel
from pfun_cma_model.engine.data_utils import (
    downsample_data,
    format_data,
    interp_missing_data,
)
from pfun_cma_model.engine.fit import estimate_mealtimes
from pfun_cma_model.misc.frames import (
    as_frame,
    hours_to_duration_ns,
    json_float,
    normalized_dict,
    read_csv,
    timedelta_str,
    to_csv,
    to_html,
    to_json,
    to_markdown,
)


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.0, "0.0"),
        (1.0, "1.0"),
        (-0.5, "-0.5"),
        (0.1 + 0.2, "0.3"),
        (1 / 3, "0.3333333333"),
        (123456.123456789012, "123456.123456789"),
        (1e-12, "0.0"),
        (1e-16, "1e-16"),
        (1e17, "1e+17"),
        (math.nan, "null"),
        (math.inf, "null"),
        (None, "null"),
    ],
)
def test_json_float(value, expected):
    assert json_float(value) == expected


def test_hours_to_duration_ns():
    hours = [0.0, 0.5, 1 / 3, 24 / 1023, 7.1, 23.999]
    expected = [
        0,
        1800000000000,
        1199999999998,
        84457478005,
        25560000000000,
        86396400000000,
    ]
    assert hours_to_duration_ns(hours).tolist() == expected


def test_timedelta_str():
    assert timedelta_str(0) == "0 days 00:00:00"
    assert timedelta_str(84457478005) == "0 days 00:01:24.457478005"
    assert timedelta_str(86396400000000) == "0 days 23:59:56.400000"
    assert timedelta_str(-3_600_000_000_000) == "-1 days +23:00:00"


def test_to_json_with_duration_labels():
    df = pl.DataFrame(
        {
            "dt": pl.Series([0, 21600000000000], dtype=pl.Duration("ns")),
            "t": [0.0, 6.0],
            "is_meal": [False, True],
        }
    )
    assert to_json(df, index="dt") == (
        '{"t":{"0":0.0,"21600000":6.0},"is_meal":{"0":false,"21600000":true}}'
    )


def test_to_json_with_float_labels():
    df = pl.DataFrame({"t": [0.0, 1 / 3, 1e-07], "Gt": [0.1, None, 2.5]})
    assert to_json(df, index="t") == (
        '{"Gt":{"0.0":0.1,"0.3333333333333333":null,"1e-07":2.5}}'
    )
    assert to_json(df, index="t", keep_index_column=True).startswith(
        '{"t":{"0.0":0.0,"0.3333333333333333":0.3333333333,"1e-07":0.0000001},"Gt":'
    )


def test_to_json_rejects_repeated_labels():
    df = pl.DataFrame({"t": [1.0, 1.0], "G": [1.5, 2.5]})
    with pytest.raises(ValueError, match="index must be unique"):
        to_json(df, index="t")


def test_to_json_records_and_values():
    df = pl.DataFrame(
        {
            "a": ["a/b", 'é"\\\n\t<x>', None],
            "t": [
                datetime(2021, 1, 1, 0, 0, 0, 123456, tzinfo=timezone.utc),
                None,
                datetime(2021, 1, 2, 0, 0, 0, 999999, tzinfo=timezone.utc),
            ],
            "i": [1, 2, 3],
            "b": [True, None, False],
        }
    )
    assert to_json(df, orient="records") == (
        '[{"a":"a\\/b","t":1609459200123,"i":1,"b":true},'
        '{"a":"\\u00e9\\"\\\\\\n\\t<x>","t":null,"i":2,"b":null},'
        '{"a":null,"t":1609545600999,"i":3,"b":false}]'
    )
    assert to_json(df.select("i")) == '{"i":{"0":1,"1":2,"2":3}}'


def test_to_csv_and_to_html():
    df = pl.DataFrame(
        {"n": [1, 2], "f": [112.0, None], "s": ["x,y", None], "b": [True, False]}
    )
    assert to_csv(df) == 'n,f,s,b\n1,112.0,"x,y",True\n2,,,False\n'
    assert to_csv(df, header=False, columns=["f", "n"]) == "112.0,1\n,2\n"
    html = to_html(df)
    assert html.startswith('<table border="1" class="dataframe">\n  <thead>')
    assert "      <td>112.0</td>" in html
    assert "      <td>NaN</td>" in html
    assert "      <td>True</td>" in html


def test_to_markdown_and_normalized_dict():
    df = pl.DataFrame(
        {
            "dt": pl.Series([0, 3600000000000], dtype=pl.Duration("ns")),
            "t": [0.0, 1.0],
            "G": [0.5, 0.25],
        }
    )
    assert to_markdown(df, index="dt").splitlines()[2] == (
        "| 0 days 00:00:00 |   0 | 0.5  |"
    )
    assert normalized_dict(df, index="dt") == {
        "t.0 days 00:00:00": {0: 0.0},
        "t.0 days 01:00:00": {0: 1.0},
        "G.0 days 00:00:00": {0: 0.5},
        "G.0 days 01:00:00": {0: 0.25},
    }


def test_read_csv_names_blank_and_repeated_columns(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text(
        ",Unnamed: 0,a,a,flag\n0,0,1.5,NA,True\n\n1,1,,x,False\n", encoding="utf8"
    )
    df = read_csv(path)
    assert df.columns == ["Unnamed: 0.1", "Unnamed: 0", "a", "a.1", "flag"]
    assert df.height == 2
    assert df["a"].to_list() == [1.5, None]
    assert df["a.1"].to_list() == [None, "x"]
    assert df["flag"].to_list() == [True, False]


def test_as_frame_accepts_json_shaped_columns():
    df = as_frame({"a": {"0": 1, "1": 2}, "b": {"0": "x", "1": "y"}})
    assert df.to_dict(as_series=False) == {"a": [1, 2], "b": ["x", "y"]}
    assert as_frame({"a": [1, 2]}).height == 2
    assert as_frame(df) is df


def test_model_run_is_a_polars_table():
    model = CMASleepWakeModel(N=5)
    df = model.run()
    assert isinstance(df, pl.DataFrame)
    assert df.columns == [
        "dt",
        "t",
        "c",
        "m",
        "a",
        "I_S",
        "I_E",
        "L",
        "g_0",
        "g_1",
        "g_2",
        "G",
        "is_meal",
    ]
    assert df["dt"].dtype == pl.Duration("ns")
    assert df["t"].to_list() == [0.0, 6.0, 12.0, 18.0, 24.0]
    assert df["is_meal"].to_list() == [False, True, True, True, False]
    assert to_json(df.select("dt", "t", "G"), index="dt") == (
        '{"t":{"0":0.0,"21600000":6.0,"43200000":12.0,"64800000":18.0,"86400000":24.0},'
        '"G":{"0":0.1,"21600000":0.1,"43200000":0.6049578497,"64800000":1.0923679352,'
        '"86400000":0.1017691052}}'
    )


def test_calc_Gt_json_matches_the_pandas_layout():
    model = CMASleepWakeModel()
    gt = model.calc_Gt(t=np.linspace(0, 24, 4))
    assert to_json(gt, index="t") == (
        '{"Gt0":{"0.0":0.0,"8.0":0.7717556516,"16.0":0.0002937201,"24.0":0.0000049613},'
        '"Gt1":{"0.0":0.0,"8.0":0.0,"16.0":0.0062165985,"24.0":0.0000306209},'
        '"Gt2":{"0.0":0.0,"8.0":0.0,"16.0":0.0,"24.0":0.0017335231},'
        '"Gt":{"0.0":0.1,"8.0":0.8717556516,"16.0":0.1065103186,"24.0":0.1017691052}}'
    )


def _five_minute_readings():
    first = datetime(2021, 1, 18, 9, 48, 9)
    utc = [first + timedelta(minutes=5 * i) for i in range(48)]
    values = [100.0 + 30.0 * math.sin(i / 6.0) for i in range(48)]
    values[10] = None
    return pl.DataFrame(
        {
            "ts_utc": [str(stamp) for stamp in utc],
            "ts_local": [str(stamp - timedelta(hours=8)) for stamp in utc],
            "sg": values,
        }
    )


def test_format_data_downsamples_and_orders_by_time_of_day():
    df = format_data(_five_minute_readings(), N=12)
    assert df.columns == ["time", "value", "tod", "t", "G"]
    assert df.height == 12
    assert df["time"].dtype == pl.Datetime("us", "UTC")
    assert df.null_count().row(0) == (0, 0, 0, 0, 0)
    t = df["t"].to_list()
    assert t == sorted(t)
    assert df["G"].min() >= 0.0 and df["G"].max() <= 2.0


def test_downsample_and_interp_missing_data():
    times = [
        datetime(2022, 6, 1, 3, 0, s, tzinfo=timezone.utc) for s in range(0, 60, 6)
    ]
    df = pl.DataFrame(
        {"time": times, "a": [1.0, None, 3.0, 4.0, None, None, 7.0, 8.0, 9.0, 10.0]}
    )
    down = downsample_data(df, N=4)
    # 54 seconds in 3 bins of 18 seconds, counted from midnight
    assert down["time"].to_list() == [
        datetime(2022, 6, 1, 3, 0, 0, tzinfo=timezone.utc),
        datetime(2022, 6, 1, 3, 0, 18, tzinfo=timezone.utc),
        datetime(2022, 6, 1, 3, 0, 36, tzinfo=timezone.utc),
        datetime(2022, 6, 1, 3, 0, 54, tzinfo=timezone.utc),
    ]
    assert down["a"].to_list() == [2.0, 4.0, 8.0, 10.0]
    gaps = pl.DataFrame({"time": times[:4], "a": [1.0, None, None, 4.0]})
    assert interp_missing_data(gaps)["a"].to_list() == [1.0, 2.0, 3.0, 4.0]


def test_estimate_mealtimes_picks_the_largest_rises():
    t = [0.25 * i for i in range(96)]
    glucose = [1.0] * 96
    for start, size in ((28, 0.9), (48, 0.5), (72, 0.7)):  # 7h, 12h, 18h
        for i in range(start, start + 8):
            glucose[i] += size
    data = pl.DataFrame({"t": t, "G": glucose})
    assert estimate_mealtimes(data, n_meals=3).tolist() == pytest.approx(
        [5.95, 11.95, 17.95]
    )
    #: the same times come out when the data carries a `dt` duration column
    with_dt = data.with_columns(
        pl.Series("dt", hours_to_duration_ns(t), dtype=pl.Duration("ns"))
    )
    assert estimate_mealtimes(with_dt, n_meals=3).tolist() == pytest.approx(
        [5.95, 11.95, 17.95]
    )
