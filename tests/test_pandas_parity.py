"""Edge cases where the polars code has to behave as the pandas version did.

Each expected value or error here is what the pandas version of the package
gave for the same input.
"""

import gc
import io
import json
import pickle
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from pfun_cma_model.engine import data_utils
from pfun_cma_model.engine.data_utils import (
    downsample_data,
    format_data,
    interp_missing_data,
    to_decimal_days,
    to_decimal_hours,
    to_decimal_secs,
    to_tod_hours,
)
from pfun_cma_model.engine.fit import estimate_mealtimes
from pfun_cma_model.misc.frames import (
    NanoDatetime,
    NanoTimedelta,
    as_frame,
    normalized_dict,
    read_csv,
    to_csv,
    to_html,
    to_json,
    to_markdown,
)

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


# -- second review round ----------------------------------------------------


def _scenario(recommendations, parameters=None):
    return {
        "forecasted_events": "evening low",
        "qualitative_description": "desc",
        "parameters": (
            {"Cm": {"value": 0.5, "description": "x", "stderr": 0.1}}
            if parameters is None
            else parameters
        ),
        "health_info": {"age": 40, "sex": "f"},
        "recommendations": recommendations,
    }


def test_save2duckdb_stores_an_empty_mapping_as_an_empty_map(tmp_path):
    import duckdb

    from pfun_cma_model.db import save2duckdb

    db_path = str(tmp_path / "recs.db")
    # a scenario generated without recommendations
    save2duckdb(pl.DataFrame([_scenario({})], strict=False), db_path=db_path)
    save2duckdb(pl.DataFrame([_scenario({})], strict=False), db_path=db_path)
    with duckdb.connect(db_path) as con:
        types = {row[0]: row[1] for row in con.sql("DESCRIBE cma_recs").fetchall()}
        rows = con.sql("SELECT recommendations FROM cma_recs").fetchall()
    # the type and the rows the pandas version stored
    assert types["recommendations"] == "MAP(INTEGER, INTEGER)"
    assert rows == [({},), ({},), ({},)]


def test_save2duckdb_stores_an_empty_mapping_inside_a_struct(tmp_path):
    import duckdb

    from pfun_cma_model.db import save2duckdb

    db_path = str(tmp_path / "nested.db")
    frame = pl.DataFrame([{"a": 1, "p": {"x": {}, "y": 2}, "q": [{}]}], strict=False)
    save2duckdb(frame, db_path=db_path, table_id="t")
    with duckdb.connect(db_path) as con:
        types = {row[0]: row[1] for row in con.sql("DESCRIBE t").fetchall()}
        rows = con.sql("SELECT p, q FROM t").fetchall()
    assert types["p"].startswith("STRUCT(x MAP(INTEGER, INTEGER), y ")
    assert types["q"] == "MAP(INTEGER, INTEGER)[]"
    assert rows[0] == ({"x": {}, "y": 2}, [{}])


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Int32, pl.UInt8])
def test_plot_table_joins_whole_number_times_with_decimal_hours(dtype):
    from pfun_cma_model.engine.cma_plot import CMAPlotConfig

    data = pl.DataFrame(
        {"t": pl.Series([0, 12, 24], dtype=dtype), "G": [100.0, 110.0, 90.0]}
    )
    soln = pl.DataFrame(
        {
            "t": [0.0, 0.5, 6.0, 12.0, 18.0, 24.0],
            "G": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
            "c": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        }
    )
    out = CMAPlotConfig.combine_dataframes(data, CMAPlotConfig.setup_solution(soln))
    assert out.columns == ["t", "G", "G_soln", "c"]
    assert out.rows() == [
        (0.0, 100.0, 1.0, 0.1),
        (0.5, None, 1.1, 0.2),
        (6.0, None, 1.2, 0.3),
        (12.0, 110.0, 1.3, 0.4),
        (18.0, None, 1.4, 0.5),
        (24.0, 90.0, 1.5, 0.6),
    ]


def test_plot_table_joins_decimal_hours_with_whole_number_solution_times():
    from pfun_cma_model.engine.cma_plot import CMAPlotConfig

    data = pl.DataFrame({"t": [0.0, 0.5, 13.0], "G": [100.0, 110.0, 90.0]})
    soln = pl.DataFrame({"t": [0, 6, 12], "G_soln": [1.0, 2.0, 3.0]})
    out = CMAPlotConfig.combine_dataframes(data, soln)
    assert out.rows() == [
        (0.0, 100.0, 1.0),
        (0.5, 110.0, None),
        (6.0, None, 2.0),
        (12.0, None, 3.0),
        (13.0, 90.0, None),
    ]


def test_format_data_keeps_the_nanoseconds_of_a_pandas_table():
    pd = pytest.importorskip("pandas")
    times = pd.to_datetime(
        [
            "2026-01-01T00:00:00.000000900Z",
            "2026-01-01T00:00:00.5Z",
            "2026-01-01T00:00:01.000000100Z",
        ]
    )
    table = pd.DataFrame({"time": times, "value": [100.0, 110.0, 120.0]})
    frame = as_frame(table)
    assert frame["time"].dtype == pl.Datetime("ns", "UTC")
    assert frame["time"].cast(pl.Int64).to_list() == [
        1767225600000000900,
        1767225600500000000,
        1767225601000000100,
    ]
    out = format_data(table, N=3)
    # bins 499999000 ns wide, as pandas made them
    assert _epoch_ns(out["time"]) == [
        1767225600000000000,
        1767225600499999000,
        1767225600999998000,
    ]
    assert out["value"].to_list() == [100.0, 110.0, 120.0]


def test_as_frame_keeps_pandas_time_zones_timedeltas_and_missing_times():
    pd = pytest.importorskip("pandas")
    utc = pd.to_datetime([900, None, 1_000_000_100], unit="ns", utc=True)
    table = pd.DataFrame(
        {
            "utc": utc,
            "ny": utc.tz_convert("America/New_York"),
            "naive": utc.tz_localize(None),
            "micros": pd.to_datetime([1, 2, 3], unit="us", utc=True),
            "span": pd.to_timedelta([900, None, -1_500_000_001], unit="ns"),
        }
    )
    frame = as_frame(table)
    assert frame.schema == {
        "utc": pl.Datetime("ns", "UTC"),
        "ny": pl.Datetime("ns", "America/New_York"),
        "naive": pl.Datetime("ns"),
        "micros": pl.Datetime("us", "UTC"),
        "span": pl.Duration("ns"),
    }
    for name in ("utc", "ny", "naive"):
        assert frame[name].cast(pl.Int64).to_list() == [900, None, 1_000_000_100]
    assert frame["span"].cast(pl.Int64).to_list() == [900, None, -1_500_000_001]


def test_as_frame_keeps_a_fixed_utc_offset():
    start = datetime(2026, 1, 1, 0, 2, tzinfo=timezone.utc)
    minus5 = [
        (start + timedelta(minutes=4 * i)).astimezone(timezone(timedelta(hours=-5)))
        for i in range(3)
    ]
    plus0530 = [t.astimezone(timezone(timedelta(hours=5, minutes=30))) for t in minus5]
    frame = as_frame({"whole": minus5, "half": plus0530})
    # a whole-hour offset has a fixed zone; any other offset is kept as ISO text
    assert frame["whole"].dtype == pl.Datetime("us", "Etc/GMT+5")
    assert frame["whole"].to_list()[0].utcoffset() == timedelta(hours=-5)
    assert frame["half"].to_list() == [t.isoformat() for t in plus0530]


@pytest.mark.parametrize(
    "offset, first_times",
    [
        # the pandas version read the offset in seconds and applied it as hours
        (timedelta(hours=-5), [1702425600000000000, 1702437560000000000]),
        (timedelta(hours=5, minutes=30), [1838505600000000000, 1838517560000000000]),
    ],
)
def test_format_data_uses_the_fixed_offset_of_python_datetimes(offset, first_times):
    start = datetime(2026, 1, 1, 0, 2, tzinfo=timezone.utc)
    times = [
        (start + timedelta(minutes=4 * i)).astimezone(timezone(offset))
        for i in range(300)
    ]
    values = (100 + 30 * np.sin(np.arange(300) / 25)).tolist()
    for records in (
        {"time": times, "value": values},
        [{"time": t, "value": v} for t, v in zip(times, values)],
    ):
        out = format_data(records, N=7)
        assert _epoch_ns(out["time"])[:2] == first_times
        assert out["tod"].to_list()[:2] == pytest.approx([5 / 3, 5.0])


@pytest.mark.parametrize(
    "position, error, message",
    [
        (0, ValueError, "NaTType does not support utcoffset"),
        (5, AttributeError, "'NaTType' object has no attribute 'components'"),
    ],
)
def test_format_data_stops_at_a_missing_time_as_before(position, error, message):
    times = [f"2024-01-01T{h:02d}:00:00+00:00" for h in range(24)]
    times[position] = None
    records = {"time": times, "value": [80.0 + h for h in range(24)]}
    with pytest.raises(error, match=message):
        format_data(records, N=6)


def test_time_helpers_keep_the_nanoseconds_of_pandas_timestamps():
    pd = pytest.importorskip("pandas")
    from pfun_cma_model.engine import data_utils

    times = pd.Series(
        pd.to_datetime([0, 1_000_000_900, 2_000_000_100], unit="ns", utc=True)
    )
    assert data_utils._epoch_ns(times).tolist() == [0, 1_000_000_900, 2_000_000_100]
    # at this size a float holds seconds to a few microseconds, as in pandas
    assert np.diff(to_decimal_secs(times)).tolist() == [1.0, 1.0]


CSV_BYTES = (
    "time,value,note,n\n"
    "2026-01-01T00:00:00Z,100.5,a,1\n"
    "\n"
    '2026-01-01T00:05:00Z,,"x,y",\n'
    "2026-01-01T00:10:00Z,98,café,3\n"
).encode("utf-8")
CSV_ROWS = [
    ("2026-01-01T00:00:00Z", 100.5, "a", 1.0),
    ("2026-01-01T00:05:00Z", None, "x,y", None),
    ("2026-01-01T00:10:00Z", 98.0, "café", 3.0),
]


def _packed_csv(folder, name):
    import bz2
    import gzip
    import io
    import lzma
    import tarfile
    import zipfile

    path = folder / name
    lower = name.lower()
    if lower.endswith((".tar", ".tar.gz", ".tar.bz2", ".tar.xz")):
        mode = {"tar": "w", "gz": "w:gz", "bz2": "w:bz2", "xz": "w:xz"}[
            lower.rsplit(".", 1)[1]
        ]
        with tarfile.open(path, mode) as archive:
            info = tarfile.TarInfo("readings.csv")
            info.size = len(CSV_BYTES)
            archive.addfile(info, io.BytesIO(CSV_BYTES))
    elif lower.endswith(".zip"):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("readings.csv", CSV_BYTES)
    else:
        pack = {"gz": gzip.compress, "bz2": bz2.compress, "xz": lzma.compress}.get(
            lower.rsplit(".", 1)[1], bytes
        )
        path.write_bytes(pack(CSV_BYTES))
    return path


@pytest.mark.parametrize(
    "name",
    [
        "readings.csv",
        "readings.csv.gz",
        "READINGS.CSV.GZ",
        "readings.csv.bz2",
        "readings.csv.xz",
        "readings.zip",
        "readings.tar",
        "readings.tar.gz",
        "readings.tar.bz2",
        "readings.tar.xz",
    ],
)
def test_read_csv_unpacks_a_compressed_file_by_its_name(tmp_path, name):
    df = read_csv(_packed_csv(tmp_path, name))
    assert df.columns == ["time", "value", "note", "n"]
    assert df.rows() == CSV_ROWS


def test_read_csv_wants_one_file_in_an_archive(tmp_path):
    import zipfile

    two = tmp_path / "two.zip"
    with zipfile.ZipFile(two, "w") as archive:
        archive.writestr("a.csv", CSV_BYTES)
        archive.writestr("b.csv", CSV_BYTES)
    with pytest.raises(ValueError, match="Multiple files found in ZIP file"):
        read_csv(two)
    none = tmp_path / "none.zip"
    zipfile.ZipFile(none, "w").close()
    with pytest.raises(ValueError, match="Zero files found in ZIP file"):
        read_csv(none)


def test_read_csv_reads_open_files(tmp_path):
    import io

    path = _packed_csv(tmp_path, "readings.csv")
    with open(path, "rb") as handle:
        assert read_csv(handle).rows() == CSV_ROWS
    with open(path, newline="", encoding="utf-8") as handle:
        assert read_csv(handle).rows() == CSV_ROWS
    assert read_csv(io.BytesIO(CSV_BYTES)).rows() == CSV_ROWS


def test_read_csv_does_not_guess_compression_from_the_contents(tmp_path):
    import gzip

    path = tmp_path / "really_gzip.csv"
    path.write_bytes(gzip.compress(CSV_BYTES))
    with pytest.raises(UnicodeDecodeError):
        read_csv(path)


def test_to_json_writes_dicts_and_lists_as_objects_and_arrays():
    frame = as_frame(
        {
            "c": [
                {"a": [1, {"b": None, "c": 1.5}], "d": "x/y"},
                [1, "a", 2.5, None, True, [1], {"k": 1}],
                {"f": 0.1, "g": 1.0, "h": 1e20, "j": float("nan"), "l": 1 / 3},
                {},
                "s",
                None,
            ]
        }
    )
    # the text DataFrame.to_json(orient="records") gave for the same cells
    assert to_json(frame, orient="records") == (
        '[{"c":{"a":[1,{"b":null,"c":1.5}],"d":"x\\/y"}},'
        '{"c":[1,"a",2.5,null,true,[1],{"k":1}]},'
        '{"c":{"f":0.1,"g":1.0,"h":1e+20,"j":null,"l":0.3333333333}},'
        '{"c":{}},{"c":"s"},{"c":null}]'
    )
    assert to_json(as_frame({"c": [{"value": 1}, [1, 2]]})) == (
        '{"c":{"0":{"value":1},"1":[1,2]}}'
    )


def test_to_json_keeps_each_dict_as_it_was_given():
    # polars alone would give both dicts both keys
    frame = as_frame({"c": [{"value": 1}, {"other": 2}]})
    assert to_json(frame, orient="records") == '[{"c":{"value":1}},{"c":{"other":2}}]'


def test_to_json_writes_times_inside_a_dict_as_milliseconds():
    cell = {
        "t": datetime(2026, 1, 1, 12, tzinfo=timezone.utc),
        "n": datetime(2026, 1, 1, 12, 0, 0, 123456),
        "td": timedelta(seconds=1.5),
    }
    assert to_json(as_frame({"c": [cell]}), orient="records") == (
        '[{"c":{"t":1767268800000,"n":1767268800123,"td":1500}}]'
    )


def test_to_json_writes_polars_struct_and_list_columns_as_containers():
    frame = pl.DataFrame({"s": [{"value": 1, "x": None}], "l": [[1.5, 2.0]]})
    assert (
        to_json(frame, orient="records") == '[{"s":{"value":1,"x":null},"l":[1.5,2.0]}]'
    )


def test_csv_and_html_show_nested_cells_as_pandas_did():
    frame = as_frame(
        {"id": [1, 2, 3], "c": [{"value": 1, "f": 0.5}, [1, "a", None], 1 / 3]}
    )
    assert to_csv(frame) == (
        "id,c\n1,\"{'value': 1, 'f': 0.5}\"\n2,\"[1, 'a', None]\"\n3,0.3333333333333333\n"
    )
    html = to_html(frame)
    assert "<td>{'value': 1, 'f': 0.5}</td>" in html
    assert "<td>[1, a, None]</td>" in html
    assert "<td>0.333333</td>" in html


# -- rows and records -------------------------------------------------------


def test_as_frame_reads_records_like_the_same_data_in_columns():
    records = [{"c": {"value": 1}}, {"c": {"other": 2}}]
    frame = as_frame(records)
    assert to_json(frame) == '{"c":{"0":{"value":1},"1":{"other":2}}}'
    assert to_json(frame, orient="records") == '[{"c":{"value":1}},{"c":{"other":2}}]'
    assert to_json(frame) == to_json(as_frame({"c": [r["c"] for r in records]}))
    # lists keep their own items too
    assert to_json(as_frame([{"a": [1, "x"]}, {"a": [2.5]}])) == (
        '{"a":{"0":[1,"x"],"1":[2.5]}}'
    )


def test_as_frame_fills_keys_a_record_lacks_and_keeps_their_first_order():
    frame = as_frame([{"a": 1, "b": "x"}, {"a": 2}, {"b": "z", "c": 1.5}])
    assert frame.columns == ["a", "b", "c"]
    assert to_json(frame) == (
        '{"a":{"0":1.0,"1":2.0,"2":null},"b":{"0":"x","1":null,"2":"z"},'
        '"c":{"0":null,"1":null,"2":1.5}}'
    )
    # a key that first appears after many records is still a column
    late = as_frame([{"a": i} for i in range(150)] + [{"a": 1, "late": 2}])
    assert late.columns == ["a", "late"]


def test_as_frame_reads_whole_numbers_with_gaps_as_floats():
    assert to_json(as_frame({"a": [1, None]})) == '{"a":{"0":1.0,"1":null}}'
    assert to_csv(as_frame([{"a": 1, "k": "x"}, {"a": None, "k": "y"}])) == (
        "a,k\n1.0,x\n,y\n"
    )
    assert as_frame({"a": [1, 2]})["a"].dtype == pl.Int64


def test_as_frame_reads_lists_of_rows_and_of_plain_values():
    assert to_json(as_frame([[1, 2], [3, 4]])) == (
        '{"0":{"0":1,"1":3},"1":{"0":2,"1":4}}'
    )
    assert to_json(as_frame([(1, "a"), (3, "b")])) == (
        '{"0":{"0":1,"1":3},"1":{"0":"a","1":"b"}}'
    )
    assert to_json(as_frame([1, 2, 3])) == '{"0":{"0":1,"1":2,"2":3}}'
    # a short row is padded, as pandas padded it
    assert as_frame([["x", 1.5], ["y"]]).rows() == [("x", 1.5), ("y", None)]


@pytest.mark.parametrize("data", [{"time": HOURLY[0], "value": 1.0}, {"a": None}])
def test_as_frame_wants_rows_for_a_mapping_of_plain_values(data):
    with pytest.raises(ValueError, match="If using all scalar values"):
        as_frame(data)


@pytest.mark.parametrize(
    "data, status, error",
    [
        ({"time": HOURLY[0], "value": 1.0}, 400, "ValueError"),
        ({"time": list(range(6)), "value": [1.0] * 6}, 400, "ValueError"),
        ({"time": [[t] for t in HOURLY], "value": [1.0] * 6}, 400, "ValueError"),
        ({"time": [{"a": 1}] * 6, "value": [1.0] * 6}, 400, "ValueError"),
        ({"time": [True] * 6, "value": [1.0] * 6}, 500, "TypeError"),
        ({"time": HOURLY, "value": [{"a": 1}] * 6}, 500, "TypeError"),
        ({"time": HOURLY, "value": [[1.0]] * 6}, 400, "ValueError"),
        ({"time": HOURLY, "value": [None] * 6}, 500, "TypeError"),
        (
            json.dumps([[t, 1.0] if i else [t] for i, t in enumerate(HOURLY)]),
            500,
            "RuntimeError",
        ),
    ],
)
def test_fit_route_keeps_its_answers_for_unreadable_tables(data, status, error):
    from fastapi.testclient import TestClient

    from pfun_cma_model.app import app

    client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))
    config = json.dumps({"N": 3})
    response = client.post("/model/fit", json={"data": data, "config": config})
    assert response.status_code == status
    assert response.json()["exception_type"] == error


# -- streams the caller owns ------------------------------------------------


@pytest.mark.parametrize("mode", ["bytes", "text", "rb", "r"])
def test_read_csv_leaves_the_callers_stream_open(tmp_path, mode):
    content = "a,b\n1,2\n3,4\n"
    path = tmp_path / "t.csv"
    path.write_text(content)
    handle = {
        "bytes": lambda: io.BytesIO(content.encode()),
        "text": lambda: io.StringIO(content),
        "rb": lambda: open(path, "rb"),
        "r": lambda: open(path, "r"),
    }[mode]()
    with handle:
        assert read_csv(handle).rows() == [(1, 2), (3, 4)]
        gc.collect()
        assert not handle.closed
        assert handle.tell() == len(content) and not handle.read()
        handle.seek(0)
        assert read_csv(handle).height == 2  # and it can be read again


# -- times written out ------------------------------------------------------


def _stamps(values: list, unit: str = "ns", zone: str | None = "UTC") -> pl.Series:
    column = pl.Series("time", values, dtype=pl.Int64).cast(pl.Datetime(unit))
    if zone is None:
        return column
    return column.dt.replace_time_zone("UTC").dt.convert_time_zone(zone)


NANO_TIMES = [1704067200851166499, 1704067500000000001, None]


def test_normalized_dict_keeps_nanoseconds():
    frame = pl.DataFrame({"time": _stamps(NANO_TIMES), "G": [1.0, 2.0, 3.0]})
    cells = normalized_dict(frame)
    first = cells["time.0"][0]
    assert isinstance(first, datetime) and first.nanosecond == 499
    assert first.isoformat() == "2024-01-01T00:00:00.851166499+00:00"
    assert str(first) == "2024-01-01 00:00:00.851166499+00:00"
    assert cells["time.1"][0].isoformat() == "2024-01-01T00:05:00.000000001+00:00"
    assert cells["time.2"][0] is None
    # in another zone, and as row labels
    york = pl.DataFrame(
        {"time": _stamps(NANO_TIMES[:2], zone="America/New_York"), "G": [1.0, 2.0]}
    )
    assert normalized_dict(york)["time.0"][0].isoformat() == (
        "2023-12-31T19:00:00.851166499-05:00"
    )
    assert list(normalized_dict(york, index="time")) == [
        "G.2023-12-31 19:00:00.851166499-05:00",
        "G.2023-12-31 19:05:00.000000001-05:00",
    ]
    # whole microseconds are plain datetimes, as before
    micro = pl.DataFrame({"time": _stamps([1704067200851166], unit="us")})
    assert type(normalized_dict(micro)["time.0"][0]) is datetime


def test_fit_result_tables_are_dumped_with_their_nanoseconds():
    records = {
        "time": [
            "2024-01-01T00:00:00.730570673Z",
            "2024-01-01T00:00:00.781523107+00:00",
            "2024-01-01T00:00:02.432903953Z",
        ],
        "value": [80.0, 85.0, 90.0],
    }
    # what CMAFitResult.model_dump() does with its formatted_data table
    dump = normalized_dict(format_data(records, N=3), index="t", keep_index_column=True)
    times = {k: v[0] for k, v in dump.items() if k.startswith("time.")}
    assert {k: v.isoformat() for k, v in times.items()} == {
        "time.0.0": "2024-01-01T00:00:00+00:00",
        "time.0.0002777776221621982": "2024-01-01T00:00:00.851166499+00:00",
        "time.0.0005555555555555556": "2024-01-01T00:00:01.702332998+00:00",
    }
    assert [v.nanosecond for v in times.values()] == [0, 499, 998]


def test_csv_html_and_markdown_keep_nanoseconds_and_time_zones():
    frame = pl.DataFrame({"time": _stamps(NANO_TIMES), "G": [1.0, 2.0, 3.0]})
    assert to_csv(frame) == (
        "time,G\n2024-01-01 00:00:00.851166499+00:00,1.0\n"
        "2024-01-01 00:05:00.000000001+00:00,2.0\n,3.0\n"
    )
    html = to_html(frame)
    assert "<td>2024-01-01 00:00:00.851166499+00:00</td>" in html
    assert "<td>NaT</td>" in html
    assert to_markdown(frame) == (
        "| time                                |   G |\n"
        "|:------------------------------------|----:|\n"
        "| 2024-01-01 00:00:00.851166499+00:00 |   1 |\n"
        "| 2024-01-01 00:05:00.000000001+00:00 |   2 |\n"
        "| NaT                                 |   3 |"
    )
    york = pl.DataFrame(
        {"time": _stamps(NANO_TIMES, zone="America/New_York"), "G": [1.0, 2.0, 3.0]}
    )
    assert to_csv(york).splitlines()[1] == "2023-12-31 19:00:00.851166499-05:00,1.0"
    # a value in a zone shows only the digits it has
    micro = pl.DataFrame(
        {
            "time": _stamps([1704067200851166, 1704067500000000], unit="us"),
            "G": [1.0, 2.0],
        }
    )
    assert to_csv(micro) == (
        "time,G\n2024-01-01 00:00:00.851166+00:00,1.0\n2024-01-01 00:05:00+00:00,2.0\n"
    )


def test_csv_and_html_write_a_column_without_a_zone_all_alike():
    nano = pl.DataFrame(
        {
            "time": _stamps([1704067200851166499, 1704067500000000000], zone=None),
            "G": [1.0, 2.0],
        }
    )
    assert to_csv(nano) == (
        "time,G\n2024-01-01 00:00:00.851166499,1.0\n2024-01-01 00:05:00.000000000,2.0\n"
    )
    assert "<td>2024-01-01 00:05:00.000000000</td>" in to_html(nano)
    assert "| 2024-01-01 00:05:00           |" in to_markdown(nano)  # one by one here
    milli = pl.DataFrame(
        {
            "time": _stamps([1704067200500, 1704067500000, None], "ms", None),
            "G": [1.0, 2.0, 3.0],
        }
    )
    assert to_csv(milli) == (
        "time,G\n2024-01-01 00:00:00.500,1.0\n2024-01-01 00:05:00.000,2.0\n,3.0\n"
    )
    days = pl.DataFrame(
        {
            "time": _stamps([1704067200000, 1710028800000, None], "ms", None),
            "G": [1.0, 2.0, 3.0],
        }
    )
    assert to_csv(days) == "time,G\n2024-01-01,1.0\n2024-03-10,2.0\n,3.0\n"
    assert "<td>2024-03-10</td>" in to_html(days) and "<td>NaT</td>" in to_html(days)


def test_durations_are_written_as_pandas_wrote_them():
    spans = pl.Series("d", [1_000_000_001, 3_600_000_000_000, None], dtype=pl.Int64)
    frame = pl.DataFrame({"d": spans.cast(pl.Duration("ns")), "G": [1.0, 2.0, 3.0]})
    assert to_csv(frame) == (
        "d,G\n0 days 00:00:01.000000001,1.0\n0 days 01:00:00,2.0\n,3.0\n"
    )
    assert "<td>0 days 00:00:01.000000001</td>" in to_html(frame)
    assert "| 0 days 00:00:01.000000001 |   1 |" in to_markdown(frame)
    assert "| NaT                       |   3 |" in to_markdown(frame)
    cell = normalized_dict(frame)["d.0"][0]
    assert isinstance(cell, timedelta) and cell.nanoseconds == 1
    assert str(cell) == "0 days 00:00:01.000000001"
    whole = pl.Series("d", [172_800_000, None, 0], dtype=pl.Int64).cast(
        pl.Duration("ms")
    )
    days = pl.DataFrame({"d": whole, "G": [1.0, 2.0, 3.0]})
    assert to_csv(days) == "d,G\n2 days,1.0\n,2.0\n0 days,3.0\n"
    assert "<td>2 days</td>" in to_html(days) and "<td>NaT</td>" in to_html(days)


def test_to_json_writes_a_missing_row_label():
    frame = pl.DataFrame(
        {"time": _stamps([1704067200851166499, None]), "x": [1.0, 2.0]}
    )
    assert to_json(frame, index="time") == '{"x":{"1704067200851":1.0,"null":2.0}}'
    assert list(normalized_dict(frame, index="time")) == [
        "x.2024-01-01 00:00:00.851166499+00:00",
        "x.NaT",
    ]
    numbers = pl.DataFrame({"k": [1.5, None], "x": [1.0, 2.0]})
    assert to_json(numbers, index="k") == '{"x":{"1.5":1.0,"nan":2.0}}'


def test_nano_datetime_and_timedelta_compare_and_copy_with_their_nanoseconds():
    base = datetime(2024, 1, 1, 0, 0, 0, 851166, tzinfo=timezone.utc)
    stamp = NanoDatetime.of(base, 499)
    assert stamp != base and stamp > base and not stamp < base
    assert stamp == NanoDatetime.of(base, 499) and hash(stamp) == hash(
        NanoDatetime.of(base, 499)
    )
    assert stamp < NanoDatetime.of(base, 500) < base + timedelta(microseconds=1)
    assert stamp.isoformat(timespec="seconds") == "2024-01-01T00:00:00+00:00"
    assert (
        stamp.isoformat(timespec="nanoseconds") == "2024-01-01T00:00:00.851166499+00:00"
    )
    assert stamp.year == 2024 and stamp.utcoffset() == timedelta(0)
    copy = pickle.loads(pickle.dumps(stamp))
    assert copy == stamp and copy.nanosecond == 499
    span = NanoTimedelta.of(timedelta(seconds=1), 1)
    assert span != timedelta(seconds=1) and span > timedelta(seconds=1)
    assert span.total_nanoseconds() == 1_000_000_001
    assert pickle.loads(pickle.dumps(span)) == span


def test_times_before_1970_and_negative_spans_keep_their_nanoseconds():
    counts = [-1, -1001, -86_400_000_000_001, 1, None]
    frame = pl.DataFrame(
        {
            "t": pl.Series(counts, dtype=pl.Int64).cast(pl.Datetime("ns", "UTC")),
            "d": pl.Series(counts, dtype=pl.Int64).cast(pl.Duration("ns")),
        }
    )
    cells = normalized_dict(frame)
    times = [cells[f"t.{i}"][0] for i in range(5)]
    assert [None if v is None else (v.isoformat(), v.nanosecond) for v in times] == [
        ("1969-12-31T23:59:59.999999999+00:00", 999),
        ("1969-12-31T23:59:59.999998999+00:00", 999),
        ("1969-12-30T23:59:59.999999999+00:00", 999),
        ("1970-01-01T00:00:00.000000001+00:00", 1),
        None,
    ]
    spans = [cells[f"d.{i}"][0] for i in range(5)]
    assert [
        None if v is None else (v.days, v.seconds, v.microseconds, v.nanoseconds)
        for v in spans
    ] == [
        (-1, 86399, 999999, 999),
        (-1, 86399, 999998, 999),
        (-2, 86399, 999999, 999),
        (0, 0, 0, 1),
        None,
    ]
    assert [None if v is None else str(v) for v in spans] == [
        "-1 days +23:59:59.999999999",
        "-1 days +23:59:59.999998999",
        "-2 days +23:59:59.999999999",
        "0 days 00:00:00.000000001",
        None,
    ]


# -- numbers written out ----------------------------------------------------


def test_to_csv_writes_single_precision_floats_with_their_own_digits():
    values = pl.Series("v", [0.1, 1234567.0, 123456.789, None], dtype=pl.Float32)
    frame = pl.DataFrame({"v": values, "k": ["a", "b", "c", "d"]})
    assert to_csv(frame) == "v,k\n0.1,a\n1.234567e+06,b\n123456.79,c\n,d\n"


def test_to_html_keeps_plain_notation_for_a_twelve_character_number():
    frame = pl.DataFrame({"v": [100.0, 123456.789, 16777217.0, 0.1]})
    html = to_html(frame)
    for cell in ("100.000", "123456.789", "16777217.000", "0.100"):
        assert f"<td>{cell}</td>" in html


# -- missing times in the standalone converters -------------------------------

GAPPY = [
    datetime(2024, 1, 1, 1, 0),
    None,
    datetime(2024, 1, 1, 3, 30, 15),
    datetime(2024, 1, 1, 6, 0),
]


@pytest.mark.parametrize(
    "shape",
    [
        lambda times: times,
        lambda times: pl.Series(times),
        lambda times: np.array(times, dtype="datetime64[us]"),
        lambda times: [None if t is None else t.isoformat() for t in times],
    ],
    ids=["list", "column", "array", "text"],
)
def test_converters_take_a_missing_time_as_pandas_did(shape):
    times = shape(GAPPY)
    assert to_decimal_hours(times).tolist() == [
        17730265.0,
        0.0,
        17730267.504166666,
        17730270.0,
    ]
    days = to_decimal_days(times).tolist()
    assert days[0] == 738761.0416666666 and days[2:] == [738761.125, 738761.25]
    assert np.isnan(days[1])
    # a step into or out of the gap adds nothing, and gives the starting value
    assert to_decimal_secs(times).tolist() == [
        63828954000.0,
        63828954000.0,
        63828954000.0,
        63828962985.0,
    ]


def test_to_decimal_secs_with_the_first_and_last_time_missing():
    times = pl.Series(
        [None, datetime(2024, 1, 1, 3, 30, 15), datetime(2024, 1, 1, 6), None]
    )
    assert to_decimal_secs(times).tolist() == [0.0, 0.0, 8985.0, 0.0]
    assert to_decimal_hours(times).tolist() == [
        0.0,
        17730267.504166666,
        17730270.0,
        0.0,
    ]


def test_to_tod_hours_gives_nan_for_a_gap_in_a_column_and_rejects_none_in_a_list():
    hours = to_tod_hours(pl.Series(GAPPY)).tolist()
    assert hours[0] == 1.0 and hours[2:] == [3.504166666666667, 6.0]
    assert np.isnan(hours[1])
    with pytest.raises(
        AttributeError, match="'NoneType' object has no attribute 'hour'"
    ):
        to_tod_hours(GAPPY)


def test_converters_read_times_that_are_not_iso_text():
    assert to_decimal_hours(
        ["01/31/2024 01:00:00 PM", "02/01/2024 02:30:00 PM"]
    ).tolist() == [17730997.0, 17731022.5]
    assert to_decimal_secs(["31 Jan 2024 13:00", "1 Feb 2024 14:30"]).tolist() == [
        63831589200.0,
        63831681000.0,
    ]
    # the first time shows that the day comes before the month
    assert to_decimal_hours(
        ["13/01/2024 01:00:00", "14/01/2024 01:00:00"]
    ).tolist() == [
        17730553.0,
        17730577.0,
    ]


# -- display times in no fixed layout -----------------------------------------

NAIVE_UTC = [f"2024-01-01T0{h}:00:00" for h in range(6)]
READINGS = [100.0, 110.0, 120.0, 130.0, 140.0, 150.0]


def _formatted(tz_offset=None, **columns):
    columns.setdefault("value", READINGS)
    out = format_data(columns, N=4, tz_offset=tz_offset)
    return out["t"].to_list(), out["value"].to_list()


@pytest.mark.parametrize(
    "local",
    [
        [f"01/01/2024 0{h + 2}:00:00" for h in range(6)],
        [f"01/01/2024 0{h + 2}:00:00 AM" for h in range(6)],
        [f"Jan 1 2024 {h + 2}:00" for h in range(6)],
        [f"2024/01/01 0{h + 2}:00:00" for h in range(6)],
        [f"Mon, 01 Jan 2024 0{h + 2}:00:00 GMT" for h in range(6)],
        [1704074400000000000 + h * 3600 * 10**9 for h in range(6)],
    ],
    ids=["us", "am-pm", "month-name", "slashes", "http-date", "epoch-nanoseconds"],
)
def test_format_data_reads_display_times_in_the_layouts_pandas_read(local):
    # local time is two hours ahead of UTC: the gap between the first two times
    expected = ([2.5, 4.0, 5.5, 7.0], [105.0, 120.0, 135.0, 150.0])
    assert _formatted(ts_utc=NAIVE_UTC, ts_local=local) == expected
    assert _formatted(ts_utc=HOURLY, ts_local=local, tz_offset=2) == expected


def test_format_data_takes_the_offset_written_in_a_display_time():
    local = [f"Mon, 01 Jan 2024 0{h + 2}:00:00 +0200" for h in range(6)]
    assert _formatted(ts_utc=NAIVE_UTC, ts_local=local) == (
        [0.5, 2.5, 4.0, 5.0],
        [105.0, 125.0, 140.0, 150.0],
    )


def test_format_data_rejects_a_display_time_that_is_no_time_even_with_an_offset_given():
    local = [f"01/01/2024 0{h + 2}:00:00" for h in range(5)] + ["not a time"]
    with pytest.raises(ValueError):
        _formatted(ts_utc=NAIVE_UTC, ts_local=local)
    with pytest.raises(ValueError):
        _formatted(ts_utc=HOURLY, ts_local=local, tz_offset=2)
    with pytest.raises(TypeError, match="is not convertible to datetime"):
        _formatted(ts_utc=HOURLY, ts_local=[{"a": 1}] * 6, tz_offset=2)


def test_format_data_with_no_display_times_at_all():
    with pytest.raises(ValueError, match="NaTType does not support utcoffset"):
        _formatted(ts_utc=HOURLY, ts_local=[None] * 6)
    assert _formatted(ts_utc=HOURLY, ts_local=[None] * 6, tz_offset=1) == (
        [1.0, 2.5, 4.0, 5.5],
        [100.0, 115.0, 130.0, 145.0],
    )


@pytest.mark.parametrize(
    "text, nanoseconds",
    [
        ("2024/01/01 01:00:00", 1704070800000000000),
        ("2024.1.5", 1704412800000000000),
        ("20240101T010203", 1704070923000000000),
        ("2024-01-01T01:02:03.123456789+05:30", 1704051123123456789),
        ("2024-01-01 1:2:3", 1704070923000000000),
        ("2024-01", 1704067200000000000),
        ("2024", 1704067200000000000),
        (" 2024-01-01T01:00:00Z ", 1704070800000000000),
        ("2024-01-01T01:00 +0130", 1704065400000000000),
    ],
)
def test_iso_text_is_read_in_every_layout_pandas_read(text, nanoseconds):
    assert data_utils._epoch_ns([text]).tolist() == [nanoseconds]


@pytest.mark.parametrize(
    "text",
    [
        "2024-W01-1",
        "2024-001",
        "202401",
        "2024-01-01T1",
        "2024-01-01t01:00",
        "2024-02-30",
        "2024-01-01T24:00",
        "2024-01-01T01:00:00,5",
        "2024-01-01T01:00:00+01:00:00",
        "2024-01-01Z",
        " ",
        "2024-01-01T01:00:00+01 ",
    ],
)
def test_text_that_pandas_did_not_take_for_iso_is_rejected(text):
    with pytest.raises(ValueError, match="is not ISO8601 format"):
        data_utils._epoch_ns([text])
    with pytest.raises(ValueError):
        _formatted(ts_utc=[text] * 6, ts_local=HOURLY)


def test_format_data_reads_slashes_in_the_utc_times_and_takes_blank_text_as_missing():
    slashes = [f"2024/01/01 0{h}:00:00" for h in range(6)]
    assert _formatted(ts_utc=slashes, ts_local=HOURLY) == (
        [0.5, 2.5, 4.0, 5.0],
        [105.0, 125.0, 140.0, 150.0],
    )
    for gappy in (["nan"] + HOURLY[1:], HOURLY[:5] + [""]):
        with pytest.raises(
            AttributeError, match="'NaTType' object has no attribute 'components'"
        ):
            _formatted(ts_utc=gappy, ts_local=HOURLY)


def test_format_data_time_zone_errors_when_times_are_missing_or_not_datetimes():
    naive = "Cannot convert tz-naive timestamps, use tz_localize to localize"
    with pytest.raises(TypeError, match=naive):
        _formatted(time=[""] * 6)
    with pytest.raises(TypeError, match=naive):
        _formatted(time=[""] + NAIVE_UTC[1:])
    with pytest.raises(TypeError, match=naive):
        format_data({"time": [], "value": []}, N=4)
    accessor = "Can only use .dt accessor with datetimelike values"
    for local in (NAIVE_UTC, [1, 2, 3, 4, 5, 6], [None] * 6):
        with pytest.raises(AttributeError, match=accessor):
            _formatted(ts_local=local)


# -- nanoseconds on the way back into a table ----------------------------------


def test_as_frame_keeps_the_nanoseconds_of_values_from_normalized_dict():
    counts = [1704067200123456789, 1704067201000000001, None, 1704067203000000000]
    frame = pl.DataFrame(
        {
            "t": pl.Series(counts, dtype=pl.Datetime("ns")),
            "utc": pl.Series(counts, dtype=pl.Datetime("ns", "UTC")),
            "d": pl.Series([1, 1_000_000_001, None, -1], dtype=pl.Duration("ns")),
        }
    )
    cells = normalized_dict(frame)
    columns = {c: [cells[f"{c}.{i}"][0] for i in range(4)] for c in frame.columns}
    back = as_frame(columns)
    assert back.schema == frame.schema
    for name in frame.columns:
        assert (
            back[name].cast(pl.Int64).to_list() == frame[name].cast(pl.Int64).to_list()
        )
    # one value is enough to decide, also when its nanoseconds are zero
    whole = as_frame(
        {
            "t": [NanoDatetime(2024, 1, 1)],
            "d": [NanoTimedelta(seconds=1, nanoseconds=7)],
        }
    )
    assert whole.schema == {"t": pl.Datetime("ns"), "d": pl.Duration("ns")}
    assert whole["d"].cast(pl.Int64).to_list() == [1_000_000_007]


# -- CSV cells of any length -----------------------------------------------------


@pytest.mark.parametrize("size", [131_072, 131_073, 200_000])
def test_read_csv_reads_a_cell_longer_than_the_csv_modules_limit(tmp_path, size):
    path = tmp_path / "long.csv"
    path.write_text("a,b\n" + "x" * size + ",1\ny,2\n")
    frame = read_csv(path)
    assert len(frame["a"][0]) == size and frame["a"][1] == "y"
    assert frame["b"].to_list() == [1, 2]


def test_read_csv_reads_a_long_quoted_cell_over_many_lines_and_a_long_header(tmp_path):
    import csv

    limit = csv.field_size_limit()
    path = tmp_path / "quoted.csv"
    path.write_text('a,b\n"' + "line\n" * 400_000 + 'end",1\n"q""q",2\n')
    frame = read_csv(path)
    assert len(frame["a"][0]) == 2_000_003 and frame["a"][0].endswith("line\nend")
    assert frame["a"][1] == 'q"q' and frame["b"].to_list() == [1, 2]
    path.write_text("h" * 150_000 + ",b\n1,2\n")
    frame = read_csv(path)
    assert len(frame.columns[0]) == 150_000 and frame.row(0) == (1, 2)
    # the limit of the csv module is the caller's, and is left as it was
    assert csv.field_size_limit() == limit


def test_long_records_are_split_exactly_as_the_csv_module_splits_them():
    import csv

    from pfun_cma_model.misc.frames import _csv_records, _RecordLines

    text = (
        'a,"b\n' 'c""d",e\r\n' "\n" ",x,\r" '"p"q,"r" s,"t""",\n' '"open\n' 'to the end"'
    )
    lines = io.StringIO(text, newline="").readlines()
    expected = list(csv.reader(lines))
    limit = csv.field_size_limit(0)  # every cell is too long for csv.reader now
    try:
        records = _RecordLines(iter(lines))
        found = []
        for record in _csv_records(records):
            found.append(record)
            records.current.clear()
    finally:
        csv.field_size_limit(limit)
    assert found == expected
    assert found[0] == ["a", 'b\nc"d', "e"] and found[-1] == ["open\nto the end"]
    #: a quote still open at the end of the file is refused on both paths, as by pandas
    for limit_now in (limit, 0):
        csv.field_size_limit(limit_now)
        try:
            records = _RecordLines(iter(lines[:-1] + ["to the end"]))
            with pytest.raises(ValueError, match="EOF inside string"):
                for _ in _csv_records(records):
                    records.current.clear()
        finally:
            csv.field_size_limit(limit)


# -- Markdown with gaps ---------------------------------------------------------


def test_to_markdown_with_gaps_in_true_false_and_text_columns(tmp_path):
    path = tmp_path / "gaps.csv"
    path.write_text("flag,note,empty,n\nTrue,a,,1\n,,,2\nFalse,c,,3\n")
    assert to_markdown(read_csv(path)) == (
        "|   flag | note   |   empty |   n |\n"
        "|-------:|:-------|--------:|----:|\n"
        "|      1 | a      |     nan |   1 |\n"
        "|    nan | nan    |     nan |   2 |\n"
        "|      0 | c      |     nan |   3 |"
    )
    path.write_text("flag,other\nTrue,False\n,True\nFalse,True\n")
    assert to_markdown(read_csv(path)) == (
        "|   flag | other   |\n"
        "|-------:|:--------|\n"
        "|      1 | False   |\n"
        "|    nan | True    |\n"
        "|      0 | True    |"
    )
    path.write_text('flag\nTrue\n""\nFalse\n')
    assert to_markdown(read_csv(path)) == (
        "|   flag |\n|-------:|\n|      1 |\n|    nan |\n|      0 |"
    )
    assert to_markdown(pl.DataFrame({"flag": [True, False]})) == (
        "|   flag |\n|-------:|\n|      1 |\n|      0 |"
    )


def test_whole_numbers_beyond_64_bits_and_other_digits_in_a_csv_file(tmp_path):
    path = tmp_path / "big.csv"
    path.write_text("big,n\n12345678901234567890,1\n1,2\n")
    frame = read_csv(path)
    assert to_csv(frame) == "big,n\n12345678901234567890,1\n1,2\n"
    assert (
        to_json(frame) == '{"big":{"0":12345678901234567890,"1":1},"n":{"0":1,"1":2}}'
    )
    assert to_markdown(frame) == (
        "|         big |   n |\n"
        "|------------:|----:|\n"
        "| 1.23457e+19 |   1 |\n"
        "| 1           |   2 |"
    )
    path.write_text("big,k\n12345678901234567890,x\n1,y\n")
    assert to_markdown(read_csv(path)) == (
        "|                  big | k   |\n"
        "|---------------------:|:----|\n"
        "| 12345678901234567890 | x   |\n"
        "|                    1 | y   |"
    )
    # digits that are not ASCII, and numbers too long for any integer type, are text
    path.write_text("a,k\n٥,x\n1,y\n")
    assert (
        to_json(read_csv(path)) == '{"a":{"0":"\\u0665","1":"1"},"k":{"0":"x","1":"y"}}'
    )
    path.write_text("a,k\n" + "9" * 39 + ",x\n1,y\n")
    assert to_csv(read_csv(path)) == "a,k\n" + "9" * 39 + ",x\n1,y\n"


@pytest.mark.parametrize(
    ("zone", "want_times"),
    [
        (None, ["2024-01-01T00:00:00", "2024-01-01T02:30:00", "2024-01-01T05:00:00"]),
        ("Europe/Berlin", ["2024-01-01T00:00:00+01:00", "2024-01-01T02:30:00+01:00", "2024-01-01T05:00:00+01:00"]),
    ],
)
def test_downsample_data_leaves_out_rows_without_a_time(zone, want_times):
    # pandas' resample skipped NaT rows; the reading beside a missing time is dropped with it
    hours = [0, 1, None, 3, 4, 5]
    times = pl.Series(
        "time",
        [None if h is None else datetime(2024, 1, 1) + timedelta(hours=h) for h in hours],
        dtype=pl.Datetime("us"),
    )
    if zone is not None:
        times = times.dt.replace_time_zone(zone)
    out = downsample_data(pl.DataFrame([times, pl.Series("G", [0.0, 1.5, 3.0, 4.5, 6.0, 7.5])]), N=3)
    assert [t.isoformat() for t in out["time"].to_list()] == want_times
    assert out["G"].to_list() == [0.75, 5.25, 7.5]


def test_estimate_mealtimes_leaves_out_readings_without_a_time():
    # pandas turned a NaN `t` (or a NaT `dt`) into NaT, which resample skipped
    t = [0.5, 2.0, float("nan"), 7.0, 9.5, 12.0, 15.0, 18.0, 21.0, 23.0]
    glucose = [80.0, 120.0, 95.0, 140.0, 100.0, 160.0, 90.0, 150.0, 110.0, 85.0]
    numeric = pl.DataFrame({"t": t, "G": glucose})
    assert estimate_mealtimes(numeric, tm_freq="2h", n_meals=3).tolist() == pytest.approx([14.45, 18.45, 20.45])
    assert estimate_mealtimes(numeric, tm_freq="3h", n_meals=3).tolist() == pytest.approx([9.45, 15.45, 21.45])
    durations = pl.Series(
        "dt", [None if h != h else timedelta(hours=h) for h in t], dtype=pl.Duration("us")
    )
    with_dt = numeric.with_columns(durations)
    assert estimate_mealtimes(with_dt, tm_freq="2h", n_meals=3).tolist() == pytest.approx([14.45, 18.45, 20.45])


@pytest.mark.parametrize(
    ("text", "row"),
    [
        ('t,G\n1,100\n2,110,"truncated\n', 2),
        ('t,G\n1,"100\n2,110\n3,120\n', 1),  # the open quote would swallow the later readings
        ('t,G\n1,100\n2,"110', 2),
        ('t,"G\n1,100\n', 0),
        ('t,G\n1,"' + "x" * 200_000 + "\n", 1),  # also for a cell past the csv module's limit
    ],
)
def test_read_csv_refuses_a_file_that_ends_inside_quotes(tmp_path, text, row):
    path = tmp_path / "open.csv"
    path.write_text(text, newline="")
    with pytest.raises(ValueError, match=f"EOF inside string starting at row {row}"):
        read_csv(path)


def test_read_csv_still_reads_quotes_that_are_closed(tmp_path):
    path = tmp_path / "closed.csv"
    path.write_text('t,note\n1,"a\nb"\n2,"1""0"\n3,"c"', newline="")
    assert read_csv(path)["note"].to_list() == ["a\nb", '1"0', "c"]
