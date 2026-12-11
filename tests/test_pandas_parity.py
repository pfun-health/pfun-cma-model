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
