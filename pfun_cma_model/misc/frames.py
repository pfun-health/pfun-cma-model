"""Helpers for the polars tables used across the package.

The model used to hand out pandas DataFrames, and the API sent their
``to_json()`` / ``to_csv()`` / ``to_html()`` text to clients. These helpers
write polars tables out in those same formats, so the text clients receive
does not change.

A polars table has no index. Where the old tables had one (elapsed time for
a model solution, ``t`` for calculated glucose and for formatted data), it is
now an ordinary column, and its name is passed to these helpers as ``index``.
"""

from __future__ import annotations

import bz2
import csv
import gzip
import io
import json
import lzma
import math
import operator
import re
import tarfile
import zipfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from datetime import date, datetime, timedelta, timezone
from html import escape as html_escape
from os import PathLike, fspath
from typing import Any, Iterable, Iterator, Literal, Mapping, Sequence

import numpy as np
import polars as pl

__all__ = [
    "NanoDatetime",
    "NanoTimedelta",
    "as_frame",
    "hours_to_duration_ns",
    "json_float",
    "normalized_dict",
    "read_csv",
    "timedelta_str",
    "to_csv",
    "to_html",
    "to_json",
    "to_markdown",
]

# Values that mark a missing cell in a CSV file (the defaults of pandas.read_csv).
CSV_NULL_VALUES = [
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
]

_NS_PER_HOUR = 3_600_000_000_000
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


# -- building tables --------------------------------------------------------


_CONTAINERS = (Mapping, list, tuple, set, frozenset, np.ndarray)


def _text_if_mixed(values: Any) -> Any:
    """A list that mixes text with other values is kept as text.

    polars would otherwise turn the cells that do not fit the first type into
    missing values without a word (``[100.0, "oops"]`` -> ``[100.0, null]``).

    A list whose cells are dicts or lists is kept as a column of Python
    objects, the way pandas held it. polars would give every dict the keys of
    all the others (as nulls) and force the items of a list into one type.
    """
    if not isinstance(values, (list, tuple)):
        return values
    if any(isinstance(v, _CONTAINERS) for v in values):
        return pl.Series(list(values), dtype=pl.Object)
    has_text = any(isinstance(v, str) for v in values)
    if has_text and any(v is not None and not isinstance(v, str) for v in values):
        return pl.Series(
            [None if v is None else str(v) for v in values], dtype=pl.String
        )
    return values


_TIME_UNITS = ("ms", "us", "ns")


def _is_missing_time(value: Any) -> bool:
    """None, NaN and NaT (pandas or NumPy) mark a missing time."""
    if value is None:
        return True
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(value))
    try:
        return bool(value != value)
    except (TypeError, ValueError):
        return False


def _time_unit(value: Any) -> str:
    """The polars time unit that holds ``value`` in full."""
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return (
            "ns"
            if np.datetime_data(value.dtype)[0] in ("ns", "ps", "fs", "as")
            else "us"
        )
    if isinstance(value, (NanoDatetime, NanoTimedelta)):
        return "ns"  # the cells of a column that counts in nanoseconds
    unit = getattr(
        value, "unit", "us"
    )  # pandas scalars say theirs; Python ones hold microseconds
    return unit if unit in _TIME_UNITS else ("ms" if unit == "s" else "us")


def _zone_name(tz: Any) -> str | None:
    """The time zone's name in the time zone database; None for a bare UTC offset."""
    if tz is timezone.utc:
        return "UTC"
    name = getattr(tz, "key", None) or getattr(tz, "zone", None)
    return name if isinstance(name, str) and name else None


def _from_ns(values: list, unit: str) -> pl.Series:
    per_unit = {"ms": 1_000_000, "us": 1_000, "ns": 1}[unit]
    return pl.Series(
        [None if v is None else v // per_unit for v in values], dtype=pl.Int64
    )


def _datetime_column(values: Sequence) -> Any:
    """A list of datetimes as a polars column, the same on every polars version.

    Python datetimes, pandas Timestamps and NumPy ``datetime64`` values keep
    their precision (nanoseconds included) and their time zone. polars has no
    time zones that are a bare UTC offset: a whole-hour offset becomes the
    fixed zone for it (``Etc/GMT+5`` for UTC-05:00), and any other offset, or
    a mix of offsets, is passed on as ISO 8601 text, which keeps each offset
    the way a pandas column did.
    """
    instants: list = []
    zones = set()
    unit = "ms"
    for v in values:
        if _is_missing_time(v):
            instants.append(None)
            continue
        if isinstance(v, np.datetime64):
            ns = int(v.astype("datetime64[ns]").astype(np.int64))
            zones.add(None)
        else:
            gap = v - (_EPOCH if v.tzinfo is not None else _EPOCH.replace(tzinfo=None))
            ns = (
                (gap.days * 86_400 + gap.seconds) * 1_000_000 + gap.microseconds
            ) * 1000
            ns += getattr(v, "nanosecond", 0)
            zones.add(v.tzinfo)
        unit = max(unit, _time_unit(v), key=_TIME_UNITS.index)
        instants.append(ns)
    if zones == {None}:
        return _from_ns(instants, unit).cast(pl.Datetime(unit))
    if None in zones:
        return values  # naive and aware times mixed: left to polars
    names = {_zone_name(tz) for tz in zones}
    if None in names:
        offsets = {v.utcoffset() for v in values if not _is_missing_time(v)}
        hours = offsets.pop() / timedelta(hours=1) if len(offsets) == 1 else None
        if hours is None or hours != int(hours) or abs(hours) > 12:
            return pl.Series(
                [None if _is_missing_time(v) else v.isoformat() for v in values],
                dtype=pl.String,
            )
        # one whole-hour offset: the fixed zone of that offset (signs are reversed in its name)
        names = {"UTC" if hours == 0 else f"Etc/GMT{-int(hours):+d}"}
    column = _from_ns(instants, unit).cast(pl.Datetime(unit, "UTC"))
    if len(names) == 1 and names != {"UTC"}:
        column = column.dt.convert_time_zone(names.pop())
    return column


def _duration_column(values: Sequence) -> pl.Series:
    """A list of timedeltas as a polars column, nanoseconds included."""
    spans: list = []
    unit = "ms"
    for v in values:
        if _is_missing_time(v):
            spans.append(None)
            continue
        if isinstance(v, np.timedelta64):
            ns = int(v.astype("timedelta64[ns]").astype(np.int64))
        else:
            ns = ((v.days * 86_400 + v.seconds) * 1_000_000 + v.microseconds) * 1000
            ns += getattr(v, "nanoseconds", 0)
        unit = max(unit, _time_unit(v), key=_TIME_UNITS.index)
        spans.append(ns)
    return _from_ns(spans, unit).cast(pl.Duration(unit))


def _temporal_if_times(values: Any) -> Any:
    """Build datetime and timedelta lists by hand; anything else is returned as it is.

    How polars reads pandas Timestamps and Timedeltas, time zones and
    nanoseconds from a plain list differs between polars versions.
    """
    if not isinstance(values, (list, tuple)):
        return values
    first = next((v for v in values if not _is_missing_time(v)), None)
    if isinstance(first, (datetime, np.datetime64)):
        kinds: tuple = (datetime, np.datetime64)
    elif isinstance(first, (timedelta, np.timedelta64)):
        kinds = (timedelta, np.timedelta64)
    else:
        return values
    if not all(isinstance(v, kinds) or _is_missing_time(v) for v in values):
        return values
    return (
        _datetime_column(values) if kinds[0] is datetime else _duration_column(values)
    )


_SCALARS = (str, bytes, int, float, bool, datetime, date, timedelta, np.generic)


def _frame_from_columns(columns: Mapping) -> pl.DataFrame:
    if len(columns) > 0 and all(
        v is None or isinstance(v, _SCALARS) for v in columns.values()
    ):
        # one value per column and no row labels: the error pandas gave
        raise ValueError("If using all scalar values, you must pass an index")
    try:
        df = pl.DataFrame(
            {
                name: _text_if_mixed(_temporal_if_times(values))
                for name, values in columns.items()
            },
            strict=False,
        )
    except pl.exceptions.ShapeError as exc:
        # the error (and so the HTTP 400) that pandas gave for ragged columns
        raise ValueError("All arrays must be of the same length") from exc
    #: a list of whole numbers with gaps was a float column in pandas (1.0, not 1)
    gaps = [
        name
        for name, values in columns.items()
        if isinstance(values, (list, tuple))
        and df[name].dtype.is_integer()
        and df[name].null_count() > 0
    ]
    return df.with_columns(pl.col(gaps).cast(pl.Float64)) if gaps else df


def _columns_of_rows(rows: Sequence) -> dict | None:
    """The columns of a list of rows, or None if the rows are not all of one kind.

    Records (mappings) give one column per key, in the order the keys first
    appear, with None where a record lacks a key. Rows that are lists or
    tuples give columns named "0", "1", ..., short rows padded with None. A
    list of plain values is one column named "0". This is how pandas read
    each of these.
    """
    if all(isinstance(row, Mapping) for row in rows):
        names: dict[Any, None] = {}
        for row in rows:
            for name in row:
                names.setdefault(name, None)
        return {name: [row.get(name) for row in rows] for name in names}
    if all(isinstance(row, (list, tuple)) for row in rows):
        width = max(len(row) for row in rows)
        return {
            str(i): [row[i] if i < len(row) else None for row in rows]
            for i in range(width)
        }
    if all(row is None or isinstance(row, _SCALARS) for row in rows):
        return {"0": list(rows)}
    return None


def as_frame(data: Any) -> pl.DataFrame:
    """Return ``data`` as a polars DataFrame.

    Accepts a polars DataFrame (returned as is), a mapping of column name to
    values, a mapping of column name to ``{row label: value}`` (the shape of
    ``DataFrame.to_json()``), a list of records, a list of rows (lists or
    tuples, giving columns named "0", "1", ...), or any table object with a
    ``to_dict(orient="list")`` method.

    A list of records gives the same table as the same data passed column by
    column. Columns of different lengths raise ``ValueError``, and so does a
    mapping with one plain value per column. A column that mixes text with
    numbers is kept as text, and a list of whole numbers with missing values
    becomes a float column. Datetimes and timedeltas (Python,
    pandas or NumPy) keep their nanoseconds and their time zone. Times with a
    bare UTC offset instead of a named zone get the fixed zone of a whole-hour
    offset, and become ISO 8601 text otherwise.
    """
    if isinstance(data, pl.DataFrame):
        return data
    if isinstance(data, pl.LazyFrame):
        return data.collect()
    if isinstance(data, Mapping):
        if len(data) > 0 and all(isinstance(v, Mapping) for v in data.values()):
            labels: dict[Any, None] = {}
            for column in data.values():
                for label in column:
                    labels.setdefault(label, None)
            data = {
                name: [column.get(label) for label in labels]
                for name, column in data.items()
            }
        return _frame_from_columns(data)
    if hasattr(data, "to_dict") and not isinstance(data, (list, tuple)):
        return _frame_from_columns(data.to_dict(orient="list"))
    if isinstance(data, (list, tuple)) and len(data) > 0:
        # rows are built column by column, so every shape reads its cells the same way
        columns = _columns_of_rows(data)
        if columns is not None:
            if len(columns) == 0:
                return pl.DataFrame()  # records without keys, or empty rows
            return _frame_from_columns(columns)
    return pl.DataFrame(data, strict=False)


def _pandas_style_names(header: Sequence[str]) -> list[str]:
    """Name CSV columns the way pandas.read_csv does.

    A blank name becomes ``Unnamed: <position>`` and a repeated name gets a
    ``.1``, ``.2``, ... suffix. Named columns keep their names ahead of
    unnamed ones.
    """
    names = list(header)
    unnamed = [i for i, name in enumerate(names) if name == ""]
    for i in unnamed:
        names[i] = f"Unnamed: {i}"
    counts: dict[str, int] = defaultdict(int)
    order = [i for i in range(len(names)) if i not in unnamed] + unnamed
    for i in order:
        col = names[i]
        old_col = col
        cur_count = counts[col]
        if cur_count > 0:
            while cur_count > 0:
                counts[old_col] = cur_count + 1
                col = f"{old_col}.{cur_count}"
                if col in names:
                    cur_count += 1
                else:
                    cur_count = counts[col]
        names[i] = col
        counts[col] = cur_count + 1
    return names


class _RecordLines:
    """Iterate over a file's lines, keeping the lines of the current record."""

    def __init__(self, lines: Iterable[str]):
        self._lines = iter(lines)
        self.current: list[str] = []
        self.count = 0  #: lines read so far
        self.exhausted = False  #: the file has no more lines

    def __iter__(self):
        return self

    def __next__(self) -> str:
        try:
            line = next(self._lines)
        except StopIteration:
            self.exhausted = True
            raise
        self.count += 1
        self.current.append(line)
        return line

    def eof_inside_quotes(self) -> ValueError:
        """The error pandas raised for a file that ends inside a quoted cell."""
        start = self.count - len(self.current)
        return ValueError(
            f"Error tokenizing data. C error: EOF inside string starting at row {start}"
        )


def _ends_inside_quotes(text: str) -> bool:
    """True if `text` (one CSV record) ends inside a quoted cell.

    A quote opens a quoted cell only at the start of a cell, and ``""`` inside
    one is a quote, the rules ``csv.reader`` follows.
    """
    at, end, cell_start = 0, len(text), True
    while at < end:
        if text[at] == '"' and cell_start:
            while True:
                close = text.find('"', at + 1)
                if close < 0:
                    return True
                if not text.startswith('"', close + 1):
                    break
                at = close + 1  # a doubled quote
            at, cell_start = close + 1, False
            continue
        stop = _FIELD_END.search(text, at)
        if stop is None:
            return False
        at, cell_start = stop.end(), True
    return False


_FIELD_END = re.compile(r"[,\r\n]")
_LINE_START, _CELL_START, _IN_CELL, _IN_QUOTES, _QUOTE_SEEN, _LINE_END = range(6)


def _long_record(lines: _RecordLines) -> list[str]:
    """Read the record that `lines` is in the middle of, however long its cells are.

    ``csv.reader`` refuses a cell of more than 131,072 characters, and its
    limit can only be raised for the whole process. This reads one record by
    the same rules (commas, double quotes, ``""`` for a quote, line breaks
    inside quotes) from the lines already taken for it and as many more as
    it needs.
    """
    taken = iter(list(lines.current))
    fields: list[str] = []
    cell: list[str] = []
    state = _LINE_START

    def close_cell() -> None:
        fields.append("".join(cell))
        cell.clear()

    while True:
        line = next(taken, None)
        if line is None:
            line = next(lines, None)
        if line is None:  # the file ends inside quotes, which pandas refused
            if state == _IN_QUOTES:
                raise lines.eof_inside_quotes()
            close_cell()
            break
        at, end = 0, len(line)
        while at < end:
            char = line[at]
            if state == _LINE_START:
                state = _LINE_END if char in "\r\n" else _CELL_START
            if state == _CELL_START:
                if char == '"':
                    state = _IN_QUOTES
                elif char == ",":
                    fields.append("")
                elif char in "\r\n":
                    fields.append("")
                    state = _LINE_END
                else:
                    state = _IN_CELL
                    continue
                at += 1
            elif state == _IN_CELL:
                found = _FIELD_END.search(line, at)
                stop = end if found is None else found.start()
                cell.append(line[at:stop])
                at = stop + 1
                if found is not None:
                    close_cell()
                    state = _CELL_START if line[stop] == "," else _LINE_END
            elif state == _IN_QUOTES:
                stop = line.find('"', at)
                if stop < 0:
                    cell.append(line[at:])
                    at = end
                else:
                    cell.append(line[at:stop])
                    at = stop + 1
                    state = _QUOTE_SEEN
            elif state == _QUOTE_SEEN:
                if char == '"':
                    cell.append('"')
                    state = _IN_QUOTES
                elif char == ",":
                    close_cell()
                    state = _CELL_START
                elif char in "\r\n":
                    close_cell()
                    state = _LINE_END
                else:
                    cell.append(char)
                    state = _IN_CELL
                at += 1
            elif char in "\r\n":  # _LINE_END
                at += 1
            else:
                raise csv.Error(
                    "new-line character seen in unquoted field - "
                    "do you need to open the file in universal-newline mode?"
                )
        if state == _IN_QUOTES:
            continue  # the cell goes on in the next line
        if state != _LINE_START and state != _LINE_END:
            close_cell()
        break
    return fields


def _csv_records(lines: _RecordLines) -> Iterator[list[str]]:
    """The records of a CSV file, as ``csv.reader`` gives them, with cells of any length."""
    reader = csv.reader(lines)
    while True:
        try:
            record = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            if "field larger than field limit" not in str(exc):
                raise
            record = _long_record(lines)
        else:
            #: csv.reader closes a cell that is still open at the end of the
            #: file; pandas refused such a file instead of taking in the rest
            if lines.exhausted and _ends_inside_quotes("".join(lines.current)):
                raise lines.eof_inside_quotes()
        yield record


_TAR_SUFFIXES = (".tar", ".tar.gz", ".tar.bz2", ".tar.xz")


@contextmanager
def _open_csv_text(path: str | PathLike | Any) -> Iterator[Iterable[str]]:
    """Open a CSV file as text, unpacking it first if its name says it is compressed.

    The compression is read from the end of the file name, as pandas does:
    ``.gz``, ``.bz2``, ``.xz``, ``.zst``, and ``.zip`` or tar archives that
    hold exactly one file. An open file (text or binary) is read as it is,
    and is left open.
    """
    with ExitStack() as stack:
        if hasattr(path, "read"):
            sample = path.read(0)
            if isinstance(sample, str):
                yield path
                return
            raw: Any = path
        else:
            name = fspath(path).lower()
            if name.endswith(_TAR_SUFFIXES):
                archive = stack.enter_context(tarfile.open(path, "r:*"))
                members = archive.getnames()
                if len(members) == 0:
                    raise ValueError(f"Zero files found in TAR archive {path}")
                if len(members) > 1:
                    raise ValueError(
                        "Multiple files found in TAR archive. "
                        f"Only one file per TAR archive: {members}"
                    )
                raw = archive.extractfile(members[0])
            elif name.endswith(".gz"):
                raw = gzip.open(path, "rb")
            elif name.endswith(".bz2"):
                raw = bz2.open(path, "rb")
            elif name.endswith(".xz"):
                raw = lzma.open(path, "rb")
            elif name.endswith(".zip"):
                archive = stack.enter_context(zipfile.ZipFile(path))
                members = archive.namelist()
                if len(members) == 0:
                    raise ValueError(f"Zero files found in ZIP file {path}")
                if len(members) > 1:
                    raise ValueError(
                        "Multiple files found in ZIP file. "
                        f"Only one file per ZIP: {members}"
                    )
                raw = archive.open(members[0])
            elif name.endswith(".zst"):
                try:
                    import zstandard
                except ImportError as exc:
                    raise ImportError(
                        "`Import zstandard` failed.  "
                        "Use pip or conda to install the zstandard package."
                    ) from exc
                raw = zstandard.open(path, "rb")
            else:
                raw = open(path, "rb")
            stack.callback(raw.close)
        text = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
        try:
            yield text
        finally:
            # the wrapper would close ``raw`` when it is thrown away; a stream
            # the caller passed in stays open, as it did with pandas
            text.detach()


def read_csv(path: str | PathLike) -> pl.DataFrame:
    """Read a CSV file into a polars DataFrame, as pandas.read_csv would.

    The whole file is used to work out column types, the markers pandas
    treats as missing become nulls, blank lines are skipped, and blank or
    repeated column names are renamed the way pandas renames them. A column of
    whole numbers with missing cells is read as floats, as in pandas.

    A compressed file is unpacked according to the end of its name (``.gz``,
    ``.bz2``, ``.xz``, ``.zst``, a one-file ``.zip`` or tar archive), and an
    open file object can be passed in place of a path. Web addresses are not
    fetched.
    """
    kept = io.BytesIO()
    text = io.TextIOWrapper(kept, encoding="utf-8", newline="")
    writer = csv.writer(text, lineterminator="\n")
    with _open_csv_text(path) as f:
        lines = _RecordLines(f)
        names: list[str] = []
        first = True
        for record in _csv_records(lines):
            # pandas skips a line of spaces and tabs only; other whitespace is a value
            is_blank = not "".join(lines.current).strip(" \t\r\n")
            lines.current.clear()
            if is_blank:
                continue
            if first:
                record = names = _pandas_style_names(record)
                first = False
            writer.writerow(record)
    text.flush()
    text.detach()
    as_text: dict[str, Any] = {}
    while True:
        kept.seek(0)
        try:
            df = pl.read_csv(
                kept,
                null_values=CSV_NULL_VALUES,
                infer_schema_length=None,
                schema_overrides=as_text or None,
            )
            break
        except pl.exceptions.ComputeError as exc:
            #: a cell that does not fit the type guessed for its column (a
            #: whole number too long for it, or digits that are not ASCII):
            #: pandas kept such a column as it was written
            found = re.search(r"\(column number (\d+)\)", str(exc))
            position = int(found[1]) - 1 if found else -1
            if not 0 <= position < len(names) or names[position] in as_text:
                raise
            as_text[names[position]] = pl.String
    #: whole numbers beyond the signed 64-bit range that fit the unsigned one
    #: are unsigned in pandas, on every polars version
    wide = getattr(pl, "Int128", None)
    unsigned = []
    for name, dtype in df.schema.items():
        column = df[name]
        if name in as_text and column.null_count() < len(column):
            cells = column.drop_nulls()
            if not cells.str.contains(r"^[0-9]{1,20}$").all():
                continue
            if max(int(v) for v in cells.to_list()) >= 2**64:
                continue
        elif dtype != wide or column.min() < 0 or column.max() >= 2**64:  # type: ignore[operator]
            continue
        unsigned.append(
            pl.Series(
                name,
                [None if v is None else int(v) for v in column.to_list()],
                dtype=pl.UInt64,
            )
        )
    if unsigned:
        df = df.with_columns(unsigned)
    #: whole numbers with gaps are floats in pandas, and are written as 1.0, not 1
    gaps = [
        name
        for name, dtype in df.schema.items()
        if dtype.is_integer() and df[name].null_count() > 0
    ]
    return df.with_columns(pl.col(gaps).cast(pl.Float64)) if gaps else df


# -- time helpers -----------------------------------------------------------


def hours_to_duration_ns(hours: Any) -> np.ndarray:
    """Convert decimal hours to whole nanoseconds.

    Follows ``pandas.to_timedelta(hours, unit="h")``: the fraction of an hour
    is rounded to 12 decimal places before it is scaled, and the result is
    cut off (not rounded) to a whole nanosecond.
    """
    values = np.atleast_1d(np.asarray(hours, dtype=float))
    base = np.trunc(values)
    frac = np.round(values - base, 12)
    return base.astype(np.int64) * _NS_PER_HOUR + (frac * _NS_PER_HOUR).astype(np.int64)


def timedelta_str(nanoseconds: int) -> str:
    """Format a duration given in nanoseconds like ``str(pandas.Timedelta)``."""
    days, rem = divmod(int(nanoseconds), 86_400_000_000_000)
    hours, rem = divmod(rem, 3_600_000_000_000)
    minutes, rem = divmod(rem, 60_000_000_000)
    seconds, rem = divmod(rem, 1_000_000_000)
    sign = "+" if days < 0 else ""
    out = f"{days} days {sign}{hours:02d}:{minutes:02d}:{seconds:02d}"
    if rem:
        micros, nanos = divmod(rem, 1000)
        out += f".{micros:06d}"
        if nanos:
            out += f"{nanos:03d}"
    return out


def _duration_ns(series: pl.Series) -> list[int | None]:
    return series.cast(pl.Duration("ns")).cast(pl.Int64).to_list()


def _nano_order(base: type, attr: str, compare: Any, a: Any, b: Any) -> Any:
    """Compare two times, looking at the nanoseconds only when the rest is equal."""
    if not isinstance(b, base):
        return NotImplemented
    if base.__eq__(a, b):
        return compare(getattr(a, attr, 0), getattr(b, attr, 0))
    return getattr(base, f"__{compare.__name__}__")(a, b)


class NanoDatetime(datetime):
    """A datetime that also holds the nanoseconds below its microsecond.

    A Python datetime stops at microseconds. Tables keep nanoseconds, and
    pandas handed them out in its ``Timestamp``; this is the part of that
    which callers relied on: the ``nanosecond`` attribute (0 to 999), all nine
    digits in ``str()`` and ``isoformat()``, and equality and order that take
    the nanoseconds into account. Arithmetic works to the microsecond.
    """

    nanosecond: int

    def __new__(cls, *args: Any, nanosecond: int = 0, **kwargs: Any):
        self = super().__new__(cls, *args, **kwargs)
        self.nanosecond = nanosecond
        return self

    @classmethod
    def of(cls, value: datetime, nanosecond: int) -> "NanoDatetime":
        """``value`` with ``nanosecond`` more nanoseconds (0 to 999)."""
        return cls(
            value.year,
            value.month,
            value.day,
            value.hour,
            value.minute,
            value.second,
            value.microsecond,
            value.tzinfo,
            fold=value.fold,
            nanosecond=nanosecond,
        )

    def isoformat(self, sep: str = "T", timespec: str = "auto") -> str:
        if timespec == "nanoseconds" or (timespec == "auto" and self.nanosecond):
            text = super().isoformat(sep, "microseconds")
            return f"{text[:26]}{self.nanosecond:03d}{text[26:]}"
        return super().isoformat(sep, timespec)

    def __str__(self) -> str:
        return self.isoformat(sep=" ")

    def __repr__(self) -> str:
        return f"{super().__repr__()[:-1]}, nanosecond={self.nanosecond})"

    def __reduce_ex__(self, protocol: Any):
        plain = datetime.combine(self.date(), self.timetz())
        return (NanoDatetime.of, (plain, self.nanosecond))

    def __eq__(self, other: object) -> bool:
        return _nano_order(datetime, "nanosecond", operator.eq, self, other)

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    def __lt__(self, other: Any) -> bool:
        return _nano_order(datetime, "nanosecond", operator.lt, self, other)

    def __le__(self, other: Any) -> bool:
        return _nano_order(datetime, "nanosecond", operator.le, self, other)

    def __gt__(self, other: Any) -> bool:
        return _nano_order(datetime, "nanosecond", operator.gt, self, other)

    def __ge__(self, other: Any) -> bool:
        return _nano_order(datetime, "nanosecond", operator.ge, self, other)

    def __hash__(self) -> int:
        plain = (
            super().__hash__()
        )  # equal to a plain datetime when it has no nanoseconds
        return hash((plain, self.nanosecond)) if self.nanosecond else plain


class NanoTimedelta(timedelta):
    """A timedelta that also holds the nanoseconds below its microsecond.

    The counterpart of :class:`NanoDatetime` for durations: ``nanoseconds``
    (0 to 999) is the part a Python timedelta cannot hold, ``str()`` shows it,
    and equality and order take it into account.
    """

    nanoseconds: int

    def __new__(cls, *args: Any, nanoseconds: int = 0, **kwargs: Any):
        self = super().__new__(cls, *args, **kwargs)
        self.nanoseconds = nanoseconds
        return self

    @classmethod
    def of(cls, value: timedelta, nanoseconds: int) -> "NanoTimedelta":
        """``value`` with ``nanoseconds`` more nanoseconds (0 to 999)."""
        return cls(
            value.days, value.seconds, value.microseconds, nanoseconds=nanoseconds
        )

    def total_nanoseconds(self) -> int:
        whole = (self.days * 86_400 + self.seconds) * 1_000_000 + self.microseconds
        return whole * 1000 + self.nanoseconds

    def __str__(self) -> str:
        return timedelta_str(self.total_nanoseconds())

    def __repr__(self) -> str:
        return f"{super().__repr__()[:-1]}, nanoseconds={self.nanoseconds})"

    def __reduce_ex__(self, protocol: Any):
        plain = timedelta(self.days, self.seconds, self.microseconds)
        return (NanoTimedelta.of, (plain, self.nanoseconds))

    def __eq__(self, other: object) -> bool:
        return _nano_order(timedelta, "nanoseconds", operator.eq, self, other)

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    def __lt__(self, other: Any) -> bool:
        return _nano_order(timedelta, "nanoseconds", operator.lt, self, other)

    def __le__(self, other: Any) -> bool:
        return _nano_order(timedelta, "nanoseconds", operator.le, self, other)

    def __gt__(self, other: Any) -> bool:
        return _nano_order(timedelta, "nanoseconds", operator.gt, self, other)

    def __ge__(self, other: Any) -> bool:
        return _nano_order(timedelta, "nanoseconds", operator.ge, self, other)

    def __hash__(self) -> int:
        plain = super().__hash__()
        return hash((plain, self.nanoseconds)) if self.nanoseconds else plain


def _below_micros(series: pl.Series) -> list[int]:
    """The nanoseconds below the microsecond of each value (0 for a missing one)."""
    return [0 if v is None else v % 1000 for v in series.cast(pl.Int64).to_list()]


def _datetime_cells(series: pl.Series) -> list[datetime | None]:
    """A datetime column as Python values that keep their nanoseconds.

    ``Series.to_list()`` cuts every value off at the microsecond. The values
    of a column that counts in nanoseconds come back as
    :class:`NanoDatetime`; those of any other column as plain datetimes.
    """
    values = series.to_list()
    if series.dtype.time_unit != "ns":  # type: ignore[union-attr]
        return values
    return [
        None if v is None else NanoDatetime.of(v, below)
        for v, below in zip(values, _below_micros(series))
    ]


def _duration_cells(series: pl.Series) -> list[timedelta | None]:
    """A duration column as Python values that keep their nanoseconds."""
    if series.dtype.time_unit != "ns":  # type: ignore[union-attr]
        return series.to_list()
    # built from the whole count: to_list() rounds a negative span towards zero
    return [
        (
            None
            if v is None
            else NanoTimedelta(microseconds=v // 1000, nanoseconds=v % 1000)
        )
        for v in _duration_ns(series)
    ]


def _datetime_texts(
    series: pl.Series, missing: str, per_value: bool = False
) -> list[str]:
    """Each datetime as the text pandas wrote for it; ``missing`` for a null.

    A value in a time zone is written like ``str(Timestamp)``: fractions of
    a second only where it has them, six digits or nine. So is every value
    when ``per_value`` is set. Otherwise a column without a time zone is
    written the way pandas writes it to CSV and HTML, every value alike: with
    the digits its finest value needs (three, six or nine), and as dates
    alone when every time is midnight.
    """
    values = _datetime_cells(series)
    if per_value or series.dtype.time_zone is not None:  # type: ignore[union-attr]
        return [missing if v is None else v.isoformat(sep=" ") for v in values]
    present = [v for v in values if v is not None]
    if any(getattr(v, "nanosecond", 0) for v in present):
        digits = 9
    elif any(v.microsecond % 1000 for v in present):
        digits = 6
    elif any(v.microsecond for v in present):
        digits = 3
    else:
        digits = 0
    dates_only = digits == 0 and all(
        v.hour == v.minute == v.second == 0 for v in present
    )
    out = []
    for v in values:
        if v is None:
            out.append(missing)
        elif dates_only:
            out.append(v.date().isoformat())
        else:
            text = datetime.isoformat(v, " ", "seconds")
            if digits:
                fraction = f"{v.microsecond:06d}{getattr(v, 'nanosecond', 0):03d}"
                text += "." + fraction[:digits]
            out.append(text)
    return out


def _duration_texts(
    series: pl.Series, missing: str, per_value: bool = False
) -> list[str]:
    """Each duration as the text pandas wrote for it; ``missing`` for a null.

    In CSV and HTML a column of whole days is written as ``2 days``; anything
    else, and every value when ``per_value`` is set, as
    ``2 days 00:00:00`` with fractions of a second where the value has them.
    """
    spans = _duration_ns(series)
    present = [v for v in spans if v is not None]
    if not per_value and present and all(v % 86_400_000_000_000 == 0 for v in present):
        return [
            missing if v is None else f"{v // 86_400_000_000_000} days" for v in spans
        ]
    return [missing if v is None else timedelta_str(v) for v in spans]


def _datetime_ms(series: pl.Series) -> list[int | None]:
    """Whole milliseconds since the Unix epoch (pandas' JSON date format)."""
    micros = series.cast(pl.Datetime("us", series.dtype.time_zone)).cast(pl.Int64)  # type: ignore[union-attr]
    return [None if v is None else v // 1000 for v in micros.to_list()]


# -- JSON -------------------------------------------------------------------

_POW10 = 10**10


def json_float(value: float | None) -> str:
    """Write a float the way ``DataFrame.to_json()`` does.

    Numbers are rounded to 10 decimal places, whole numbers keep a ``.0``,
    very large or very small numbers use exponent notation, and NaN and
    infinity become ``null``.
    """
    if value is None or value != value or value in (math.inf, -math.inf):
        return "null"
    negative = value < 0
    if negative:
        value = -value
    if value > 1e16 - 1 or (value != 0.0 and value < 1e-15):
        return "%.10g" % (-value if negative else value)
    whole = int(value)
    scaled = (value - whole) * 1e10
    frac = int(scaled)
    diff = scaled - frac
    if diff > 0.5:
        frac += 1
    elif diff == 0.5 and (frac == 0 or frac & 1):
        frac += 1
    if frac >= _POW10:
        frac = 0
        whole += 1
    if frac:
        text = f"{whole}." + f"{frac:010d}".rstrip("0")
    else:
        text = f"{whole}.0"
    return "-" + text if negative else text


def _json_str(value: str) -> str:
    return json.dumps(value).replace("/", "\\/")


def _json_cell(value: Any) -> str:
    """One value as a JSON token; dicts and lists are written as objects and arrays.

    Follows ``DataFrame.to_json()`` for a column of Python objects: numbers
    inside a container are formatted like any other, datetimes and dates are
    milliseconds since the Unix epoch, timedeltas are milliseconds, and
    anything else is written as its text.
    """
    if value is None:
        return "null"
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return json_float(float(value))
    if isinstance(value, str):
        return _json_str(value)
    if isinstance(value, Mapping):
        return (
            "{"
            + ",".join(
                f"{_json_str(k if isinstance(k, str) else str(k))}:{_json_cell(v)}"
                for k, v in value.items()
            )
            + "}"
        )
    if isinstance(value, (list, tuple, set, frozenset, np.ndarray, pl.Series)):
        return "[" + ",".join(_json_cell(v) for v in value) + "]"
    if isinstance(value, (np.datetime64, np.timedelta64)):
        if np.isnat(value):
            return "null"
        unit = (
            "datetime64[ms]" if isinstance(value, np.datetime64) else "timedelta64[ms]"
        )
        return str(int(value.astype(unit).astype(np.int64)))
    if isinstance(value, datetime):
        if value != value:  # pandas NaT
            return "null"
        gap = value - (
            _EPOCH if value.tzinfo is not None else _EPOCH.replace(tzinfo=None)
        )
        return str((gap.days * 86_400 + gap.seconds) * 1000 + gap.microseconds // 1000)
    if isinstance(value, date):
        return str((value - _EPOCH.date()).days * 86_400_000)
    if isinstance(value, timedelta):
        if value != value:
            return "null"
        return str(
            (value.days * 86_400 + value.seconds) * 1000 + value.microseconds // 1000
        )
    if isinstance(value, (bytes, bytearray)):
        return _json_str(bytes(value).decode("utf-8", "replace"))
    return _json_str(str(value))


def _json_values(series: pl.Series) -> list[str]:
    """One JSON token per value of a column."""
    dtype = series.dtype
    if dtype.is_float():
        return [json_float(v) for v in series.to_list()]
    if dtype.is_integer():
        return ["null" if v is None else str(v) for v in series.to_list()]
    if dtype == pl.Boolean:
        return [
            "null" if v is None else ("true" if v else "false")
            for v in series.to_list()
        ]
    if isinstance(dtype, pl.Datetime):
        return ["null" if v is None else str(v) for v in _datetime_ms(series)]
    if isinstance(dtype, pl.Duration):
        return [
            "null" if v is None else str(v // 1_000_000) for v in _duration_ns(series)
        ]
    if dtype == pl.Null:
        return ["null"] * len(series)
    return [_json_cell(v) for v in series.to_list()]


def _json_keys(series: pl.Series) -> list[str]:
    """Row labels as JSON object keys (without the quotes)."""
    dtype = series.dtype
    if isinstance(dtype, pl.Duration):
        return [
            "null" if v is None else str(v // 1_000_000) for v in _duration_ns(series)
        ]
    if isinstance(dtype, pl.Datetime):
        return ["null" if v is None else str(v) for v in _datetime_ms(series)]
    # a missing time is "null"; pandas wrote any other missing label as "nan"
    if dtype.is_float():
        return ["nan" if v is None else repr(float(v)) for v in series.to_list()]
    return ["nan" if v is None else str(v) for v in series.to_list()]


def to_json(
    df: pl.DataFrame,
    index: str | None = None,
    orient: Literal["columns", "records"] = "columns",
    keep_index_column: bool = False,
) -> str:
    """Write a table as JSON text, in the layout of ``DataFrame.to_json()``.

    Arguments:
        df: the table.
        index: name of the column holding the row labels (the old pandas
            index). With ``orient="columns"`` its values become the keys of
            each column's object; without it the keys are the row numbers.
        orient: ``"columns"`` gives ``{column: {row label: value}}``,
            ``"records"`` gives ``[{column: value}, ...]``.
        keep_index_column: also write the ``index`` column as a column of
            its own (for tables that were indexed by one of their columns).
    """
    columns = [
        c for c in df.columns if c != index or keep_index_column or orient == "records"
    ]
    values = {c: _json_values(df[c]) for c in columns}
    if orient == "records":
        names = [_json_str(c) for c in columns]
        rows = (
            "{" + ",".join(f"{n}:{values[c][i]}" for n, c in zip(names, columns)) + "}"
            for i in range(df.height)
        )
        return "[" + ",".join(rows) + "]"
    if index is None:
        keys = [str(i) for i in range(df.height)]
    else:
        keys = _json_keys(df[index])
        if len(set(keys)) != len(keys):
            raise ValueError("DataFrame index must be unique for orient='columns'.")
    quoted = [_json_str(k) for k in keys]
    parts = []
    for c in columns:
        body = ",".join(f"{k}:{v}" for k, v in zip(quoted, values[c]))
        parts.append(f"{_json_str(c)}:{{{body}}}")
    return "{" + ",".join(parts) + "}"


def _label_strings(series: pl.Series) -> list[str]:
    dtype = series.dtype
    if isinstance(dtype, pl.Duration):
        return _duration_texts(series, "NaT", per_value=True)
    if isinstance(dtype, pl.Datetime):
        return _datetime_texts(series, "NaT", per_value=True)
    return [str(v) for v in series.to_list()]


def normalized_dict(
    df: pl.DataFrame, index: str | None = None, keep_index_column: bool = False
) -> dict:
    """Flatten a table to ``{"<column>.<row label>": {0: value}}``.

    This is the shape ``pandas.json_normalize(df.to_dict()).to_dict()`` gave,
    which the fit result uses when it is dumped as a plain dict. ``index``
    and ``keep_index_column`` mean the same as in :func:`to_json`.

    Times come back as Python datetimes and timedeltas. Those of a column
    that counts in nanoseconds are :class:`NanoDatetime` and
    :class:`NanoTimedelta` values, which hold all nine digits, as the pandas
    scalars did.
    """
    if index is None:
        labels = [str(i) for i in range(df.height)]
    else:
        labels = _label_strings(df[index])
    out: dict[str, dict[int, Any]] = {}
    for c in df.columns:
        if c == index and not keep_index_column:
            continue
        column = df[c]
        if isinstance(column.dtype, pl.Datetime):
            cells: list = _datetime_cells(column)
        elif isinstance(column.dtype, pl.Duration):
            cells = _duration_cells(column)
        else:
            cells = column.to_list()
        if column.dtype.is_float() or column.dtype == pl.String:
            cells = [math.nan if v is None else v for v in cells]
        for label, value in zip(labels, cells):
            out[f"{c}.{label}"] = {0: value}
    return out


# -- CSV / HTML / Markdown --------------------------------------------------


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if value != value else repr(value)
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    return str(value)


def _csv_column(series: pl.Series) -> list[str]:
    if isinstance(series.dtype, pl.Datetime):
        return _datetime_texts(series, "")
    if isinstance(series.dtype, pl.Duration):
        return _duration_texts(series, "")
    if series.dtype == pl.Float32:
        # as Python floats these would be written with the digits of a double
        # (0.10000000149011612); NumPy writes the single-precision text (0.1)
        texts = series.fill_null(math.nan).to_numpy().astype(str).tolist()
        return ["" if t == "nan" else t for t in texts]
    return [_csv_cell(v) for v in series.to_list()]


def to_csv(
    df: pl.DataFrame, header: bool = True, columns: Sequence[str] | None = None
) -> str:
    """Write a table as CSV text, as ``DataFrame.to_csv(index=False)`` does.

    Floats are written with their shortest exact text (``7.0``, ``1e-05``),
    booleans as ``True`` / ``False`` and missing values as empty cells.
    Datetimes and durations keep their nanoseconds and their time zone.
    """
    names = list(columns) if columns is not None else df.columns
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    if header:
        writer.writerow(names)
    cells = [_csv_column(df[c]) for c in names]
    writer.writerows(zip(*cells))
    return out.getvalue()


_NUMBER_WITH_DECIMAL = re.compile(r"^\s*[\+-]?[0-9]+\.[0-9]*$")


def _trim_zeros(texts: list[str]) -> list[str]:
    def is_number(x: str) -> bool:
        return _NUMBER_WITH_DECIMAL.match(x) is not None

    def should_trim(values: list[str]) -> bool:
        numbers = [x for x in values if is_number(x)]
        return len(numbers) > 0 and all(x.endswith("0") for x in numbers)

    while should_trim(texts):
        texts = [x[:-1] if is_number(x) else x for x in texts]
    return [x + "0" if is_number(x) and x.endswith(".") else x for x in texts]


def _display_floats(values: list[float | None], digits: int = 6) -> list[str]:
    """Format a float column the way pandas displays it (6 digits)."""

    def fixed(v: float | None) -> str:
        return "NaN" if v is None or v != v else f"{v:.{digits}f}"

    def scientific(v: float | None) -> str:
        return "NaN" if v is None or v != v else f"{v:.{digits}e}"

    texts = _trim_zeros([fixed(v) for v in values])
    numbers = [abs(v) for v in values if v is not None and v == v]
    too_long = len(texts) > 0 and max(len(x) for x in texts) > digits + 6
    has_large = any(v > 1e6 for v in numbers)
    has_small = any(0 < v < 10 ** (-digits) for v in numbers)
    if has_small or (too_long and has_large):
        texts = [scientific(v) for v in values]
    return [x.strip() for x in texts]


_DISPLAY_ESCAPES = {"\t": "\\t", "\n": "\\n", "\r": "\\r"}


def _display_object(
    value: Any, depth: int = 0, quote: bool = False, escape: bool = True
) -> str:
    """Text of a cell the way pandas displays a Python object.

    Lists, tuples, sets and dicts are written out item by item (text inside a
    dict is quoted, text inside a list is not), three levels deep and at most
    a hundred items each.
    """
    if isinstance(value, Mapping) and depth < 3:
        pairs = [
            f"{_display_object(k, depth + 1, True, False)}: "
            f"{_display_object(v, depth + 1, True, False)}"
            for k, v in list(value.items())[:100]
        ]
        return "{" + ", ".join(pairs) + (", ..." if len(value) > 100 else "") + "}"
    if isinstance(value, (list, tuple, set, frozenset, np.ndarray)) and depth < 3:
        items = [
            _display_object(v, depth + 1, quote, escape)
            for v, _ in zip(value, range(100))
        ]
        body = ", ".join(items)
        if len(value) > 100:
            body += ", ..."
        elif isinstance(value, tuple) and len(value) == 1:
            body += ","
        if isinstance(value, (set, frozenset)):
            return "{" + body + "}"
        return f"[{body}]" if hasattr(value, "__setitem__") else f"({body})"
    text = str(value)
    if escape:
        for char, shown in _DISPLAY_ESCAPES.items():
            text = text.replace(char, shown)
    return f"'{text}'" if quote and isinstance(value, str) else text


def _display_cells(series: pl.Series) -> list[str]:
    dtype = series.dtype
    if dtype.is_float():
        return _display_floats(series.to_list())
    if isinstance(dtype, pl.Duration):
        return _duration_texts(series, "NaT")
    if isinstance(dtype, pl.Datetime):
        return _datetime_texts(series, "NaT")
    out = []
    for v in series.to_list():
        if v is None:
            if dtype in (pl.String, pl.Boolean):
                text = "NaN"  # how pandas shows a missing cell read from a CSV
            else:
                text = "None"
        elif isinstance(v, bool):
            text = "True" if v else "False"
        elif isinstance(v, datetime):
            text = v.isoformat(sep=" ")
        elif isinstance(v, float):
            # a number among Python objects: six decimals, trailing zeros dropped
            text = "NaN" if v != v else f"{v:.6f}".rstrip("0")
            text += "0" if text.endswith(".") else ""
        else:
            text = _display_object(v)
        out.append(text)
    return out


def to_html(df: pl.DataFrame) -> str:
    """Write a table as an HTML table, as ``DataFrame.to_html(index=False)`` does."""
    lines = [
        '<table border="1" class="dataframe">',
        "  <thead>",
        '    <tr style="text-align: right;">',
    ]
    lines += [f"      <th>{html_escape(str(c), quote=False)}</th>" for c in df.columns]
    lines += ["    </tr>", "  </thead>", "  <tbody>"]
    cells = [_display_cells(df[c]) for c in df.columns]
    for row in zip(*cells):
        lines.append("    <tr>")
        lines += [
            "      <td>"
            + html_escape(v.strip(), quote=False).replace("  ", "&nbsp;&nbsp;")
            + "</td>"
            for v in row
        ]
        lines.append("    </tr>")
    lines += ["  </tbody>", "</table>"]
    return "\n".join(lines)


def _markdown_cell(value: Any, dtype: Any) -> Any:
    if value is None:
        #: a gap in a number, True/False or text column is NaN for pandas,
        #: which tabulate writes as "nan"; in any other column it is left blank
        if dtype.is_numeric() or dtype in (pl.Boolean, pl.String):
            return math.nan
        return None
    if isinstance(value, timedelta):
        return timedelta_str(
            (value.days * 86_400 + value.seconds) * 1_000_000_000
            + value.microseconds * 1000
            + getattr(value, "nanoseconds", 0)
        )
    return value


def _markdown_column(series: pl.Series) -> list:
    if isinstance(series.dtype, pl.Datetime):
        return _datetime_texts(series, "NaT", per_value=True)
    if isinstance(series.dtype, pl.Duration):
        return _duration_texts(series, "NaT", per_value=True)
    return [_markdown_cell(v, series.dtype) for v in series.to_list()]


def _markdown_kind(series: pl.Series) -> str:
    """How pandas held a column when it handed the table to tabulate."""
    dtype = series.dtype
    if dtype.is_float() or dtype.is_unsigned_integer():
        return "float"
    if dtype == pl.String:
        return "float" if series.null_count() == len(series) > 0 else "other"
    if dtype == getattr(pl, "Int128", None):
        #: beyond the signed 64-bit range pandas had unsigned numbers, and
        #: beyond those plain Python ones
        low, high = series.min(), series.max()
        fits = low is not None and low >= 0 and high < 2**64  # type: ignore[operator]
        return "float" if fits else "other"
    return "int" if dtype.is_integer() else "other"


def to_markdown(df: pl.DataFrame, index: str | None = None) -> str:
    """Write a table as a Markdown pipe table, as ``DataFrame.to_markdown()`` does.

    With ``index`` set, that column comes first under a blank heading, the
    way pandas shows its index. Without it, no row labels are written.
    """
    from tabulate import tabulate

    columns = [c for c in df.columns if c != index]
    headers = list(columns)
    data = [_markdown_column(df[c]) for c in columns]
    dtypes = [df[c].dtype for c in columns]
    #: what each column was for pandas: "float" (or as good as: unsigned
    #: whole numbers, which tabulate writes as floats, and an empty CSV
    #: column, which pandas read as NaN), "int", or anything else
    kinds = [_markdown_kind(df[c]) for c in columns]
    if all(k in ("float", "int") for k in kinds) and "float" in kinds:
        # pandas hands tabulate one float array when every column is numeric
        data = [[float(v) for v in column] for column in data]
    elif (
        dtypes
        and all(d == pl.Boolean for d in dtypes)
        and not any(df[c].null_count() for c in columns)
    ):
        # ...and one True/False array, shown as 1 and 0, when every column is
        # True/False with nothing missing
        data = [[int(v) for v in column] for column in data]
    if index is not None:
        headers = [""] + headers
        data = [_label_strings(df[index])] + data
    rows = [list(row) for row in zip(*data)]
    return tabulate(rows, headers=headers, tablefmt="pipe")
