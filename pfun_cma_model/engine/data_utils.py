import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import polars as pl
from dateutil import parser as dateutil_parser  # type: ignore[import-untyped]
from numba import njit
from numpy import array, interp, nan, nansum, ndarray

from pfun_cma_model.engine.calc import (
    normalize_glucose,
    guess_glucose_units,
)
from pfun_cma_model.misc.frames import as_frame, hours_to_duration_ns

root_path = str(Path(__file__).parents[1])
mod_path = str(Path(__file__).parent)
if root_path not in sys.path:
    sys.path.insert(0, root_path)
if mod_path not in sys.path:
    sys.path.insert(0, mod_path)

use_fastmath_global = False
njit_parallel = njit(
    cache=True, nogil=True, fastmath=use_fastmath_global, parallel=True
)
njit_serial = njit(cache=True, nogil=True, fastmath=use_fastmath_global)

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_EPOCH_NAIVE = datetime(1970, 1, 1)
_NS_PER_DAY = 86_400_000_000_000


# -- reading times ----------------------------------------------------------


#: text that pandas read as a missing time
_NAT_TEXT = frozenset(("", "NaT", "nat", "NAT", "nan", "NaN", "NAN"))

#: the ISO 8601 layouts pandas read with ``format="ISO8601"``: a four-digit
#: year, then month and day behind one repeated separator (or as eight
#: digits), then a "T" or a space, a clock with or without colons, a fraction
#: of a second and a "Z" or a UTC offset. Week dates and day-of-year dates
#: are not among them.
_ISO_TEXT = re.compile(
    r"[ \t\n\r\f\v]*(?P<year>\d{4})"
    r"(?:"
    r"(?P<sep>[-/.\\ ])(?P<month>\d{1,2})(?:(?P=sep)(?P<day>\d{1,2}))?"
    r"|(?P<cmonth>\d{2})(?P<cday>\d{2})"
    r")?"
    r"(?P<clock>[T ]"
    r"(?:"
    r"(?P<hour>\d{1,2}):(?P<minute>\d{1,2})(?::(?P<second>\d{1,2})(?:\.(?P<frac>\d*))?)?"
    r"|(?P<chour>\d{2})(?:(?P<cminute>\d{2})(?:(?P<csecond>\d{2})(?:\.(?P<cfrac>\d*))?)?)?"
    r")"
    r"[ \t\n\r\f\v]*"
    r"(?:(?P<utc>Z)[ \t\n\r\f\v]*"
    r"|(?P<sign>[+-])(?P<zh>\d{1,2}+)(?::?(?P<zm>\d{1,2})[ \t\n\r\f\v]*)?)?"
    r")?\Z"
)


def _parse_iso(text: str) -> Optional[tuple[datetime, int]]:
    """Read ISO 8601 text as a datetime plus the nanoseconds it cannot hold.

    Returns None for text that stands for a missing time ("", "NaT", "nan").
    """
    if text in _NAT_TEXT:
        return None
    found = _ISO_TEXT.match(text)
    if found is None:
        raise ValueError(f"Time data {text} is not ISO8601 format")
    part = found.groupdict()
    day = part["day"] or part["cday"]
    fraction = part["frac"] if part["frac"] is not None else part["cfrac"]
    if (part["clock"] is not None and day is None) or len(fraction or "") > 18:
        raise ValueError(f"Time data {text} is not ISO8601 format")
    fraction = (fraction or "")[:9].ljust(9, "0")
    zone = None
    if part["utc"]:
        zone = timezone.utc
    elif part["sign"]:
        hours, minutes = int(part["zh"]), int(part["zm"] or 0)
        if hours >= 24 or minutes >= 60:
            raise ValueError(f"Time data {text} is not ISO8601 format")
        offset = timedelta(hours=hours, minutes=minutes)
        zone = timezone(-offset if part["sign"] == "-" else offset)
    try:
        stamp = datetime(
            int(part["year"]),
            int(part["month"] or part["cmonth"] or 1),
            int(day or 1),
            int(part["hour"] or part["chour"] or 0),
            int(part["minute"] or part["cminute"] or 0),
            int(part["second"] or part["csecond"] or 0),
            int(fraction[:6]),
            tzinfo=zone,
        )
    except ValueError:
        raise ValueError(f"Time data {text} is not ISO8601 format") from None
    return stamp, int(fraction[6:])


_NOT_DATES = frozenset("aAmMpPtT")
_FOUR_DIGITS = re.compile(r"(?<!\d)\d{4}(?!\d)")
_UTC_BEFORE_OFFSET = re.compile(r"\b(?:UTC|GMT)(?=[+-]\d)")
_GMT_WORD = re.compile(r"\bGMT\b")
_CLOCK_ONLY = re.compile(r"(?:[01]?\d|2[0-3]):[0-5]\d")  # matched after lstrip()
_DAY_FIRST = re.compile(r"(\d{1,2})([-/.])(\d{1,2})\2\d{4}(?!\d)")  # matched after lstrip()


def _named_zone(name: Optional[str], offset: Optional[int]) -> Optional[timezone]:
    """The zone for a name or offset found in text. Only UTC is known by name."""
    if offset == 0:
        return timezone.utc
    if offset:
        return timezone(timedelta(seconds=offset))
    if name is not None:
        raise ValueError(f'un-recognized timezone "{name}"')
    return None


def _parse_free(text: str, dayfirst: bool = False) -> Optional[tuple[datetime, int]]:
    """Read a time written in no fixed layout, as pandas did without a format.

    ISO 8601 text is read as `_parse_iso` reads it. Anything else goes to
    dateutil, which is what pandas fell back to: "01/31/2024 01:00 PM",
    "31 Jan 2024 13:00", "Wed, 31 Jan 2024 13:00:00 +0100". A date without a
    year or a day is filled in from 0001-01-01, and a clock without a date is
    taken as today. Text that is a number below 1000 is not a time.
    """
    if text in _NAT_TEXT:
        return None
    try:
        return _parse_iso(text)
    except ValueError:
        pass
    if text in _NOT_DATES:
        raise ValueError(f"Given date string {text} not likely a datetime")
    if not text.startswith("0"):
        try:
            number = float(text)
        except ValueError:
            pass
        else:
            if number < 1000:
                raise ValueError(f"Given date string {text} not likely a datetime")
    words = text
    if _FOUR_DIGITS.search(words):
        #: next to a four-digit year pandas took "UTC+01:00" as that offset
        #: and a bare "GMT" as a word, not a zone
        words = _GMT_WORD.sub("", _UTC_BEFORE_OFFSET.sub("", words))
    default = datetime(1, 1, 1)
    if _CLOCK_ONLY.match(words.lstrip()):
        default = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        stamp = dateutil_parser.parse(
            words,
            default=default,
            dayfirst=dayfirst,
            yearfirst=False,
            tzinfos=_named_zone,
        )
    except (ValueError, OverflowError) as exc:
        raise ValueError(
            f"Unknown datetime string format, unable to parse: {text}"
        ) from exc
    return stamp, 0


def _free_reader(texts: Iterable[Any]) -> Any:
    """The reader for a list of times in no fixed layout.

    The first time decides whether the day is written before the month
    ("13/01/2024"), as it did for pandas.
    """
    first = next((v for v in texts if isinstance(v, str) and v not in _NAT_TEXT), "")
    found = _DAY_FIRST.match(first.lstrip())
    dayfirst = found is not None and int(found[1]) > 12 >= int(found[3])
    if not dayfirst:
        return _parse_free
    return lambda text: _parse_free(text, dayfirst=True)


def _is_missing(value: Any) -> bool:
    """True for None and for the NaT of NumPy and pandas."""
    if value is None:
        return True
    return isinstance(value, (datetime, np.datetime64)) and bool(value != value)


def _to_datetimes(values: Any, free: bool = False) -> List[Optional[datetime]]:
    """Return the values as Python datetimes (text is parsed).

    Accepts a polars column, a NumPy ``datetime64`` array, or any sequence of
    datetimes, dates, ``datetime64`` values and text. Text is ISO 8601, or in
    any layout `_parse_free` reads when ``free`` is set. A missing time comes
    back as None.
    """
    if isinstance(values, pl.Series):
        if values.dtype == pl.String:
            values = values.to_list()
        elif isinstance(values.dtype, (pl.Datetime, pl.Date)):
            values = values.to_list()
        elif values.dtype.is_numeric() or values.dtype == pl.Object:
            #: numbers, lists and dicts are values that failed to parse (ValueError,
            #: so HTTP 400), as they were for pandas; other types are a TypeError
            first = next((v for v in values.to_list() if v is not None), None)
            raise ValueError(f"Time data {first} is not ISO8601 format")
        else:
            raise TypeError(
                f"expected a column of datetimes or ISO 8601 text, got {values.dtype}"
            )
    elif isinstance(values, ndarray) and values.dtype.kind == "M":
        values = values.astype("datetime64[us]").tolist()
    elif not isinstance(values, (list, tuple)):
        values = list(values)
    read = _free_reader(values) if free else _parse_iso
    out: List[Optional[datetime]] = []
    for v in values:
        if _is_missing(v):
            out.append(None)
            continue
        if isinstance(v, np.datetime64):
            v = v.astype("datetime64[us]").item()
        if isinstance(v, datetime):
            out.append(v)
        elif isinstance(v, date):
            out.append(datetime(v.year, v.month, v.day))
        elif isinstance(v, str):
            parsed = read(v)
            out.append(None if parsed is None else parsed[0])
        elif isinstance(v, (bool, np.bool_)):
            raise TypeError(f"cannot read {v!r} as a datetime")
        else:
            raise ValueError(f"Time data {v} is not ISO8601 format")
    return out


def _utc_micros(stamp: datetime) -> int:
    """Microseconds since the Unix epoch. A naive datetime is taken as UTC."""
    delta = stamp - (_EPOCH_NAIVE if stamp.tzinfo is None else _EPOCH_UTC)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def _epoch_ns_and_gaps(values: Any, free: bool = False) -> tuple[ndarray, ndarray]:
    """Nanoseconds since the Unix epoch (UTC), and which of the times are missing.

    Reads any input `_to_datetimes` reads. Nanosecond precision is kept for
    polars and NumPy datetimes and for text with more than six fractional
    digits. Naive times are taken as UTC. A missing time counts as 0
    nanoseconds and is marked in the second array.
    """
    if isinstance(values, pl.Series) and isinstance(values.dtype, pl.Datetime):
        stamps = values
        if values.dtype.time_zone is None:  # type: ignore[union-attr]
            stamps = values.dt.replace_time_zone("UTC")
        counts = stamps.cast(pl.Datetime("ns", "UTC")).cast(pl.Int64).fill_null(0)
        return counts.to_numpy().astype(np.int64), values.is_null().to_numpy()
    if isinstance(values, ndarray) and values.dtype.kind == "M":
        missing = np.isnat(values)
        ns = values.astype("datetime64[ns]").astype(np.int64)
        return np.where(missing, 0, ns), missing
    if isinstance(values, pl.Series):
        values = values.to_list()
    elif not isinstance(values, (list, tuple)):
        values = list(values)
    read = _free_reader(values) if free else _parse_iso
    out, gaps = [], []
    for v in values:
        parsed = None
        if _is_missing(v):
            pass
        elif isinstance(v, np.datetime64):
            parsed = (None, int(v.astype("datetime64[ns]").astype(np.int64)))
        elif isinstance(v, str):
            text = read(v)
            if text is not None:
                parsed = (None, _utc_micros(text[0]) * 1000 + text[1])
        else:
            #: a pandas Timestamp also carries nanoseconds
            nanos = getattr(v, "nanosecond", 0) if isinstance(v, datetime) else 0
            parsed = (None, _utc_micros(_to_datetimes([v])[0]) * 1000 + nanos)  # type: ignore[arg-type]
        gaps.append(parsed is None)
        out.append(0 if parsed is None else parsed[1])
    return array(out, dtype=np.int64), array(gaps, dtype=bool)


def _epoch_ns(values: Any) -> ndarray:
    """Nanoseconds since the Unix epoch (UTC) for any input `_to_datetimes` reads.

    Nanosecond precision is kept for polars and NumPy datetimes and for ISO
    text with more than six fractional digits. Naive times are taken as UTC.
    """
    if isinstance(values, pl.Series) and isinstance(values.dtype, pl.Datetime):
        stamps = values
        if values.dtype.time_zone is None:  # type: ignore[union-attr]
            stamps = values.dt.replace_time_zone("UTC")
        return stamps.cast(pl.Datetime("ns", "UTC")).cast(pl.Int64).to_numpy()
    if isinstance(values, ndarray) and values.dtype.kind == "M":
        return values.astype("datetime64[ns]").astype(np.int64)
    ns, gaps = _epoch_ns_and_gaps(values)
    if gaps.any():
        raise AttributeError("'NoneType' object has no attribute 'tzinfo'")
    return ns


def _time_ns(series: pl.Series) -> ndarray:
    """Nanoseconds since the Unix epoch for a datetime (or ISO text) column."""
    return _epoch_ns(series)


def _time_column(name: str, time_ns: ndarray) -> pl.Series:
    """A UTC datetime column, in microseconds unless nanoseconds are needed."""
    if (time_ns % 1000 == 0).all():
        return pl.Series(name, time_ns // 1000, dtype=pl.Datetime("us", "UTC"))
    return pl.Series(name, time_ns, dtype=pl.Datetime("ns", "UTC"))


def _float_column(series: pl.Series) -> ndarray:
    """A column as a float array, with missing values as NaN.

    Text is read with ``float()``, so a cell that is not a number raises
    ``ValueError`` instead of being taken as missing.
    """
    if series.dtype == pl.String:
        return array(
            [nan if v is None else float(v) for v in series.to_list()], dtype=float
        )
    if series.dtype == pl.Object:
        #: cells that are Python objects: NumPy converts them one by one, and
        #: raises TypeError for a dict and ValueError for a list, as it did
        #: for the pandas column
        cells = np.empty(len(series), dtype=object)
        for i, v in enumerate(series.to_list()):
            cells[i] = nan if v is None else v
        return cells.astype(float)
    try:
        return series.cast(pl.Float64).to_numpy().astype(float)
    except pl.exceptions.PolarsError as exc:
        raise ValueError(
            f"could not convert the '{series.name}' column ({series.dtype}) to float"
        ) from exc


def _reject_text(series: pl.Series, operation: str) -> None:
    """Raise TypeError for a text column, which cannot be averaged."""
    if series.dtype == pl.String:
        #: the wording pandas used, which the API passes on in its error body
        raise TypeError(f"dtype 'str' does not support operation '{operation}'")


def _nargsort(values: ndarray) -> ndarray:
    """Positions that sort ``values`` ascending, with NaN last.

    Uses NumPy's default (quicksort) ordering, which is what the pandas
    version of this module sorted with, so that rows with equal keys come
    out in the same order as before.
    """
    values = np.asarray(values)
    positions = np.arange(len(values))
    mask = values != values
    order = positions[~mask][values[~mask].argsort(kind="quicksort")]
    return np.concatenate([order, positions[mask]])


# -- conversions ------------------------------------------------------------


def reindex_as_data(
    mdf: pl.DataFrame, dindex: Any, dt: timedelta, index: str = "time"
) -> pl.DataFrame:
    """Line a table [mdf] up with the times in [dindex], within a tolerance [dt].

    For each time in ``dindex`` the nearest row of ``mdf`` (by its ``index``
    column) is taken. Where no row lies within ``dt``, the values are null.
    """
    target = pl.DataFrame({index: pl.Series(dindex)}).with_row_index("__order")
    target = target.cast({index: mdf.schema[index]})
    out = target.sort(index).join_asof(
        mdf.sort(index), on=index, strategy="nearest", tolerance=dt
    )
    return out.sort("__order").drop("__order")


def to_decimal_days(ixs: Any) -> ndarray:
    """convert datetimes -> array[float] (decimal days; NaN for a missing time)"""
    return array(
        [
            (
                nan
                if ix is None
                else (ix.year * 365.0) + ix.timetuple().tm_yday + (ix.hour / 24.0)
            )
            for ix in _to_datetimes(ixs, free=True)
        ],
        dtype=float,
    )


def to_decimal_hours(ixs: Any) -> ndarray:
    """convert datetimes -> array[float] (decimal hours; 0.0 for a missing time)"""
    return array(
        [
            (
                0.0
                if ix is None
                else nansum(
                    [
                        ix.year * 365.0 * 24.0,
                        ix.timetuple().tm_yday * 24.0,
                        ix.hour,
                        (ix.minute / 60.0),
                        (ix.second / 3600.0),
                    ]
                )
            )
            for ix in _to_datetimes(ixs, free=True)
        ],
        dtype=float,
    )


def to_decimal_secs(ixs: Any) -> ndarray:
    """convert datetimes -> array[float] (decimal seconds, counted on from the first)

    The first value is the first time in decimal hours, as seconds. Each
    later value adds the time elapsed since the sample before it. A step
    into or out of a missing time adds nothing, and gives the first value.
    """
    if not isinstance(ixs, (pl.Series, ndarray, list, tuple)):
        ixs = list(ixs)
    stamps = _to_datetimes(ixs, free=True)
    #: elapsed time between samples, from UTC instants (so a DST change in a
    #: local time zone does not add or drop an hour)
    time_ns, gaps = _epoch_ns_and_gaps(ixs, free=True)
    steps = np.diff(time_ns) / 1_000_000_000
    broken = gaps[1:] | gaps[:-1]
    steps[broken] = 0.0
    elapsed = np.cumsum(steps)
    elapsed[broken] = 0.0
    return 3600.0 * to_decimal_hours(stamps)[0] + np.concatenate([[0.0], elapsed])


def _ns_to_decimal_hours(ns: ndarray) -> ndarray:
    """Whole-nanosecond durations -> decimal hours (fractions of a second dropped)."""
    ns = np.asarray(ns, dtype=np.int64)
    days, rem = np.divmod(ns, _NS_PER_DAY)
    hours, rem = np.divmod(rem, 3_600_000_000_000)
    minutes, rem = np.divmod(rem, 60_000_000_000)
    seconds = rem // 1_000_000_000
    return ((days * 24.0 + hours) + (minutes / 60.0)) + (seconds / 3600.0)


def _timedelta_ns(dt: timedelta) -> int:
    return (dt.days * 86_400 + dt.seconds) * 1_000_000_000 + dt.microseconds * 1000


def dt_to_decimal_hours(dt: timedelta) -> float:
    """convert timedelta -> float (decimal hours)"""
    return float(_ns_to_decimal_hours(array([_timedelta_ns(dt)]))[0])


def dt_to_decimal_secs(dt: timedelta) -> float:
    """convert timedelta -> float (decimal seconds)"""
    days, rem = divmod(_timedelta_ns(dt), _NS_PER_DAY)
    hours, rem = divmod(rem, 3_600_000_000_000)
    minutes, rem = divmod(rem, 60_000_000_000)
    seconds = rem // 1_000_000_000
    return float(
        nansum(
            [
                days * 24.0 * 3600.0,
                hours * 3600.0,
                60.0 * minutes,
                seconds,
            ]
        )
    )


def to_tod_hours(ixs: Any) -> ndarray:
    """convert datetimes -> array[float] (decimal hours, [0.0, 23.99])

    A missing time in a column or an array gives NaN. In a plain list a
    ``None`` is not a time, and raises AttributeError.
    """
    if not isinstance(ixs, (pl.Series, ndarray, list, tuple)):
        ixs = list(ixs)
    if not isinstance(ixs, (pl.Series, ndarray)) and any(ix is None for ix in ixs):
        raise AttributeError("'NoneType' object has no attribute 'hour'")
    return array(
        [
            (
                nan
                if tix is None
                else float(tix.hour + (tix.minute / 60.0) + (tix.second / 3600.0))
            )
            for tix in _to_datetimes(ixs, free=True)
        ],
        dtype=float,
    )


def _tod_hours_from_ns(time_ns: ndarray) -> ndarray:
    """Time of day in decimal hours for UTC times given in nanoseconds."""
    secs = (time_ns // 1_000_000_000) % 86_400
    hours, rem = np.divmod(secs, 3600)
    minutes, seconds = np.divmod(rem, 60)
    return (hours + (minutes / 60.0)) + (seconds / 3600.0)


@njit_serial
def _diff_tod_hours(tod0: float, tod1: float) -> float:
    return 12.0 - abs(abs(tod0 - tod1) - 12.0)


def diff_tod_hours(
    tod0: Union[ndarray, pl.Series, float, int, List],
    tod1: Union[ndarray, pl.Series, float, int, List],
) -> Union[float, ndarray]:
    """compute the absolute 'clock distance' between two time-of-day (decimal hours) arrays."""

    def _pre_conv(tod):
        if isinstance(tod, ndarray):
            return tod
        elif isinstance(tod, pl.Series):
            tod = _float_column(tod)
        elif any([isinstance(tod, float), isinstance(tod, int)]):
            tod = float(tod)
        elif isinstance(tod, list):
            tod = array(tod, dtype=float)
        return tod

    tod0, tod1 = _pre_conv(tod0), _pre_conv(tod1)
    tod_diff = _diff_tod_hours(tod0, tod1)
    return tod_diff


# -- missing data and downsampling ------------------------------------------


def _index_seconds(series: pl.Series) -> ndarray:
    """The values of an index column as floats (seconds for times)."""
    dtype = series.dtype
    if isinstance(dtype, pl.Datetime):
        per_second = {"ms": 10**3, "us": 10**6, "ns": 10**9}[dtype.time_unit]  # type: ignore[index]
        return array(
            [round(v / per_second, 6) for v in series.cast(pl.Int64).to_list()],
            dtype=float,
        )
    if isinstance(dtype, pl.Duration):
        ns = series.cast(pl.Duration("ns")).cast(pl.Int64).to_numpy()
        days, rem = np.divmod(ns, _NS_PER_DAY)
        hours, rem = np.divmod(rem, 3_600_000_000_000)
        minutes, rem = np.divmod(rem, 60_000_000_000)
        seconds = rem // 1_000_000_000
        return (
            ((days * 24.0 * 3600.0 + hours * 3600.0) + 60.0 * minutes) + seconds
        ).astype(float)
    if not dtype.is_float():
        raise RuntimeError(
            f"the '{series.name}' column (currently: {dtype}) "
            "must hold datetimes, durations or floats!"
        )
    return series.to_numpy().astype(float)


def interp_missing_data(
    df: Union[pl.DataFrame, pl.Series],
    cols: Optional[List[str]] = None,
    index: str = "time",
) -> pl.DataFrame:
    """
    Interpolates missing data in a DataFrame.

    Parameters:
        df (DataFrame): The DataFrame to interpolate missing data in.
        cols (list): Optional. A list of column names to interpolate missing data for. If not provided, all columns in the DataFrame (other than the index column) will be used.
        index (str): Name of the column to interpolate along (datetimes, durations or floats). This was the pandas index.

    Returns:
        DataFrame: The DataFrame with the missing data interpolated.
    """
    if isinstance(df, pl.Series):
        df = df.to_frame()
    if df.height == 0:
        #: the pandas version looked at the first row label
        raise IndexError("index 0 is out of bounds for axis 0 with size 0")
    xall = _index_seconds(df[index])
    if cols is None:
        cols = []
    if len(cols) == 0:
        cols = [c for c in df.columns if c != index]
    filled = []
    for col in cols:
        series = df[col]
        missing = series.is_null().to_numpy()
        if series.dtype.is_float():
            missing = missing | series.is_nan().fill_null(False).to_numpy()
        if not missing.any():
            continue  # nothing to fill: the column is left as it is, whatever it holds
        if not series.dtype.is_numeric():
            raise TypeError(
                f"cannot interpolate the '{col}' column: it holds {series.dtype}, not numbers"
            )
        y = _float_column(series)
        y[missing] = interp(xall[missing], xall[~missing], y[~missing])
        filled.append(pl.Series(col, y))
    return df.with_columns(filled) if filled else df


@njit_serial
def _binned_mean(values: ndarray, labels: ndarray, nbins: int) -> ndarray:
    """Mean of ``values`` per bin, skipping NaN. Empty bins give NaN.

    Sums are compensated (Kahan), as in the pandas group mean, so the means
    are the same numbers the pandas version of this module produced.
    """
    sums = np.zeros(nbins)
    comp = np.zeros(nbins)
    nobs = np.zeros(nbins, dtype=np.int64)
    for i in range(values.shape[0]):
        lab = labels[i]
        if lab < 0:
            continue
        val = values[i]
        if val == val:
            nobs[lab] += 1
            y = val - comp[lab]
            t = sums[lab] + y
            comp[lab] = t - sums[lab] - y
            if comp[lab] != comp[lab]:
                comp[lab] = 0.0
            sums[lab] = t
    out = np.empty(nbins)
    for k in range(nbins):
        out[k] = sums[k] / nobs[k] if nobs[k] > 0 else np.nan
    return out


def _downsample_freq_ns(tmin_ns: int, tmax_ns: int, N: int) -> int:
    """Width of one bin (nanoseconds) so that the time span gives N samples.

    The span is taken in decimal hours and cut to a whole microsecond when
    it comes out as one (otherwise a whole nanosecond), then divided by
    N - 1 and cut off again, as the pandas version did.
    """
    #: the span as pandas' Timedelta.total_seconds() gave it: whole seconds
    #: plus the microseconds as a fraction (nanoseconds are left out)
    whole_seconds, micros = divmod((tmax_ns - tmin_ns) // 1000, 1_000_000)
    span_seconds = whole_seconds + micros / 1_000_000
    span_hours = span_seconds / 3600
    span_ns = int((span_hours * 3600) * 1_000_000_000)
    if span_ns % 1000 == 0:
        return int((span_ns // 1000) / (N - 1)) * 1000
    return int(span_ns / (N - 1))


def _local_midnight_ns(instant_ns: int, zone: Optional[str]) -> int:
    """The UTC instant (ns) of midnight on the local day that holds ``instant_ns``."""
    if zone is None or zone == "UTC":
        return instant_ns - (instant_ns % _NS_PER_DAY)
    wall = (
        pl.Series([instant_ns], dtype=pl.Datetime("ns", "UTC"))
        .dt.convert_time_zone(zone)
        .dt.replace_time_zone(None)
    )
    wall_ns = int(wall.cast(pl.Int64)[0])
    midnight = pl.Series([wall_ns - (wall_ns % _NS_PER_DAY)], dtype=pl.Datetime("ns"))
    return int(
        midnight.dt.replace_time_zone(zone)
        .dt.convert_time_zone("UTC")
        .cast(pl.Int64)[0]
    )


def downsample_data(
    df: pl.DataFrame, N: int = 1024, index: str = "time"
) -> pl.DataFrame:
    """
    Downsamples the given DataFrame to obtain N (default=1024) samples.

    Parameters:
    - df (DataFrame): The DataFrame to be downsampled.
    - N (integer): Number of samples in the result.
    - index (str): Name of the datetime column to downsample along. This was the pandas index.

    Returns:
    - df (DataFrame): The downsampled DataFrame with 'N' timesteps: the start of each time bin in the ``index`` column, and the mean of every other column over that bin (null where a bin is empty).
      Bins are counted from midnight of the first day in the time zone of the ``index`` column, and the returned times keep that time zone (naive times stay naive).
    """
    times = df[index]
    time_ns, missing = _epoch_ns_and_gaps(times)
    if missing.any():
        #: rows without a time fall in no bin, as NaT rows did in pandas' resample
        df = df.filter(pl.Series(~missing))
        time_ns = time_ns[~missing]
    tmin, tmax = int(time_ns.min()), int(time_ns.max())
    #: end up with N samples
    freq = _downsample_freq_ns(tmin, tmax, N)
    #: bins are counted from midnight of the first day, in the input's time zone
    zone = times.dtype.time_zone if isinstance(times.dtype, pl.Datetime) else "UTC"  # type: ignore[union-attr]
    origin = _local_midnight_ns(tmin, zone)
    first = tmin - ((tmin - origin) % freq)
    last_offset = (tmax - origin) % freq
    last = tmax + (freq - last_offset) if last_offset > 0 else tmax + freq
    nbins = (last - first) // freq
    labels = (time_ns - first) // freq
    labelled = _time_column(index, first + freq * np.arange(nbins, dtype=np.int64))
    if zone is None:
        labelled = labelled.dt.replace_time_zone(None)
    elif zone != "UTC":
        labelled = labelled.dt.convert_time_zone(zone)
    columns = [labelled]
    for col in df.columns:
        if col == index:
            continue
        _reject_text(df[col], "mean")
        means = _binned_mean(_float_column(df[col]), labels, nbins)
        columns.append(pl.Series(col, means).fill_nan(None))
    return pl.DataFrame(columns)


def _has_dt_accessor(local: pl.Series) -> bool:
    """True for a ``ts_local`` column that can stand in for ``ts_utc``.

    That is a datetime column, or ISO 8601 text in which the first time
    carries a UTC offset (which is also how `as_frame` hands on datetimes
    whose offset polars has no zone for).
    """
    if isinstance(local.dtype, pl.Datetime):
        return True
    if local.dtype != pl.String:
        return False
    first = None
    try:
        for text in local.to_list():
            parsed = None if text is None else _parse_iso(text)
            if first is None and parsed is not None:
                first = parsed[0]
    except ValueError:
        return False
    return first is not None and first.tzinfo is not None


def _is_naive(local: pl.Series, as_iso_text: bool) -> bool:
    """True when a column of local times carries no time zone or UTC offset.

    A datetime column says so itself, whatever is missing from it. The
    ``time`` column was read as ISO 8601 text (``as_iso_text``), where the
    first time that is not missing decides, and a column with nothing but
    missing times has no offset. For anything else the first row decides.
    """
    if isinstance(local.dtype, pl.Datetime):
        return local.dtype.time_zone is None
    if len(local) == 0:
        return as_iso_text
    if as_iso_text and local.dtype in (pl.String, pl.Null):
        for text in local.to_list():
            parsed = None if text is None else _parse_iso(text)
            if parsed is not None:
                return parsed[0].tzinfo is None
        return True
    first = _to_datetimes(local[:1])[0]
    return first is not None and first.tzinfo is None


def _first_display_time(display: pl.Series) -> Optional[datetime]:
    """The first display time, read the way pandas read the display column.

    pandas read this column without a fixed format, so text may be in any
    layout `_parse_free` reads, and whole numbers count nanoseconds since
    1970. Every row of a text column has to be a time (or missing), although
    only the first one is used.
    """
    if display.dtype == pl.Null:
        return None
    if display.dtype == pl.Object:
        first = next((v for v in display.to_list() if v is not None), None)
        raise TypeError(f"{type(first)} is not convertible to datetime")
    if display.dtype == pl.String:
        stamps = _to_datetimes(display, free=True)
        return stamps[0] if stamps else None
    if display.dtype.is_numeric() and len(display) > 0:
        first = display[0]
        if first is None or first != first:
            return None
        return _EPOCH_NAIVE + timedelta(microseconds=int(first) // 1000)
    return _to_datetimes(display[:1])[0] if len(display) > 0 else None


def _utcoffset_or_gap(display0: datetime, system: Any) -> float:
    """The timezone offset used to shift the data, from its first sample.

    If the first display time carries a UTC offset, that offset (seconds) is
    returned. Otherwise the gap between the first display time and the
    first system time is returned in hours.
    """
    offset = display0.utcoffset()
    if offset is not None:
        return offset.total_seconds()
    system0 = _to_datetimes(system[:1])[0]
    if system0.tzinfo is not None:  # type: ignore[union-attr]
        raise TypeError("Cannot subtract tz-naive and tz-aware datetime-like objects.")
    return (display0 - system0).total_seconds() / 3600.0  # type: ignore[operator]


def format_data(
    records: Union[Dict, pl.DataFrame],
    N: int = 1024,
    tz_offset: Optional[Union[int, float]] = None,
) -> pl.DataFrame:
    """Format data for the model.

    Notes:
    - The `ts_utc` and `ts_local` columns are converted to `systemTime` and `displayTime` columns.
    - Glucose will be normalized to [0.0, 2.0], where 0.0 is very low and 2.0 is very high. This is done by calling the `normalize_glucose` function from the `pfun_cma_model.engine.calc` module.
    - If `tz_offset` is not provided, it will be computed from the `ts_local` column.
    - The output will contain exactly 1024 samples (corresponding to 1.40625-minute intervals for a single 24-hour period). Chosen for performance reasons, as the integer indices of the output will contain exactly 4096 bytes. This is done by calling the `downsample_data` function from the `pfun_cma_model.engine.data_utils` module.

    Parameters:
    - records (Dict | DataFrame): The records to be formatted (a polars DataFrame, or anything `pfun_cma_model.misc.frames.as_frame` accepts).
    - N (integer): Desired number of samples in the result (default=1024).
    - tz_offset (None | int | float): The timezone offset in decimal seconds.

    Returns:
    - df (DataFrame): The formatted data, a polars DataFrame with the columns `time`, `value`, `tod`, `t` and `G`, sorted by `t`.
    """
    df = as_frame(records)
    if not any([col in df.columns for col in ["ts_utc", "ts_local", "time"]]):
        raise RuntimeError(
            "No raw time column ('ts_utc', 'ts_local', 'time') was present in the provided dataframe...\n"
            "Perhaps this data has already been formatted?"
        )
    columns: Dict[str, Any] = {name: df[name] for name in df.columns}
    only_time = not any(["ts_utc" in columns, "ts_local" in columns])
    if only_time:
        columns["ts_local"] = columns["time"]
    if "ts_utc" not in columns:
        if not only_time and not _has_dt_accessor(columns["ts_local"]):
            #: pandas reached for the column's datetime accessor here
            raise AttributeError("Can only use .dt accessor with datetimelike values")
        if _is_naive(columns["ts_local"], as_iso_text=only_time):
            raise TypeError(
                "Cannot convert tz-naive timestamps, use tz_localize to localize"
            )
        columns["ts_utc"] = columns["ts_local"]
    if "systemTime" not in columns:
        columns["systemTime"] = columns["ts_utc"]
    if "displayTime" not in columns:
        columns["displayTime"] = columns["ts_local"]
    #: input time (utc, tz-aware)
    system, display = columns["systemTime"], columns["displayTime"]
    time_ns, gaps = _epoch_ns_and_gaps(system)
    #: the display times only give the offset, but every one of them is read
    display0 = (
        _to_datetimes(system[:1])[0]
        if display is system and len(system) > 0
        else _first_display_time(display)
    )
    #: a missing time stops the formatting, with the errors the pandas version gave
    if tz_offset is None and len(display) > 0 and display0 is None:
        raise ValueError("NaTType does not support utcoffset")
    if gaps.any():
        raise AttributeError("'NaTType' object has no attribute 'components'")
    #: compute the tz_offset if not given
    if tz_offset is None:
        if len(display) == 0:
            raise IndexError("list index out of range")
        tz_offset = _utcoffset_or_gap(display0, system)  # type: ignore[arg-type]
    #: offset using tz_offset
    time_ns = time_ns + int((tz_offset * 3600) * 1_000_000_000)
    tod = _tod_hours_from_ns(time_ns)
    t = _ns_to_decimal_hours(hours_to_duration_ns(tod))
    if "value" not in columns:
        columns["value"] = columns["sg"]  # for practice data
    gvalues = _float_column(
        columns["value"]
    )  # raises ValueError for text that is no number
    #: the readings are averaged below, which text (even numeric text) does not support
    _reject_text(columns["value"], "mean")
    if columns["value"].dtype == pl.Null:
        #: nothing but missing values: pandas held these as Python objects,
        #: which NumPy refused to interpolate (TypeError, not ValueError)
        raise TypeError(
            "Cannot cast array data from dtype('O') to dtype('float64') "
            "according to the rule 'safe'"
        )
    g_units = guess_glucose_units(gvalues)
    gvalues_normed = normalize_glucose(gvalues, g_units)
    #: sort by time
    if (time_ns % 1000 == 0).all():
        order = _nargsort((time_ns // 1000).view("datetime64[us]"))
    else:
        order = _nargsort(time_ns.view("datetime64[ns]"))
    df = pl.DataFrame(
        [
            _time_column("time", time_ns[order]),
            pl.Series("value", gvalues[order]),
            pl.Series("tod", tod[order]),
            pl.Series("t", t[order]),
            pl.Series("G", np.asarray(gvalues_normed, dtype=float)[order]),
        ]
    )
    #: reindex to have consistent sampling (default is 1024 samples, correspond to bytes)
    df = downsample_data(df, N=N, index="time")
    #: interpolate missing data
    df = interp_missing_data(df, index="time")
    #: order by time of day (left as is when already in order)
    tvals = df["t"].to_numpy()
    if not bool((tvals[1:] >= tvals[:-1]).all()):
        df = df[_nargsort(tvals)]
    return df
