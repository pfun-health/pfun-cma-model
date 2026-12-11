import importlib
import logging
import re
import sys
from pathlib import Path
from typing import Annotated, Any, Container, Dict, Generator, Iterable

import numpy as np
import polars as pl
from pydantic import (
    BaseModel,
    ConfigDict,
    computed_field,  # type: ignore
    field_serializer,
)
from scipy.optimize import minimize  # type: ignore
from scipy.optimize._optimize import OptimizeResult  # type: ignore

from pfun_cma_model.engine.cma import CMASleepWakeModel
from pfun_cma_model.engine.data_utils import (
    _binned_mean,
    _float_column,
    _nargsort,
    _ns_to_decimal_hours,
    downsample_data,
    dt_to_decimal_hours,
    format_data,
)
from pfun_cma_model.misc.frames import (
    as_frame,
    hours_to_duration_ns,
    normalized_dict,
    to_json,
)
from pfun_cma_model.misc.types import NumpyArray

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)

root_path = str(Path(__file__).parents[1])
mod_path = str(Path(__file__).parent)
if root_path not in sys.path:
    sys.path.insert(0, root_path)
if mod_path not in sys.path:
    sys.path.insert(0, mod_path)

__all__ = ["CMAFitResult", "fit_model", "estimate_mealtimes"]


#: the column that labels the rows of each table (it was the pandas index),
#: and whether that column is also written out as a column of its own
_ROW_LABELS = {"soln": ("dt", False), "formatted_data": ("t", True)}


def _row_labels(key: str | None, df: pl.DataFrame) -> dict:
    index, keep = _ROW_LABELS.get(key or "", (None, False))
    if index is None or index not in df.columns:
        return {}
    return {"index": index, "keep_index_column": keep}


class CMAFitResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    soln: pl.DataFrame
    formatted_data: pl.DataFrame
    cma: Any
    popt: Annotated[np.ndarray, NumpyArray] | np.ndarray
    pcov: Annotated[np.ndarray, NumpyArray] | np.ndarray
    infodict: Dict
    mesg: str
    ier: int

    def model_dump_json(
        self,
        *,
        indent=None,
        include=None,
        # exclude infodict (@ v0.3.2a1 fails to serialize on nested numpy arrays)
        exclude=["infodict"],
        by_alias=False,
        exclude_unset=False,
        exclude_defaults=False,
        exclude_none=False,
        round_trip=False,
        warnings=True,
    ):
        original_dict = self.__dict__.copy()
        for key, value in self.__dict__.items():
            if isinstance(value, pl.DataFrame):
                self.__dict__[key] = to_json(value, **_row_labels(key, value))
            if isinstance(value, np.ndarray):
                self.__dict__[key] = value.tolist()
            if isinstance(value, CMASleepWakeModel):
                self.__dict__[key] = value.to_dict()  # type: ignore
            elif isinstance(value, (Generator)):
                logging.warning(
                    "Could not convert '%s' (key=%s, type=%s) to JSON (saving as naive string representation).",
                    str(key),
                    str(value),
                    type(value),
                )
                self.__dict__[key] = str(value)
            if isinstance(value, dict):
                for k, v in value.items():
                    if isinstance(v, OptimizeResult):
                        value[k] = v.__repr__()  # handle OptimizeResult
                    if isinstance(v, pl.DataFrame):
                        value[k] = to_json(v)
                    if isinstance(v, np.ndarray):
                        value[k] = v.tolist()
                    if isinstance(v, CMASleepWakeModel):
                        value[k] = v.to_dict()  # type: ignore
                self.__dict__[key] = value
        try:
            output = super().model_dump_json(
                indent=indent,
                include=include,
                exclude=exclude,
                by_alias=by_alias,
                exclude_unset=exclude_unset,
                exclude_defaults=exclude_defaults,
                exclude_none=exclude_none,
                round_trip=round_trip,
                warnings=warnings,
            )
        except Exception as error:
            logging.warning("Failed to dump model json.", exc_info=True)
            for key in self.__dict__:
                value = self.__dict__[key]
                logging.info(key, type(value), type(self.__dict__[key]))
                print(key, type(value), type(self.__dict__[key]))
            raise error
        self.__dict__.update(original_dict)
        return output

    @computed_field
    def popt_named(self) -> Dict:
        if hasattr(self.cma, "bounded_param_keys"):
            bounded_param_keys = self.cma.bounded_param_keys
        else:
            bounded_param_keys = self.cma.get("bounded_param_keys")
        return {k: v for k, v in zip(bounded_param_keys, self.popt, strict=True)}

    @computed_field
    def cond(self) -> float:
        cond = np.linalg.cond(self.pcov)
        return cond

    @computed_field
    def diag(self) -> np.ndarray:
        pcov = self.pcov
        return np.diag(pcov)

    @field_serializer("soln", "formatted_data")
    def serialize_dataframe(self, df: pl.DataFrame | Dict, info) -> dict:
        if isinstance(df, pl.DataFrame):
            return normalized_dict(df, **_row_labels(info.field_name, df))
        return df

    @field_serializer("popt", "pcov", "diag")
    def serialize_numpy_array(
        self, arr: Annotated[np.ndarray, NumpyArray] | np.ndarray | list, *args
    ) -> list:
        if isinstance(arr, np.ndarray):
            return arr.tolist()
        return arr

    @field_serializer("cma")
    def serialize_cma(self, cma: Any, _info):
        if hasattr(cma, "to_dict"):
            return cma.to_dict()
        return cma

    @field_serializer("infodict")
    def serialize_infodict(self, infodict: Dict, _info):
        if isinstance(infodict, OptimizeResult):
            return infodict.__repr__()
        if isinstance(infodict, dict):
            for k, v in infodict.items():
                if isinstance(v, OptimizeResult):
                    infodict[k] = v.__repr__()
        return infodict


_FREQ_UNITS_NS = {
    "d": 86_400_000_000_000,
    "day": 86_400_000_000_000,
    "days": 86_400_000_000_000,
    "h": 3_600_000_000_000,
    "hr": 3_600_000_000_000,
    "hour": 3_600_000_000_000,
    "hours": 3_600_000_000_000,
    "min": 60_000_000_000,
    "minute": 60_000_000_000,
    "minutes": 60_000_000_000,
    "t": 60_000_000_000,
    "s": 1_000_000_000,
    "sec": 1_000_000_000,
    "second": 1_000_000_000,
    "seconds": 1_000_000_000,
    "ms": 1_000_000,
    "us": 1_000,
    "ns": 1,
}


_FREQ_PART = re.compile(r"\s*(\d+(?:\.\d*)?|\.\d+)?\s*([A-Za-z]+)")


def _freq_to_ns(freq: str) -> int:
    """Read a fixed frequency as nanoseconds.

    One part ('2h', '30min', '1.5h') or several added together ('1h30min',
    '1h 30min 15s').
    """
    text = str(freq).strip()
    invalid = (
        f"Invalid frequency: {freq!r}. "
        "Use a fixed duration such as '2h', '30min' or '1h30min'."
    )
    if not text:
        raise ValueError(invalid)
    total, pos = 0.0, 0
    while pos < len(text):
        part = _FREQ_PART.match(text, pos)
        unit = part.group(2) if part else ""
        unit_ns = _FREQ_UNITS_NS.get(unit) or _FREQ_UNITS_NS.get(unit.lower())
        if part is None or unit_ns is None:
            raise ValueError(invalid)
        total += float(part.group(1) or 1) * unit_ns
        pos = part.end()
    ns = int(round(total))
    if ns <= 0:
        raise ValueError(f"Invalid frequency: {freq!r}. It must be longer than zero.")
    return ns


def estimate_mealtimes(
    data, ycol: str = "G", tm_freq: str = "2h", n_meals: int = 4, **kwds
):
    """Estimate meal times (decimal hours) from the largest rises in `ycol`.

    `data` is a polars DataFrame (or anything
    `pfun_cma_model.misc.frames.as_frame` accepts) with the time of day in
    decimal hours in column `t`. If it has a duration column named `dt`
    (as a model solution does), that is used as the time instead.
    """
    if data is None or len(data) == 0:
        raise ValueError("Input data cannot be None or empty.")
    n_meals = int(n_meals)
    df = as_frame(data)
    y = _float_column(df[ycol])
    if "dt" in df.columns and isinstance(df["dt"].dtype, pl.Duration):
        dt = df["dt"].cast(pl.Duration("ns")).cast(pl.Int64)
        has_time = dt.is_not_null().to_numpy()
        dt_ns = dt.fill_null(0).to_numpy().astype(np.int64)[has_time]
    else:
        # ! 'h' to indicate hours
        hours = _float_column(df["t"])
        has_time = ~np.isnan(hours)
        dt_ns = hours_to_duration_ns(hours[has_time])
    #: readings without a time fall in no window, as NaT rows did in pandas' resample
    y = y[has_time]
    if not bool((dt_ns[1:] >= dt_ns[:-1]).all()):
        order = np.argsort(dt_ns, kind="stable")
        y, dt_ns = y[order], dt_ns[order]
    freq = _freq_to_ns(tm_freq)
    #: mean of each `tm_freq` window, counted from the earliest time
    start = int(dt_ns.min())
    nbins = int((int(dt_ns.max()) - start) // freq) + 1
    window_mean = _binned_mean(y, (dt_ns - start) // freq, nbins)
    #: rise from one window to the next, over the span of windows that have one
    rise = np.full(nbins, np.nan)
    rise[1:] = window_mean[1:] - window_mean[:-1]
    valid = np.flatnonzero(rise == rise)
    if len(valid) == 0:
        raise TypeError(
            f"Could not estimate meal times: no two neighbouring '{tm_freq}' "
            f"windows of '{ycol}' both hold data."
        )
    span = np.arange(valid[0], valid[-1] + 1)
    #: windows ordered by their rise (largest last; windows without one go at the end)
    ordered = span[_nargsort(rise[span])]
    hours = _ns_to_decimal_hours(start + ordered * freq)
    _, first_seen = np.unique(hours, return_index=True)
    tM = hours[np.sort(first_seen)][-n_meals:] - 0.05
    tM[tM < 0.0] += 23.9999
    tM[tM > 24.0] -= 23.9999
    tM.sort()
    return tM


class CurveFitNS:
    """Curve fit namespace."""

    LEASTSQ_SUCCESS = [0]
    LEASTSQ_FAILURE = [1, 2, 3, 4]

    def __init__(self, xtol, ftol, maxfev, gtol) -> None:
        self.xtol, self.ftol, self.maxfev, self.gtol = xtol, ftol, maxfev, gtol
        self.errors: dict[int, list[Any]] = {}
        self.get_errors()

    def get_errors(self):
        self.errors = {
            0: ["Optimization terminated successfully.", None],
            1: [
                "Maximum number of function evaluations has been exceeded.",
                ValueError,
            ],
            2: ["Optimization failed to converge.", ValueError],
            3: ["Optimization stopped for unknown reason.", ValueError],
            4: ["Optimization failed due to error.", ValueError],
        }
        return self.errors


def curve_fit(fun, xdata, ydata, p0=None, bounds=None, **kwds):
    """
    Curve fitting using scipy.optimize.minimize.

    Parameters:
        fun: callable
            The function to be fitted.
        xdata: array-like
            The input data for the independent variable.
        ydata: array-like
            The input data for the dependent variable.
        p0: array-like, optional
            Initial guess for the parameters.
        bounds: tuple or list, optional
            Bounds on parameters.
        **kwds: dict
            Additional keyword arguments.

    Returns:
        popt: array-like
            Optimal values for the parameters.
        pcov: 2-D array
            Estimated covariance of popt.
        infodict: dict
            A dictionary containing additional information.
        errmsg: str
            Error message, if any.
        ier: int
            An integer flag indicating the convergence status.

    Raises:
        RuntimeError: If optimal parameters are not found.
    """
    ftol = kwds.get("ftol", 1.49012e-16)
    xtol = kwds.get("xtol", 1.49012e-16)
    maxfev = kwds.get("max_nfev", 150000)
    method = kwds.get("method", "L-BFGS-B")
    cns = CurveFitNS(xtol, ftol, maxfev, 0.0)

    def obj_func(p):
        fvec = np.zeros_like(ydata)
        fun(p, fvec, args=(ydata, None, None, None))
        return np.sum(fvec)

    options = {
        "ftol": ftol,
        "maxfun": maxfev,
        "maxiter": maxfev,
        "disp": kwds.get("verbose", 0) > 0,
    }
    # handle method-specific options (bounded/unbounded)
    bounded_methods = [
        mm.lower()
        for mm in ["L-BFGS-B", "Nelder-Mead", "Powell", "TNC", "trust-constr"]
    ]
    if method.lower() not in bounded_methods:
        options.pop("maxfun", None)
    # Convert bounds to scipy format if needed
    if bounds is not None:
        if isinstance(bounds, dict):
            bounds = [tuple(bounds[k]) for k in sorted(bounds)]
        elif isinstance(bounds, (list, tuple)) and isinstance(
            bounds[0], (list, tuple, np.ndarray)
        ):
            bounds = [tuple(b) for b in bounds]
        else:
            bounds = None

    result = minimize(
        obj_func,
        p0,
        method=method,
        bounds=bounds,
        options=options,
    )

    popt = result.x
    # Estimate covariance matrix if possible
    if result.hess_inv is not None and hasattr(result.hess_inv, "todense"):
        pcov = result.hess_inv.todense()
    elif result.hess_inv is not None and hasattr(result.hess_inv, "__array__"):
        pcov = np.atleast_2d(result.hess_inv)
    else:
        pcov = np.eye(len(popt))

    ier = 0 if result.success else 2
    errmsg, err = cns.errors.get(ier, ["Unknown error", None])
    infodict = {"message": errmsg, "error": err, "ier": ier, "result": result}
    if not result.success:
        raise RuntimeError(f"Optimal parameters not found: {errmsg}\n{result.message}")
    return popt, pcov, infodict, errmsg, ier


def fit_model(
    data: pl.DataFrame | Dict,
    tcol: str = "t",
    ycol: str = "G",
    tM: None | Iterable = None,
    tm_freq: str = "2h",
    curve_fit_kwds: Dict | None = None,
    **kwds,
) -> CMAFitResult:
    """use `curve_fit` to fit the model to data

    Arguments:
    ----------
    - data (polars.DataFrame) : ["t", "ycol"]
        "t"      : 24-hour hour of day
        "<ycol>" : raw egv
    - tcol (str) : name of timestamp index column)
    - ycol (str) : name of output data column
    - tM (optional) : vector of mealtimes (decimal hours).
        If unspecified, mealtimes will be estimated (default).
    """
    if curve_fit_kwds is None:
        curve_fit_kwds = {}

    # N takes precedence if passed explicitly in kwds
    if "N" in kwds and "n" in kwds:
        raise ValueError("Cannot specify both 'N' and 'n' in kwargs.")
    # N timestamps for final result (data is downsampled internally)
    N = kwds.pop("N", kwds.pop("n", 1024))

    # pre-process data to ensure it is in the correct format
    data = format_data(data, N=N)  # reformat columns, downsample as needed

    # configure curve_fit kwargs
    # set maximum number of function evaluations
    max_nfev = data.height * 1000
    default_cf_kwds = {
        "verbose": 0,
        "ftol": 1e-18,
        "xtol": 1e-18,
        "max_nfev": max_nfev,
        "method": "L-BFGS-B",
    }
    default_cf_kwds.update(curve_fit_kwds)
    curve_fit_kwds = dict(default_cf_kwds)

    # ! Important to set xdata after 'format_data' has already been called
    # ! ...to ensure the index is of the correct size
    xdata = _float_column(data[tcol])
    ydata = _float_column(data[ycol])

    if tM is None:
        tM = estimate_mealtimes(data, ycol, tm_freq=tm_freq, **kwds)

    # ensure there is only one value for t (should not be in kwds)
    t_kwds = kwds.pop("t", 0)
    if t_kwds == 0:
        t_kwds = xdata  # use xdata if no other value for t is given
    t = t_kwds
    if t_kwds is not xdata:
        logger.warning(
            "Two values were provided for 't' parameter... Using: '%s'", str(t)
        )
    cma = CMASleepWakeModel(N=t.size, tM=tM, **kwds)
    if curve_fit_kwds.get("verbose"):
        logging.debug("taup0=%f", cma.taup)

    def fun(p, fvec, args=(), cma=cma):
        y, pcov, pmu, Niters = args
        d, taup, taug, B, Cm, toff = p
        cma.update(inplace=True, d=d, taup=taup, taug=taug, B=B, Cm=Cm, toff=toff)
        fvec[:] = np.power(y - cma.g_instant, 2)[:]

    pkeys_include = cma.bounded_param_keys
    p0 = np.array([cma.params[k] for k in pkeys_include])
    if isinstance(p0[cma.bounded_param_keys.index("taug")], Container):
        p0[cma.bounded_param_keys.index("taug")] = 1.0
    bounds = cma.bounds

    popt_internal, pcov, infodict, mesg, ier = curve_fit(
        fun, xdata, ydata, p0=p0, bounds=bounds, **curve_fit_kwds
    )
    popt = popt_internal

    p0_cma = dict(zip(pkeys_include, popt, strict=True))
    cma = cma.update(inplace=False, **p0_cma)

    return CMAFitResult(
        soln=cma.df,
        cma=cma,
        popt=popt,
        pcov=pcov,
        infodict=infodict,
        mesg=mesg,  # type: ignore
        ier=ier,  # type: ignore
        formatted_data=data,  # type: ignore
    )  # type: ignore
