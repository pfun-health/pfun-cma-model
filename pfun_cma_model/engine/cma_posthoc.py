import logging
from argparse import Namespace as Namespace_
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from pfun_cma_model.engine.fit import CMAFitResult

logger = logging.getLogger()
logger.setLevel(logging.INFO)


class Namespace(Namespace_):
    """wrapper around argparse.Namespace that implements a simple __getitem__ method.
    Examples:
    ---------
    >>> ns = Namespace(a=1, b=2)
    >>> ns['a']
    1
    >>> ns['b']
    2
    """

    def __getitem__(self, key):
        assert key in self.__dict__, f"key {key} not found in Namespace"
        return self.__dict__[key]


def calc_model_stats(cma):
    """
    Calculates the model statistics based on the given `cma` object.

    Parameters:
        cma (CMASleepwakeModel): The CMASleepwakeModel object containing the data.

    Returns:
        dict: A dictionary containing the calculated model statistics with the following keys:
            - "G_morn" (float): The average value of `g_morning` in the `cma` object.
            - "G_eve" (float): The average value of `g_evening` in the `cma` object.
            - "I_S_morn" (float): The average value of `I_morning` in the `cma` object.
            - "I_S_eve" (float): The average value of `I_evening` in the `cma` object.
    """
    stats = {
        "g_morn": float(np.nanmean(cma.g_morning)),
        "g_eve": float(np.nanmean(cma.g_evening)),
        "i_s_morn": float(np.nanmean(cma.I_morning)),
        "i_s_eve": float(np.nanmean(cma.I_evening)),
    }
    return stats


@dataclass
class ChronometabolicIndex:
    cma_fit_result: CMAFitResult
    _columns: tuple = ("c", "m", "a", "g")

    def __post_init__(self):
        pass

    @classmethod
    def find_peaks_and_troughs(cls, df: pl.DataFrame, inplace=True):
        """
        Find peaks and troughs in a DataFrame.

        Args:
            df (pl.DataFrame): The DataFrame to analyze.
            inplace (bool, optional): Kept for compatibility. polars DataFrames are not modified in place, so the labeled DataFrame is always returned as a new one.

        Returns:
            pl.DataFrame: The DataFrame with peaks and troughs labeled.
        """
        # compute the peaks and troughs for c, m, a, g.
        for column in cls._columns:
            x = pl.col(column)
            data_agg = [
                (f"{column}_peaks", (x > x.shift(1)) & (x > x.shift(-1)), "arg_max"),
                (f"{column}_troughs", (x < x.shift(1)) & (x < x.shift(-1)), "arg_min"),
            ]
            for label, is_local, oper in data_agg:
                # label local peaks and troughs with 1
                labels = df.select(is_local.fill_null(False).cast(pl.Int64))
                labels = labels.to_series().to_numpy().copy()
                global_extreme = getattr(df[column], oper)()
                if global_extreme is not None:
                    labels[global_extreme] = 2  # label global extrema with 2
                df = df.with_columns(pl.Series(label, labels))
        return df

    @classmethod
    def calc_cmi(cls, df: pl.DataFrame):
        pass


@dataclass
class ModelResultStats:
    G_morn: float
    G_eve: float
    I_S_morn: float
    I_S_eve: float
