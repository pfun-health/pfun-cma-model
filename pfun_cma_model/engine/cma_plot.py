import logging
from base64 import b64encode
from dataclasses import dataclass, field
from io import BytesIO
from typing import Annotated, Iterable, Literal, Tuple, Optional
import matplotlib
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

__all__ = ["CMAPlotConfig"]

#: the column the tables are plotted against (it was the pandas index)
X_COLUMN = "t"


def _x_values(df: pl.DataFrame) -> np.ndarray:
    """The values of the `t` column as a NumPy array matplotlib can plot."""
    x = df[X_COLUMN]
    if isinstance(x.dtype, pl.Datetime):
        return x.cast(pl.Datetime("us")).cast(pl.Int64).to_numpy().view("datetime64[us]")
    if isinstance(x.dtype, pl.Duration):
        return x.cast(pl.Duration("ns")).cast(pl.Int64).to_numpy().view("timedelta64[ns]")
    return x.to_numpy()


def _plot_area(ax, df: pl.DataFrame, y, color, label, stacked: bool = True, **kwds):
    """Draw area charts of the `y` column(s) of `df` against its `t` column.

    Draws what `DataFrame.plot.area(y=..., color=..., label=..., ax=ax)` of
    pandas drew: a line and a filled area per column (missing values count
    as 0, and columns are stacked unless `stacked` is False), a legend, the
    x axis labelled `t`, and a y axis starting at 0 when no value is negative.
    """
    columns = [y] if isinstance(y, str) else list(y)
    labels = [label] if isinstance(label, str) else list(label)
    colors = [color] if isinstance(color, (str, tuple)) else list(color)
    x = _x_values(df)
    data = [
        np.nan_to_num(df[c].cast(pl.Float64).to_numpy().astype(float), nan=0.0)
        for c in columns
    ]
    pos_prior = np.zeros(len(x))
    neg_prior = np.zeros(len(x))
    handles = []
    for i, (name, values) in enumerate(zip(labels, data)):
        col_kwds = dict(kwds, color=colors[i % len(colors)])
        y_values = values
        start = np.zeros(len(values))
        if stacked:
            if (values >= 0).all():
                y_values, start = pos_prior + values, pos_prior.copy()
            elif (values <= 0).all():
                y_values, start = neg_prior + values, neg_prior.copy()
            else:
                raise ValueError(
                    "When stacked is True, each column must be either "
                    "all positive or all negative. "
                    f"Column '{name}' contains both positive and negative values"
                )
        lines = ax.plot(x, y_values, **col_kwds)
        xdata, y_values = lines[0].get_data(orig=False)
        handles.append(
            ax.fill_between(xdata, start, y_values, label=str(name), **col_kwds)
        )
        if stacked:
            if (values >= 0).all():
                pos_prior += values
            elif (values <= 0).all():
                neg_prior += values
    legend_handles, legend_labels, title = [], [], ""
    legend = ax.get_legend()
    if legend is not None:
        title = legend.get_title().get_text()
        legend_handles = list(legend.legend_handles)
        legend_labels = [text.get_text() for text in legend.get_texts()]
    ax.legend(
        legend_handles + handles,
        legend_labels + [str(name) for name in labels],
        loc="best",
        title=title,
    )
    ax.grid(matplotlib.rcParams["axes.grid"])
    for tick_label in ax.xaxis.get_majorticklabels() + ax.xaxis.get_minorticklabels():
        tick_label.set_rotation(0)
    ax.set_xlabel(X_COLUMN)
    if len(list(ax.get_shared_y_axes())) == 0:
        if all((values >= 0).all() for values in data):
            ax.set_ylim(0, None)
        elif all((values <= 0).all() for values in data):
            ax.set_ylim(None, 0)
    return ax


@dataclass
class CMAPlotConfig:
    """configuration for plotting the CMA model results"""

    plot_cols: Tuple[str, ...] = field(
        default_factory=lambda: (
            "g_0",
            "g_1",
            "g_2",
            "G",
            "c",
            "m",
            "a",
            "L",
            "I_S",
            "I_E",
            "is_meal",
            "value",
        )
    )
    labels: Annotated[  # type: ignore
        tuple[str],
        tuple[
            Literal["Breakfast"],
            Literal["Lunch"],
            Literal["Dinner"],
            Literal["Glucose"],
            Literal["Cortisol"],
            Literal["Melatonin"],
            Literal["Adiponectin"],
            Literal["Photoperiod (irradiance)"],
            Literal["Insulin (secreted)"],
            Literal["Insulin (effective)"],
            Literal["Meals"],
            Literal["Glucose (Data)"],
        ],
    ] = (
        "Breakfast",
        "Lunch",
        "Dinner",
        "Glucose",
        "Cortisol",
        "Melatonin",
        "Adiponectin",
        "Photoperiod (irradiance)",
        "Insulin (secreted)",
        "Insulin (effective)",
        "Meals",
        "Glucose (Data)",
    )  # type: ignore

    colors: tuple[
        Literal["#ec5ef9"],
        Literal["#bd4bc7"],
        Literal["#8b3793"],
        Literal["purple"],
        Literal["cyan"],
        Literal["darkgrey"],
        Literal["m"],
        Literal["tab:orange"],
        Literal["tab:red"],
        Literal["red"],
        Literal["k"],
        Literal["darkgrey"],
    ] = (
        "#ec5ef9",
        "#bd4bc7",
        "#8b3793",
        "purple",
        "cyan",
        "darkgrey",
        "m",
        "tab:orange",
        "tab:red",
        "red",
        "k",
        "darkgrey",
    )

    subplot_kwds: dict = field(
        default_factory=lambda: {
            "nrows": 2,
            "figsize": (14, 10),
        }
    )

    def __post_init__(self, **subplot_kwds):
        self._axes = None
        pass

    def __call__(self, **subplot_kwds):
        self.fig, self.axes = self.setup_figure_axes(**subplot_kwds)
        return self

    @property
    def axes(self):
        return self._axes

    @axes.setter
    def axes(self, value):
        self._axes = value

    @property
    def axs(self):
        """alias for axes"""
        return self.axes

    @classmethod
    def get_label(cls, col: Iterable[str] | str):
        if not isinstance(col, str):
            return [cls.get_label(c) for c in col]
        index = cls().plot_cols.index(col)
        return cls.labels[index]

    @classmethod
    def get_color(
        cls, col: Iterable[str] | str, rgba=False, as_hex=False, keep_alpha=False
    ):
        if not isinstance(col, str):
            return [cls.get_color(c, rgba=rgba) for c in col]
        try:
            index = cls().plot_cols.index(col)
            c = cls.colors[index]
            c_rgba = colors.to_rgba(c)
            if as_hex is True:
                c = colors.rgb2hex(c_rgba, keep_alpha=keep_alpha)
            elif rgba is True:
                c = c_rgba  # type: ignore
        except (IndexError, ValueError) as excep:
            msg = f"failed to find a plot color for: {col}"
            logging.warning(msg, exc_info=True)
            raise excep.__class__(msg)
        return c

    @classmethod
    def set_global_axis_properties(cls, axs):
        """set universal axis properties (like time of day labels for x-axis)"""
        for ax in axs:
            ax.tick_params(axis="both", which="major", labelsize=14)
            ax.tick_params(axis="both", which="minor", labelsize=12)
            ax.grid(True)
            ax.set_xticks(
                [0, 6, 12, 18, 23], ["Midnight", "6AM", "Noon", "6PM", "11PM"]
            )
            ax.set_xlim([0.01, 23.99])
            ax.set_xlabel("Time (24-hours)")
        return axs

    @classmethod
    def set_global_axis_attributes(cls, axs):
        """alias for set_global_axis_properties..."""
        return cls.set_global_axis_properties(axs)

    @staticmethod
    def setup_input_data(df):
        """setup the input dataframe for plotting (it is plotted against its `t` column)"""
        return df

    @staticmethod
    def setup_solution(soln):
        """setup the solution dataframe for plotting"""
        df = soln.drop("dt") if "dt" in soln.columns else soln
        # ensure the expected column names are present for soln
        if "G" in df.columns:
            df = df.rename({"G": "G_soln"})
        return df

    @staticmethod
    def combine_dataframes(df, soln):
        """combine the input dataframe and solution dataframe for plotting"""
        #: every row of both tables, ordered by `t`. A column found in both
        #: tables keeps its name from `df` and gets a `_soln` suffix from `soln`.
        shared = [c for c in soln.columns if c in df.columns and c != X_COLUMN]
        soln = soln.rename({c: f"{c}_soln" for c in shared})
        #: whole-number times (t = 0, 12, 24) meet the solution's decimal hours:
        #: polars joins only keys of one type, so both become the wider one
        left_type, right_type = df.schema[X_COLUMN], soln.schema[X_COLUMN]
        if left_type != right_type and left_type.is_numeric() and right_type.is_numeric():
            wider = (
                pl.Float64
                if left_type.is_float() or right_type.is_float()
                else pl.Int64
            )
            df = df.with_columns(pl.col(X_COLUMN).cast(wider))
            soln = soln.with_columns(pl.col(X_COLUMN).cast(wider))
        df = (
            df.with_row_index("__left")
            .join(
                soln.with_row_index("__right"), on=X_COLUMN, how="full", coalesce=True
            )
            .sort([X_COLUMN, "__left", "__right"])
            .drop("__left", "__right")
        )
        return df

    @staticmethod
    def prune_plot_cols(df, plot_cols: Optional[list[str]] = None):
        # prune plot_cols to specified (and available)
        # return all columns if no plot_cols are specified
        if plot_cols is None:
            return [c for c in df.columns if c != X_COLUMN]
        plot_cols = [c for c in plot_cols if c in df.columns]
        return plot_cols

    @classmethod
    def setup_figure_axes(cls, plot_cols=None, **subplot_kwds):
        if plot_cols is None:
            plot_cols = cls().plot_cols
        #: drop is_meal from plot cols... (it's bool afterall)
        plot_cols = list(plot_cols)
        if "is_meal" in plot_cols:
            ismeal_ix = plot_cols.index("is_meal")
            plot_cols.pop(ismeal_ix)
        # prepare subplots configuration
        subplot_kwds_defaults = {
            "nrows": 2,
            "figsize": (14, 10),
        }
        # ! override provided value for nrows
        if "nrows" in subplot_kwds:
            subplot_kwds["nrows"] = subplot_kwds_defaults["nrows"]
            logging.debug(
                "Provided value for nrows was overwritten. "
                "See options for 'separate2subplots'."
            )
        # include other defaults if not provided:
        for k in subplot_kwds_defaults:  # type: ignore
            if k not in subplot_kwds:
                subplot_kwds[k] = subplot_kwds_defaults[k]
        #: Instantiate the figure and subplots (axes)
        fig, axs = plt.subplots(**subplot_kwds)
        return fig, axs

    def plot(self, df, plot_cols=None, separate2subplots=False):
        """plot the given data"""
        #: plot meal times, meal sizes
        if self.axs is None:
            self.fig, self.axes = self.setup_figure_axes(**self.subplot_kwds)
        self.axes = self.plot_meals(df, self.axs)
        #: determine the secondary plot type
        secondary_plot_funcs = {
            True: self.plot_separate_subplots,
            False: self.plot_unified,
        }
        secondary_plot_func = secondary_plot_funcs[separate2subplots]
        #: plot the other traces
        self.axes = secondary_plot_func(df, plot_cols, self.axes)
        return self.fig, self.axs

    def format_save_figure(
        self,
        output_fpath: str,
        as_blob: bool = False,
        format: Literal["png", "svg"] = "png",
    ):
        """format, then save the figure (as a blob for the web, or as a file)"""
        matplotlib.use(str(format))
        #: set global properties for all axes...
        axs = cls.set_global_axis_properties(axs)
        #: return the figure and axes (not to be a blob)
        if as_blob is False:
            fig.savefig(output_fpath, format=format)
            return fig, axs
        #: otherwise, save it as a blob for the web
        return cls.save_figure_as_blob(fig, format=format)

    @classmethod
    def plot_meals(cls, df, axs, glucose_column: Literal["G", "G_soln"] = "G"):
        """plot meal times, meal sizes."""
        if glucose_column not in df.columns:
            gcol_alt = [
                gcol
                for gcol in df.columns
                if gcol in ("G", "G_soln") and gcol != glucose_column
            ][0]
            logging.warning(
                "Given glucose column name '%s' was not found in df.columns. Trying '%s' instead...",
                glucose_column,
                gcol_alt,
            )
            glucose_column = gcol_alt
        ax = axs[0]
        ax = _plot_area(
            ax, df, y=glucose_column, color="k", label="Estimated Meal Size"
        )
        if 'is_meal' in df.columns:
            # Plot specific mealtime estimates (if included)
            is_meal = df["is_meal"].cast(pl.Float64).fill_null(0.0) > 0
            ax.vlines(
                x=_x_values(df.filter(is_meal)),
                ymin=ax.get_ylim()[0],
                ymax=df["G_soln"].max(),
                color="r",
                lw=3,
                linestyle="--",
                label="estimated mealtimes",
            )
        ax.legend()
        return axs

    @classmethod
    def plot_unified(cls, df, plot_cols, axs):
        """plot the other traces as a single area chart."""
        _plot_area(
            axs[1],
            df,
            y=plot_cols,
            color=cls.get_color(plot_cols),
            alpha=0.2,
            label=cls.get_label(plot_cols),
            stacked=False,
        )
        return axs

    @classmethod
    def plot_separate_subplots(cls, df, plot_cols, axs):
        """plot the other traces in separate subplots."""
        for pcol, axi in zip(plot_cols, axs[1:]):
            axi.fill_between(
                x=_x_values(df),
                y1=df[pcol].min(),
                y2=df[pcol].to_numpy(),
                color=cls.get_color(pcol),
                alpha=0.2,
                label=cls.get_label(pcol),
                title=cls.get_label(pcol),
            )
            axi.legend()
        return axs

    @classmethod
    def save_figure_as_blob(cls, fig, format: Literal["png", "svg"] = "png"):
        """save the figure as a blob for the web."""
        bio = BytesIO()
        fig.savefig(bio, format=format)
        bio.seek(0)
        bytes_value = bio.getvalue()
        img_src = f"data:image/{format};base64,"
        img_src = img_src + b64encode(bytes_value).decode("utf-8")
        plt.close()
        return img_src

    @property
    def blob(self):
        """return the figure as a blob for the web."""
        return self.save_figure_as_blob(self.fig)


class CMAPlotDataConfig(CMAPlotConfig):
    """configuration for plotting the input data"""

    def plot(self, df, plot_cols=None, separate2subplots=False):
        """plot the given data"""
        df = self.setup_input_data(df)
        plot_cols = self.prune_plot_cols(df, plot_cols)
        self.fig, self.axes = super().plot(df, plot_cols, separate2subplots)
        return self.fig, self.axs


class CMAPlotSolnConfig(CMAPlotConfig):
    """configuration for plotting the model solution"""

    def plot(self, df, plot_cols=None, separate2subplots=False):
        """plot the model solution."""
        soln = self.setup_solution(df)
        plot_cols = self.prune_plot_cols(df, plot_cols)
        self.fig, self.axes = super().plot(df, plot_cols, separate2subplots)
        return self.fig, self.axes


class CMAPlotCombinedConfig(CMAPlotConfig):
    """configuration for plotting the combined data"""

    def plot_combined(self, df, soln, plot_cols=None, separate2subplots=False):
        """plot the combined data+solution."""
        df = self.setup_input_data(df)
        soln = self.setup_solution(soln)
        df_combined = self.combine_dataframes(df, soln)
        plot_cols = self.prune_plot_cols(df, plot_cols)
        self.fig, self.axes = super().plot(df_combined, plot_cols, separate2subplots)
