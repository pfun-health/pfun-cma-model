# coding: utf-8
from pfun_cma_model.misc.pathdefs import PFunDataPaths
import polars as pl


def main():
    dpath = PFunDataPaths().brist1d_data_fpath

    df = pl.read_parquet(dpath)
    print(df.head())

    df_subj = df.filter(pl.col("p_num") == "p01")
    print(df_subj.head())

    # blood glucose (get columns)
    # bg_cols = [c for c in df_subj.columns if "bg" in c]
    bg_cols = ["bg+1:00", ]
    
    df_subj_bg = df_subj.select(
        ["time", ] + bg_cols
    )
    # keep only the columns without missing values
    df_subj_bg = df_subj_bg.select(
        [c for c in df_subj_bg.columns if df_subj_bg[c].null_count() == 0]
    )
    df_subj_bg = df_subj_bg.with_columns(
        displayTime=pl.col("time"), systemTime=pl.col("time")
    )

    print("\n\n", df_subj_bg)

    df_subj_bg.write_parquet(
        "packages/pfun_common/pfun_common/data/kaggle_brisbane.parquet"
    )
    
    return df_subj_bg


if __name__ == '__main__':
    df_subj_bg = main()
