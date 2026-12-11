import logging
from typing import Any

import duckdb
import polars as pl
from polars import DataFrame


def _is_empty_struct(fields: Any) -> bool:
    """A struct made from an empty dict: no fields, or (older polars) one unnamed null field."""
    fields = list(fields)
    if not fields:
        return True
    if len(fields) != 1 or fields[0].name != "":
        return False
    kind = getattr(fields[0], "dtype", None)  # polars field; an Arrow field has `type`
    return kind == pl.Null if kind is not None else str(fields[0].type) == "null"


def _has_empty_struct(dtype: Any) -> bool:
    """True for a struct type without fields, alone or inside a struct or list."""
    if isinstance(dtype, pl.Struct):
        return _is_empty_struct(dtype.fields) or any(
            _has_empty_struct(f.dtype) for f in dtype.fields
        )
    if isinstance(dtype, (pl.List, pl.Array)):
        return _has_empty_struct(dtype.inner)
    return False


def _map_type(arrow_type: Any) -> Any:
    """The Arrow type with every struct that has no fields replaced by an int-to-int map."""
    import pyarrow as pa

    if pa.types.is_struct(arrow_type):
        if _is_empty_struct(arrow_type):
            return pa.map_(pa.int32(), pa.int32())
        return pa.struct([(f.name, _map_type(f.type)) for f in arrow_type])
    if pa.types.is_large_list(arrow_type):
        return pa.large_list(_map_type(arrow_type.value_type))
    if pa.types.is_fixed_size_list(arrow_type):
        return pa.list_(_map_type(arrow_type.value_type), arrow_type.list_size)
    if pa.types.is_list(arrow_type):
        return pa.list_(_map_type(arrow_type.value_type))
    return arrow_type


def _map_values(value: Any, arrow_type: Any) -> Any:
    """A Python value laid out for :func:`_map_type`'s type (an empty dict becomes an empty map)."""
    import pyarrow as pa

    if value is None:
        return None
    if pa.types.is_struct(arrow_type):
        if _is_empty_struct(arrow_type):
            return []
        return {f.name: _map_values(value.get(f.name), f.type) for f in arrow_type}
    if (
        pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
    ):
        return [_map_values(v, arrow_type.value_type) for v in value]
    return value


def _duckdb_table(df_result: Any) -> Any:
    """Hand DuckDB a table it can read.

    DuckDB cannot read a struct column without fields, which is what polars
    makes of an empty dict (a scenario saved with ``recommendations={}``).
    pandas stored an empty dict as an empty ``MAP(INTEGER, INTEGER)``; those
    columns are passed to DuckDB as that same type. Any other table is
    returned as it is.
    """
    if not isinstance(df_result, pl.DataFrame) or not any(
        _has_empty_struct(dtype) for dtype in df_result.dtypes
    ):
        return df_result
    import pyarrow as pa

    table = df_result.to_arrow()
    columns = []
    for field, column in zip(table.schema, table.columns):
        new_type = _map_type(field.type)
        if new_type != field.type:
            cells = [_map_values(v, field.type) for v in column.to_pylist()]
            column = pa.chunked_array([pa.array(cells, type=new_type)])
        columns.append(column)
    return pa.table(columns, names=table.schema.names)


def save2duckdb(
    df_result: DataFrame, db_path: str = "results/duckdb.db", table_id: str = "cma_recs"
):
    """
    Save the contents of 'df_result' to the specified duckdb database 'db_path',
    creating 'table_id' if it doesn't already exist.
    """

    df_result = _duckdb_table(df_result)  # read by name in the SQL below
    with duckdb.connect(database=db_path) as connection:
        # create the table if it doesn't yet exist
        connection.sql(
            f"CREATE TABLE IF NOT EXISTS {table_id} AS SELECT * FROM df_result"
        )
        # update the table otherwise
        connection.sql(f"INSERT INTO {table_id} SELECT * FROM df_result")
        connection.commit()

    logging.debug(
        "...saved df_result to table '%s', located in database '%s'", table_id, db_path
    )


def query_duckdb(query: str, db_path: str = "results/duckdb.db") -> DataFrame:
    """
    Execute the provided SQL query against the specified duckdb database and return the results as a DataFrame.
    """
    with duckdb.connect(database=db_path) as connection:
        result_df = connection.sql(query).pl()
    logging.debug("Executed query against database '%s': %s", db_path, query)
    return result_df
