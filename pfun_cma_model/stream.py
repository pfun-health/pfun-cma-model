"""
Streaming-related functions for the CMA model.
"""

import json
import logging
from io import StringIO
from typing import AsyncGenerator
from polars import DataFrame
from pfun_cma_model.engine.cma import CMASleepWakeModel
from pfun_cma_model.engine.cma_model_params import _BOUNDED_PARAM_KEYS_DEFAULTS
from pfun_cma_model.misc.frames import to_csv, to_json, to_markdown

logger = logging.getLogger(__name__)


def _parameters_table(parameters: dict) -> DataFrame:
    """Lay generated parameters out as a table with one row per parameter."""
    rows = []
    for name, value in parameters.items():
        if isinstance(value, dict):
            rows.append({"Parameter": name, **value})
        elif isinstance(value, (list, tuple)):
            rows.append({"Parameter": name, **{str(i): v for i, v in enumerate(value)}})
        else:
            rows.append({"Parameter": name, "0": value})
    return DataFrame(rows, strict=False)


async def async_generate_parameters(
    description: str, llm_gen_scenario_endpoint: str
) -> str:
    """Asynchronously generate parameters for a scenario description."""
    from httpx import AsyncClient

    logger.debug("Hitting llm generation endpoint: %s", llm_gen_scenario_endpoint)

    try:
        async with AsyncClient(timeout=30) as client:
            async with client.stream(
                method="POST",
                url=llm_gen_scenario_endpoint,
                json={"description": description},
                timeout=30,
            ) as response:
                if response.status_code == 200:
                    response_jdict = await response.json()
                    description_text = response_jdict.get("qualitative_description", "")
                    parameters = response_jdict.get("parameters", None)
                    if parameters is not None:
                        formatted_params_table = to_markdown(
                            _parameters_table(parameters)
                        )
                        formatted_response = (
                            "## Description:\n"
                            f"{description_text}\n\n"
                            "## Generated Parameters:\n"
                            f"{formatted_params_table}\n"
                        )
                        return formatted_response
                    else:
                        return "😞 No parameters generated.\n"
                else:
                    return f"Error: {response.status_code} - {await response.text()}"
    except Exception as e:
        logger.error("Request failed: %s", str(e), exc_info=True)
        return f"Request failed: {e}"


async def read_create_async_generator(fake_file) -> AsyncGenerator[str, None]:
    # Read lines in the fake_file asynchronously
    while True:
        line = fake_file.readline()
        if not line:
            break  # Exit when no more lines are available
        yield line.strip()  # Yield the line, removing any extra whitespace


async def run_at_time_func(
    model: CMASleepWakeModel, t0: float | int, t1: float | int, n: int, **config
) -> str:
    """calculate the glucose signal for the given timeframe"""
    logger.debug(
        "(run_at_time_func) Running model at time: t0=%s, t1=%s, n=%s, config=%s",
        t0,
        t1,
        n,
        config,
    )
    bounded_params = {
        k: v for k, v in config.items() if k in _BOUNDED_PARAM_KEYS_DEFAULTS
    }
    model.update(bounded_params)
    logger.debug("(run_at_time_func) Model parameters updated: %s", model.params)
    logger.debug(f"(run_at_time_func) Generating time vector<{t0}, {t1}, {n}>...")
    t = model.new_tvector(t0, t1, n)
    df: DataFrame = model.calc_Gt(t=t)
    output = to_json(df, index="t")
    return output


async def stream_run_at_time_func(
    model: CMASleepWakeModel, t0: float | int, t1: float | int, n: int, **config
) -> AsyncGenerator[str, None]:
    """calculate the glucose signal for the given timeframe and stream the results."""
    logger.debug(
        "(stream_run_at_time_func) Running model at time: t0=%s, t1=%s, n=%s, config=%s",
        t0,
        t1,
        n,
        config,
    )
    bounded_params = {
        k: v for k, v in config.items() if k in _BOUNDED_PARAM_KEYS_DEFAULTS
    }
    model.update(bounded_params)
    logger.debug("(stream_run_at_time_func) Model parameters updated: %s", model.params)
    logger.debug(
        f"(stream_run_at_time_func) Generating time vector<{t0}, {t1}, {n}>..."
    )
    t = model.new_tvector(t0, t1, n)
    df: DataFrame = model.calc_Gt(t=t)
    txt_buffer = StringIO(to_csv(df, header=False, columns=["t", "Gt"]))
    async for t_Gt_pair in read_create_async_generator(txt_buffer):
        tx, Gty = t_Gt_pair.split(",")
        yield json.dumps({"x": tx, "y": Gty}) + "\n"


async def stream_full_model_run(
    model: CMASleepWakeModel, t0: float | int, t1: float | int, n: int, **config
) -> AsyncGenerator[str, None]:
    """Calculate the full model run (c, m, a) for the given timeframe and stream the results."""
    logger.debug(
        "(stream_full_model_run) Running model at time: t0=%s, t1=%s, n=%s, config=%s",
        t0,
        t1,
        n,
        config,
    )
    bounded_params = {
        k: v for k, v in config.items() if k in _BOUNDED_PARAM_KEYS_DEFAULTS
    }
    model.update(bounded_params)
    logger.debug("(stream_full_model_run) Model parameters updated: %s", model.params)
    logger.debug(f"(stream_full_model_run) Generating time vector<{t0}, {t1}, {n}>...")
    t = model.new_tvector(t0, t1, n)

    # Update time vector on the model
    model.t = t

    # Create a DataFrame with the results we want
    df = DataFrame(
        {
            "t": model.t,
            "c": model.c,
            "m": model.m,
            "a": model.a,
        }
    )

    # We will stream this line by line like the other function
    txt_buffer = StringIO(to_csv(df, header=False, columns=["t", "c", "m", "a"]))
    async for line in read_create_async_generator(txt_buffer):
        parts = line.split(",")
        # Yield a JSON object with all values
        yield (
            json.dumps({"t": parts[0], "c": parts[1], "m": parts[2], "a": parts[3]})
            + "\n"
        )
