import torch
from typing import Union, List
from transformers import AutoTokenizer
import re
import numpy as np
import requests
import tenacity as tn

def _value_inference_fastchat(
    model_name: str,
    input_str: Union[List[str], str],
    controller_addr="http://0.0.0.0:28777",
):
    @tn.retry(
        retry=tn.retry_if_exception_type(Exception),
        wait=tn.wait_fixed(30),
        stop=tn.stop_never,
        reraise=True,
    )
    def get_worker_address():
        ret = requests.post(
            controller_addr + "/get_worker_address", json={"model": model_name}
        )
        ret.raise_for_status()
        worker_addr = ret.json()["address"]
        if not worker_addr:
            raise ValueError("Value Model name {} does not exist.".format(model_name))
        return worker_addr

    worker_addr = get_worker_address()
    if not worker_addr:
        raise ValueError("Value Model name {} does not exist.".format(model_name))

    headers = {"User-Agent": "FastChat Client"}
    gen_params = {"input_str": input_str}
    @tn.retry(
        retry=tn.retry_if_exception_type(Exception),
        wait=tn.wait_exponential(multiplier=1, min=4, max=16),
        stop=tn.stop_never,
        reraise=True,
    )
    def post_request():
        response = requests.post(
            worker_addr + "/worker_value_inference",
            headers=headers,
            json=gen_params,
            stream=True,
        )
        response.raise_for_status()
        return response.json()

    results = post_request()
    value = results["value"]
    return value
