from typing import List, Optional
import requests
from dataclasses import dataclass
import tenacity as tn


@dataclass
class ConcatedLMGenResult:
    text: List[str]
    prompt_tokens: List[int]
    num_tokens: List[int]
    cumulative_logprob: List[float]
    logp_avg_by_len: List[float]
    finish_reason: List[str]

    # post init compute number of completion_tokens
    def __post_init__(self):
        self.completion_tokens = sum(self.num_tokens)


def _generate_fastchat(
    query_str,
    model_name,
    n,
    temperature,
    top_p,
    top_k,
    max_new_tokens,
    stop_token_ids,
    stop_str,
    include_stop_str_in_output,
    controller_addr,
) -> ConcatedLMGenResult:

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
            raise ValueError("Language Model name {} does not exist.".format(model_name))
        return worker_addr

    worker_addr = get_worker_address()

    if not worker_addr:
        raise ValueError("Language Model name {} does not exist.".format(model_name))

    headers = {"User-Agent": "FastChat Client"}
    gen_params = {
        "model": model_name,
        "prompt": query_str,
        "temperature": temperature,
        "n": n,
        "top_p": top_p,
        "top_k": top_k,
        "stop_token_ids": stop_token_ids,
        "max_new_tokens": max_new_tokens,
        "stop": stop_str,
        "echo": False,
        "include_stop_str_in_output": include_stop_str_in_output,
    }
    @tn.retry(
        retry=tn.retry_if_exception_type(Exception),
        wait=tn.wait_exponential(multiplier=1, min=4, max=16),
        stop=tn.stop_never,
        reraise=True,
    )
    def post_request():
        response = requests.post(
            worker_addr + "/worker_generate",
            headers=headers,
            json=gen_params,
            stream=True,
        )
        response.raise_for_status()
        return response.json()

    results = post_request()
    output_token_lens = results["output_token_len"]
    cum_logps = results["cumulative_logprob"]
    avg_len_logps = [
        clp / max(1, otl) for clp, otl in zip(cum_logps, output_token_lens)
    ]
    # return results["text"], avg_len_logps
    return ConcatedLMGenResult(
        text=results["text"],
        prompt_tokens=results["usage"]["prompt_tokens"],
        num_tokens=results["output_token_len"],
        cumulative_logprob=cum_logps,
        logp_avg_by_len=avg_len_logps,
        finish_reason=results["finish_reason"],
    )
