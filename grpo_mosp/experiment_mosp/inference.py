"""Inference runtimes for the MOSP checkpoint comparison."""

from contextlib import contextmanager
import importlib.metadata
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def snapshot(location, revision):
    path = Path(location)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(location, revision=revision))


class CompletionBackend:
    """Use vLLM only for model-specific formatting and masked token sampling."""

    def __init__(self, address, name, family, tokenizer):
        self.address = address
        self.name = name
        self.family = family
        self.tokenizer = tokenizer

    def request(self, path, **payload):
        request = Request(
            self.address + path,
            data=json.dumps(dict(model=self.name, **payload)).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=240) as response:
                return json.load(response)
        except HTTPError as error:
            detail = error.read().decode(errors="replace")
            raise RuntimeError(f"vLLM {path} failed for {self.name}: {detail}") from error

    def apply_chat_template(self, messages, **_options):
        if self.family == "inkling":
            # The empty assistant continuation opens Inkling's direct-text block.
            options = dict(
                messages=[*messages, dict(role="assistant", content="")],
                add_generation_prompt=False,
                continue_final_message=True,
                chat_template_kwargs={"reasoning_effort": "none"},
            )
        else:
            options = dict(
                messages=messages,
                add_generation_prompt=True,
                chat_template_kwargs={"enable_thinking": False},
            )
        return self.request("/tokenize", **options)["tokens"]

    def encode(self, text, *, add_special_tokens):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, tokens, *, skip_special_tokens):
        return self.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)

    def sample_token(self, context, allowed, temperature):
        import torch

        response = self.request(
            "/v1/completions",
            prompt=context,
            allowed_token_ids=allowed,
            max_tokens=1,
            temperature=temperature,
            top_p=1.0,
            add_special_tokens=False,
            ignore_eos=True,
            return_token_ids=True,
            logprobs=1,
            seed=torch.randint(0, 2**31, ()).item(),
        )
        choice, = response["choices"]
        token, = choice["token_ids"]
        logprob, = choice["logprobs"]["token_logprobs"]
        return token, logprob


@contextmanager
def load_policy(name, spec, config, directory):
    from grpo_mosp.eval_baselines import load_frozen, sync

    if spec["backend"] == "unsloth_nf4":
        descriptor = {key: value for key, value in spec.items()
                      if key in {"model", "revision", "snapshot", "loading"}}
        adapter = None
        if "adapter" in spec:
            adapter = snapshot(spec["adapter"], spec.get("adapter_revision"))
            if (adapter / "mosp_backend.json").is_file():
                descriptor["adapter"] = str(adapter)
        policy = load_frozen(descriptor, config)
        if adapter is not None and "adapter" not in descriptor:
            from peft import PeftModel

            from grpo_mosp.model_backends import no_dropout

            policy.model = PeftModel.from_pretrained(policy.model, adapter, is_trainable=False)
            policy.model.requires_grad_(False)
            policy.model.eval()
            no_dropout(policy.model)
        sync(config["device"])
        yield policy, policy.model._mosp_backend_info
        return

    from tokenizers import Tokenizer

    from grpo_mosp.experiment_arc3.duck.vllm_backend import serve_vllm
    from grpo_mosp.policy import ConstrainedPolicy

    checkpoint = snapshot(spec.get("snapshot", spec["model"]), spec.get("revision"))
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    adapter = None
    max_lora_rank = None
    if "adapter" in spec:
        adapter = snapshot(spec["adapter"], spec.get("adapter_revision"))
        adapter_config = json.loads((adapter / "adapter_config.json").read_text())
        rank = max([adapter_config["r"], *adapter_config.get("rank_pattern", {}).values()])
        max_lora_rank = next((value for value in (8, 16, 32, 64, 128, 256, 320, 512) if value >= rank), rank)

    with serve_vllm(
        config["vllm_python"], checkpoint, name, directory / "model_server.log",
        context_limit=config["context_limit"], concurrent_jobs=1, family=spec["family"],
        adapter=adapter, plain_completion=True, max_lora_rank=max_lora_rank,
    ) as address:
        runtime = CompletionBackend(address.removesuffix("/v1"), name, spec["family"], tokenizer)
        policy = ConstrainedPolicy(
            None, runtime, config["context_limit"], config["temperature"],
            history_format=config["history_format"], token_sampler=runtime.sample_token,
        )
        yield policy, dict(
            backend="vllm", snapshot=str(checkpoint), python=config["vllm_python"],
            tokenizers=importlib.metadata.version("tokenizers"), adapter=str(adapter) if adapter else None,
        )
