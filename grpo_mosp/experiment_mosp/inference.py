"""Inference runtimes for the MOSP checkpoint comparison."""

from contextlib import contextmanager
import importlib.metadata
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


EFFORTS = ("none", "low", "medium", "high", "xhigh")


def supported_efforts(spec):
    """Resolve the native efforts before spending inference on a condition."""
    declared = spec.get("reasoning_efforts")
    if declared is not None:
        if not isinstance(declared, list) or any(value not in EFFORTS for value in declared):
            raise ValueError("Checkpoint reasoning_efforts must be a list of supported effort names")
        return {"none", *declared}
    if spec["family"] == "inkling" or spec["backend"] == "unsloth_nf4":
        return set(EFFORTS)
    template = Path(spec.get("snapshot", spec["model"])) / "chat_template.jinja"
    if template.is_file():
        source = template.read_text()
        if all(marker in source for marker in ("enable_thinking", "reasoning_effort", "</think>")):
            return {"none", *(effort for effort in EFFORTS
                              if f"'{effort}'" in source or f'"{effort}"' in source)}
    return {"none"}


def reasoning_tokens(generate, suffix, stop_id, context, budget):
    from grpo_mosp.eval_baselines import EvaluationLimit

    room = budget - len(suffix)
    if room < 1:
        raise EvaluationLimit("token_limit")
    tokens = generate(context, room, stop_id)
    if len(tokens) > room:
        raise RuntimeError("Reasoning backend exceeded its token budget")
    if tokens and tokens[-1] == stop_id:
        tokens = tokens[:-1]
    return [*tokens, *suffix]


def snapshot(location, revision):
    path = Path(location)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(location, revision=revision))


class CompletionBackend:
    """Use vLLM only for model-specific formatting and masked token sampling."""

    def __init__(self, address, name, family, tokenizer, effort="none"):
        self.address = address
        self.name = name
        self.family = family
        self.tokenizer = tokenizer
        self.effort = effort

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
        thinking = self.effort != "none"
        if self.family == "inkling":
            options = dict(
                messages=messages if thinking else [*messages, dict(role="assistant", content="")],
                add_generation_prompt=False,
                continue_final_message=not thinking,
                chat_template_kwargs={"reasoning_effort": self.effort},
            )
            tokens = self.request("/tokenize", **options)["tokens"]
            if thinking:
                tokens.extend(self.encode("<|message_model|><|content_thinking|>", add_special_tokens=False))
            return tokens
        return self.request(
            "/tokenize", messages=messages, add_generation_prompt=True,
            chat_template_kwargs={"enable_thinking": thinking, "reasoning_effort": self.effort,
                                  "preserve_thinking": False},
        )["tokens"]

    def make_reasoner(self, temperature):
        if self.family == "inkling":
            suffix_text = "<|end_message|><|message_model|><|content_text|>"
            stop_text = "<|end_message|>"
        else:
            suffix_text = "</think>\n\n"
            stop_text = "</think>"
        suffix = self.encode(suffix_text, add_special_tokens=False)
        stop_id, = self.encode(stop_text, add_special_tokens=False)

        def generate(context, budget, stop):
            import torch

            response = self.request(
                "/v1/completions", prompt=context, max_tokens=budget, stop_token_ids=[stop],
                temperature=temperature, top_p=1.0, add_special_tokens=False, ignore_eos=True,
                return_token_ids=True, seed=torch.randint(0, 2**31, ()).item(),
            )
            choice, = response["choices"]
            return choice["token_ids"]

        return lambda context, budget: reasoning_tokens(generate, suffix, stop_id, context, budget)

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


def local_qwen_reasoner(policy):
    stop_id, = policy.tokenizer.encode("</think>", add_special_tokens=False)
    suffix = policy.tokenizer.encode("</think>\n\n", add_special_tokens=False)

    def generate(context, budget, stop):
        import torch

        tokens = torch.tensor([context], device=policy.device)
        result = policy.model.generate(
            input_ids=tokens, attention_mask=torch.ones_like(tokens), max_length=len(context) + budget,
            do_sample=True, temperature=policy.temperature, top_p=1.0, top_k=0,
            eos_token_id=stop, pad_token_id=policy.tokenizer.pad_token_id or stop, use_cache=True,
        )
        return result[0, len(context):].tolist()

    return lambda context, budget: reasoning_tokens(generate, suffix, stop_id, context, budget)


@contextmanager
def load_policy(name, spec, config, directory):
    from grpo_mosp.eval_baselines import load_frozen, sync

    effort = spec.get("reasoning_effort", "none")
    thinking = effort != "none"
    reasoning_metadata = dict(reasoning_effort=effort, enable_thinking=thinking)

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
        if thinking:
            policy.enable_thinking = True
            policy.reasoning_effort = "xhigh" if effort == "high" else effort
            reasoning_metadata["effective_reasoning_effort"] = policy.reasoning_effort
            policy.reasoner = local_qwen_reasoner(policy)
        sync(config["device"])
        yield policy, dict(policy.model._mosp_backend_info, **reasoning_metadata)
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
        runtime = CompletionBackend(address.removesuffix("/v1"), name, spec["family"], tokenizer, effort=effort)
        policy = ConstrainedPolicy(
            None, runtime, config["context_limit"], config["temperature"],
            history_format=config["history_format"], token_sampler=runtime.sample_token,
        )
        if thinking:
            policy.reasoner = runtime.make_reasoner(config["temperature"])
        yield policy, dict(
            backend="vllm", **reasoning_metadata, snapshot=str(checkpoint), python=config["vllm_python"],
            tokenizers=importlib.metadata.version("tokenizers"), adapter=str(adapter) if adapter else None,
        )
