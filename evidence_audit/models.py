"""Models, prompts, answer formats and scoring.

* Prompt templates and answer formats of the checkpoints we audit and train (Time-R1, VideoChat-R1, TimeLens).
* Answer parsers. Three variants exist because each measurement was made with its own parser; each is kept
  exactly so that numbers reproduce:
    ``parse_answer``            likelihood audit, IoU-GRPO evaluation on TimeLens-Bench ("a to b", "a, b", "a - b")
    ``parse_answer_accuracy``   accuracy on Charades-STA ("a to b", "a, b"; falls back to ``parse_window``)
    ``parse_answer_generation`` readouts on generated answers ("a to b", "a, b")
* Loading the five bases and the released adapters, with the transformers 4.51 / 5 module-name check.
* Video inputs for both transformers stacks, teacher-forced answer log-likelihood, greedy generation and the
  IoU-GRPO rollout helpers.
"""
from __future__ import annotations

import os
import re

import numpy as np

# ============================================================================ bases
BASES = {
    "qwen2.5-vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "timezero-7b": "wwwyyy/TimeZero-Charades-7B",
    "time-r1-7b": "Boshenxx/Time-R1-7B",
    "videochat-r1-7b": "OpenGVLab/VideoChat-R1_7B",
    "timelens-8b": "TencentARC/TimeLens-8B",
}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# ============================================================================ prompts and answers
PROMPTS = {
    "timer1_default": 'To accurately pinpoint the event "{}" in the video, determine the precise time period of the event.\n\nProvide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: "12.54 to 17.83".',
    "timelens": 'Please find the visual event described by the sentence \'{}\', determining its starting and ending times. The format should be: \'The event happens in <start time> - <end time> seconds\'.',
    "vchat": 'To accurately pinpoint the event "{}" in the video, determine the precise time period of the event. Provide the start and end times (in seconds, precise to two decimal places) in the format of [(s1, e1), (s2, e2), ...] within the <answer> </answer> tags. For example: <answer>[(12.54, 17.83)]</answer>',
    "timer1_r1": 'To accurately pinpoint the event "{}" in the video, determine the precise time period of the event.\n\nOutput your thought process within the <think> </think> tags, including analysis with either specific time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.\n\nThen, provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: "12.54 to 17.83".',
    "timer1_nocot": 'To accurately pinpoint the event "{}" in the video, determine the precise time period of the event.\n\nOutput your thought process within the <think> </think> tags, including analysis with either specific time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.\n\nThen, provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: "12.54 to 17.83".\n<think>\n</think>',
    "tz_official": 'To accurately pinpoint the event "{}" in the video, determine the precise time period of the event.\n\nOutput your thought process within the <think> </think> tags, including analysis with either specific timestamps (xx.xx) or time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.\n\nThen, provide the start and end times (in seconds, precise to two decimal places) in the format "start time to end time" within the <answer> </answer> tags. For example: "12.54 to 17.83".',
}
SCORING_PROMPTS = ("timer1_default", "timelens", "vchat")   # templates used for scoring and training
ANSWER_STYLES = ("timer1", "vchat", "timelens")


def answer_text(gs: float, ge: float, style: str) -> str:
    """The annotated interval written in a template's answer format (the scored and trained target)."""
    if style == "timelens":
        return f"The event happens in {gs:.1f} - {ge:.1f} seconds."
    if style == "vchat":
        return f"<answer>[({gs:.2f}, {ge:.2f})]</answer>"
    return f"<answer> {gs:.2f} to {ge:.2f} </answer>"


def default_max_new_tokens(prompt_style: str) -> int:
    """Generation length of the accuracy evaluation per template."""
    return 2048 if prompt_style == "tz_official" else (1024 if prompt_style == "timer1_r1" else 128)


# ============================================================================ parsers and IoU
_NUM = re.compile(r"[-+]?\d*\.?\d+")


def _clip(s, e, dur):
    if e < s:
        s, e = e, s
    if dur > 0:
        s, e = max(0.0, min(s, dur)), max(0.0, min(e, dur))
    return (s, e)


def parse_window(text, dur):
    """"start .. end" pair inside <answer>, else the first two numbers."""
    answer = re.search(r"<answer>(.*?)</answer>", text, re.I | re.S)
    target = answer.group(1) if answer else text
    m = re.search(r"start\s*[=:]?\s*([-+]?\d*\.?\d+).*?end\s*[=:]?\s*([-+]?\d*\.?\d+)", target, re.I | re.S)
    if m:
        s, e = float(m.group(1)), float(m.group(2))
    else:
        nums = _NUM.findall(target)
        if len(nums) < 2:
            return None
        s, e = float(nums[0]), float(nums[1])
    return _clip(s, e, dur)


def _parse_pair(text, dur, sep):
    m = re.search(r"<answer>(.*?)</answer>", text, re.I | re.S)
    tgt = m.group(1) if m else text
    m2 = re.search(r"([-+]?\d*\.?\d+)\s*(?:" + sep + r")\s*([-+]?\d*\.?\d+)", tgt, re.I)
    if not m2:
        nums = _NUM.findall(tgt)
        if len(nums) < 2:
            return None
        s, e = float(nums[0]), float(nums[1])
    else:
        s, e = float(m2.group(1)), float(m2.group(2))
    return _clip(s, e, dur)


def parse_answer(text, dur):
    """Likelihood audit and TimeLens-Bench evaluation: "a to b", "a and b", "a, b" or "a - b"."""
    return _parse_pair(text, dur, "to|and|,|-")


def parse_answer_generation(text, dur):
    """Readouts on generated answers: "a to b", "a and b" or "a, b"."""
    return _parse_pair(text, dur, "to|and|,")


def parse_answer_accuracy(text, dur):
    """Charades-STA accuracy and the IoU-GRPO reward: "a to b", "a and b", "a, b", else ``parse_window``."""
    m = re.search(r"<answer>(.*?)</answer>", text, re.I | re.S); tgt = m.group(1) if m else text
    m2 = re.search(r"([-+]?\d*\.?\d+)\s*(?:to|and|,)\s*([-+]?\d*\.?\d+)", tgt, re.I)
    if m2:
        s, e = float(m2.group(1)), float(m2.group(2))
    else:
        return parse_window(text, dur)
    return _clip(s, e, dur)


def interval_iou(a, b):
    """Temporal IoU with union = max(ends) - min(starts)."""
    s1, e1 = a; s2, e2 = b
    inter = max(0.0, min(e1, e2) - max(s1, s2)); uni = max(e1, e2) - min(s1, s2)
    return inter / uni if uni > 0 else 0.0


# ============================================================================ loading
def from_pretrained_bf16(cls, path, **kw):
    """transformers 5 takes dtype=, transformers 4.51 takes torch_dtype=."""
    import torch
    try:
        return cls.from_pretrained(path, dtype=torch.bfloat16, **kw)
    except TypeError as e:
        if "dtype" not in str(e):
            raise
        return cls.from_pretrained(path, torch_dtype=torch.bfloat16, **kw)


def transformers_major() -> int:
    import transformers
    return int(str(transformers.__version__).split(".")[0])


def adapter_file(adapter, subfolder=None):
    local = os.path.join(adapter, subfolder or "", "adapter_model.safetensors")
    if os.path.isfile(local):
        return local
    from huggingface_hub import hf_hub_download
    return hf_hub_download(adapter, "adapter_model.safetensors", subfolder=subfolder or None)


def adapter_key_tree(keys) -> str:
    """"tf5" (language_model.* module names), "tf4" (transformers 4.51 names) or "unknown"."""
    if any(k.startswith("base_model.model.model.language_model.") for k in keys):
        return "tf5"
    if any(k.startswith("base_model.model.model.layers.") for k in keys):
        return "tf4"
    return "unknown"


def check_adapter_keys(adapter, subfolder=None) -> dict:
    """Static check that an adapter's module names match the installed transformers. A mismatch loads without
    an error but leaves every LoRA weight unused, so it raises here."""
    import transformers
    from safetensors.torch import load_file
    f = adapter_file(adapter, subfolder)
    ref = load_file(f)
    tree = adapter_key_tree(ref)
    want = "tf5" if transformers_major() >= 5 else "tf4"
    vis_b = [k for k in ref if ".visual." in k and "lora_B" in k]
    out = {"file": f, "tensors": len(ref), "key_tree": tree, "transformers": transformers.__version__,
           "vision_lora_B": len(vis_b), "vision_lora_B_all_zero": sum(1 for k in vis_b if not ref[k].any())}
    if tree != "unknown" and tree != want:
        raise RuntimeError(f"a {tree} adapter under transformers {transformers.__version__} loads as a no-op; "
                           "use the other transformers version, the transformers-v5 subfolder, or convert_adapter_keys()")
    return out


def _remap_tf5(k):
    if k.startswith("base_model.model.visual."):
        return "base_model.model.model.visual." + k[len("base_model.model.visual."):]
    if k.startswith("base_model.model.model.layers."):
        return "base_model.model.model.language_model.layers." + k[len("base_model.model.model.layers."):]
    return k


def convert_adapter_keys(src, dst) -> int:
    """Rename a transformers 4.51 Qwen2.5-VL adapter to the transformers 5 module tree. Returns keys changed."""
    import hashlib
    import json
    import shutil
    from safetensors.torch import load_file, save_file
    sd = load_file(os.path.join(src, "adapter_model.safetensors"))
    new = {_remap_tf5(k): v for k, v in sd.items()}
    n_changed = sum(1 for k in sd if _remap_tf5(k) != k)
    assert len(new) == len(sd), "remap is not injective"
    if n_changed == 0:
        return 0
    os.makedirs(dst, exist_ok=True)
    save_file(new, os.path.join(dst, "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = os.path.join(src, "adapter_config.json")
    if os.path.isfile(cfg):
        shutil.copy(cfg, os.path.join(dst, "adapter_config.json"))
    sha = hashlib.sha256(open(os.path.join(src, "adapter_model.safetensors"), "rb").read()).hexdigest()[:16]
    json.dump({"source": os.path.abspath(src), "source_sha16": sha, "keys_changed": n_changed},
              open(os.path.join(dst, "CONVERTED_FROM.json"), "w"), indent=1)
    return n_changed


def load_model(model, adapter=None, *, subfolder=None, device_map=None, attn_implementation=None,
               check_keys=True, trust_remote_code=False):
    """Processor and model in bf16, optionally with a LoRA adapter, in eval mode. ``check_keys`` refuses an
    adapter saved under the other transformers major version (it would load as a no-op)."""
    from transformers import AutoModelForImageTextToText, AutoProcessor
    tr = {"trust_remote_code": True} if trust_remote_code else {}
    proc = AutoProcessor.from_pretrained(model, **tr)
    kw = {"device_map": device_map if device_map is not None else {"": 0}, **tr}
    if attn_implementation:
        kw["attn_implementation"] = attn_implementation
    m = from_pretrained_bf16(AutoModelForImageTextToText, model, **kw)
    if adapter:
        if check_keys:
            check_adapter_keys(adapter, subfolder)
        from peft import PeftModel
        akw = {"subfolder": subfolder} if subfolder else {}
        m = PeftModel.from_pretrained(m, adapter, **akw)
    m.eval()
    return proc, m


def load_base_model(model, *, device_map, max_memory=None, attn_implementation=None):
    """Processor and bf16 base model for training (the Qwen2.5-VL class is the fallback for older configs)."""
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(model)
    kw = {"device_map": device_map, "max_memory": max_memory}
    if attn_implementation:
        kw["attn_implementation"] = attn_implementation
    try:
        m = from_pretrained_bf16(AutoModelForImageTextToText, model, **kw)
    except Exception as exc:
        from transformers import Qwen2_5_VLForConditionalGeneration
        print(f"[model-load] fallback Qwen2_5_VL: {type(exc).__name__}: {exc}", flush=True)
        m = from_pretrained_bf16(Qwen2_5_VLForConditionalGeneration, model, **kw)
    return proc, m


def add_lora(model, r: int = 16):
    """LoRA of the released adapters: rank r, alpha 2r, dropout 0.05, on q/k/v/o and gate/up/down."""
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=list(LORA_TARGETS))
    return get_peft_model(model, cfg)


# ============================================================================ video inputs and scoring
_PROC_MODE = {"mode": None}


def chat_text(proc, prompt_text: str, text_first: bool = False) -> str:
    _vp = {"type": "video", "video": "native_placeholder"}; _tp = {"type": "text", "text": prompt_text}
    msgs = [{"role": "user", "content": ([_tp, _vp] if text_first else [_vp, _tp])}]
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def video_tensor(frames_np):
    import torch
    return torch.from_numpy(np.ascontiguousarray(frames_np)).permute(0, 3, 1, 2)  # (T,3,H,W) uint8


def processor_inputs(proc, text: str, vid, sample_fps: float):
    """Processor call for decoded frames. transformers 5: video_metadata + do_sample_frames=False;
    transformers 4.51: fps list (it silently ignores video_metadata). The mode is chosen once per process."""
    T = int(vid.shape[0])
    meta = [{"fps": float(sample_fps), "total_num_frames": T, "duration": T / float(sample_fps),
             "frames_indices": list(range(T)), "video_backend": "decord"}]
    mode = _PROC_MODE["mode"]
    if mode is None:
        if transformers_major() < 5:
            mode = _PROC_MODE["mode"] = "tf4fps"
    if mode in (None, "tf5meta"):
        try:
            out = proc(text=[text], videos=[vid], video_metadata=meta, do_sample_frames=False,
                       padding=True, return_tensors="pt")
            if mode is None:
                _PROC_MODE["mode"] = "tf5meta"
            return out
        except TypeError:
            if mode == "tf5meta":
                raise
            _PROC_MODE["mode"] = "tf4fps"
    return proc(text=[text], videos=[vid], fps=[float(sample_fps)], padding=True, return_tensors="pt")


def answer_logprob(model, proc, frames_np, sample_fps, prompt_text, completion, device, cache, text_first=False):
    """(sum of log p over the answer tokens, number of answer tokens), teacher-forced after the prompt.
    ``cache`` holds the chat text and prompt length of one question (shared by its clean and edited videos)."""
    import torch
    vid = video_tensor(frames_np)
    if "text" not in cache:
        cache["text"] = chat_text(proc, prompt_text, text_first)
        cache["plen"] = int(processor_inputs(proc, cache["text"], vid, sample_fps).input_ids.shape[1])
    full = processor_inputs(proc, cache["text"] + completion, vid, sample_fps).to(device)
    plen = cache["plen"]
    out = model(**full)
    logits = out.logits[:, :-1, :].float()
    labels = full.input_ids[:, 1:]
    logp = torch.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    seg = logp[:, plen - 1:]
    return seg.sum(), seg.shape[1]


def generate_answer(model, proc, frames_np, sample_fps, prompt_text, *, max_new_tokens=128, text_first=False):
    """Greedy answer for decoded frames."""
    import torch
    text = chat_text(proc, prompt_text, text_first)
    inputs = processor_inputs(proc, text, video_tensor(frames_np), sample_fps).to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    return proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


# ============================================================================ IoU-GRPO rollouts
def prompt_inputs(proc, frames_np, sample_fps: float, caption: str, prompt_style: str):
    text = chat_text(proc, PROMPTS[prompt_style].format(caption))
    return processor_inputs(proc, text, video_tensor(frames_np), sample_fps), text


def make_gumbel_processor(seed_int: int, temperature: float):
    import torch
    from transformers import LogitsProcessor

    from .objective import gumbel_perturb

    class GumbelMaxSampler(LogitsProcessor):
        def __init__(self):
            self.seed = int(seed_int)
            self.temperature = float(temperature)
            self.gen = None
            self.n_calls = 0

        def __call__(self, input_ids, scores):
            if self.gen is None:
                self.gen = torch.Generator(device=scores.device)
                self.gen.manual_seed(self.seed)
            self.n_calls += 1
            return gumbel_perturb(scores, self.gen, self.temperature)

    return GumbelMaxSampler()


def completion_mask_from_ids(ids, eos_ids):
    """mask = 1 up to and including the first EOS (all ones without EOS). Returns (mask, lengths)."""
    import torch
    is_eos = torch.zeros_like(ids, dtype=torch.bool)
    for e in eos_ids:
        is_eos |= ids == int(e)
    G, L = ids.shape
    first = torch.full((G,), L, dtype=torch.long, device=ids.device)
    has = is_eos.any(dim=1)
    if bool(has.any()):
        first[has] = is_eos.int().argmax(dim=1)[has]
    lens = torch.clamp(first + 1, max=L)
    mask = (torch.arange(L, device=ids.device).unsqueeze(0) < lens.unsqueeze(1)).long()
    return mask, lens


def expand_inputs(inputs: dict, n: int) -> dict:
    """Tile one processed (prompt, video) sample n times."""
    import torch
    out = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            out[k] = v.repeat(n, *([1] * (v.dim() - 1))) if v.dim() >= 1 else v
        elif isinstance(v, list):
            out[k] = list(v) * n
        else:
            out[k] = v
    return out


def build_score_inputs(prompt_inputs_: dict, comp_ids, comp_mask, pad_id: int):
    """Prompt tiled to B rows plus right-padded completions. Returns (inputs, prompt length)."""
    import torch
    B, Lc = comp_ids.shape
    P = int(prompt_inputs_["input_ids"].shape[1])
    base = expand_inputs(prompt_inputs_, B)
    ids_c = torch.where(comp_mask.bool(), comp_ids, torch.full_like(comp_ids, int(pad_id)))
    out = dict(base)
    out["input_ids"] = torch.cat([base["input_ids"], ids_c.to(base["input_ids"].dtype)], dim=1)
    am = base.get("attention_mask")
    if am is None:
        am = torch.ones_like(base["input_ids"])
    out["attention_mask"] = torch.cat([am, comp_mask.to(am.dtype)], dim=1)
    for k, v in base.items():
        if k in ("input_ids", "attention_mask") or not torch.is_tensor(v):
            continue
        if v.dim() == 2 and tuple(v.shape) == (B, P):
            out[k] = torch.cat([v, torch.zeros((B, Lc), dtype=v.dtype, device=v.device)], dim=1)
    return out, P


def completion_logps(model, inp: dict, P: int, Lc: int, temperature: float, keep_name):
    """Per-token log-probabilities (B, Lc) of the completion tokens, logits divided by the temperature."""
    import torch
    kw = {keep_name: Lc + 1} if keep_name else {}
    out = model(**inp, use_cache=False, **kw)
    logits = out.logits
    S = int(inp["input_ids"].shape[1])
    if int(logits.shape[1]) == Lc + 1:
        sl = logits[:, :-1, :]
    else:
        sl = logits[:, P - 1:S - 1, :]
    if int(sl.shape[1]) != Lc:
        raise RuntimeError(f"logit slice length {sl.shape[1]} != completion length {Lc} (P={P}, S={S})")
    lsm = torch.log_softmax(sl.float() / float(temperature), dim=-1)
    tgt = inp["input_ids"][:, P:]
    return lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)


def logits_keep_kwarg(model):
    import inspect
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    try:
        params = inspect.signature(base.forward).parameters
    except (TypeError, ValueError):
        return None
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in params:
            return name
    return None


def eos_and_pad(proc, model):
    tok = getattr(proc, "tokenizer", proc)
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = tok.eos_token_id
    eos_ids = [int(x) for x in (eos if isinstance(eos, (list, tuple)) else [eos])]
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos_ids[0]
    return eos_ids, int(pad)


def sample_group(model, pin: dict, G: int, max_new_tokens: int, temperature: float, seed_int: int, eos_ids, pad_id: int):
    """One generate() over the G-tiled prompt with Gumbel-max sampling from a per-question generator."""
    import torch
    from transformers import LogitsProcessorList
    sampler = make_gumbel_processor(seed_int, temperature)
    gin = expand_inputs(pin, G)
    P = int(pin["input_ids"].shape[1])
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = model.generate(**gin, max_new_tokens=int(max_new_tokens), do_sample=False, num_beams=1,
                                 temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                 use_cache=True, logits_processor=LogitsProcessorList([sampler]),
                                 eos_token_id=list(eos_ids), pad_token_id=int(pad_id))
    finally:
        if was_training:
            model.train()
    seq = out if torch.is_tensor(out) else out.sequences
    comp = seq[:, P:]
    if sampler.n_calls != int(comp.shape[1]) or int(comp.shape[1]) == 0:
        raise RuntimeError(f"sampler was called {sampler.n_calls}x for {comp.shape[1]} generated positions")
    mask, lens = completion_mask_from_ids(comp, eos_ids)
    return comp, mask, lens
