"""configs/*.yaml give exactly the command lines of the research runs."""
import glob
import importlib.util
import os

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = sorted(glob.glob(os.path.join(ROOT, "configs", "*.yaml")))

# command lines of the research trainers (README of the research code), plus each base's prompt flags
PC = ("--limit 2400 --objective groupdro --npole --dro-group-standardize --alpha 0.5 --beta 0.1 --accum 8 --lr 5e-6 "
      "--rand-ratio 1.25 --rand-slack 0.10 --rand-hinge 1.0 --ops swap,mask,blur,tshift,shuffle --seed 0")
SFT = "--limit 2400 --objective mean --alpha 1.0 --beta 1e-9 --accum 8 --lr 5e-6 --ops swap,mask,blur,tshift,shuffle --seed 0"
RESEARCH = {
    "qwen7b-pc-a05-s0": PC + " --prompt-style timer1_default --answer-style timer1",
    "timezero7b-pc-a05-s0": PC + " --prompt-style timer1_default --answer-style timer1",
    "timer1-7b-pc-a05-s0": PC + " --prompt-style timer1_default --answer-style timer1",
    "videochatr1-7b-pc-a05-s0": PC + " --prompt-style vchat --answer-style vchat",
    "timelens8b-pc-a05-s0": PC + " --prompt-style timelens --answer-style timelens --image-patch-size 16",
    "qwen7b-sft-s0": SFT,
    "qwen7b-iougrpo-2fps-s0": "--lam 0",
    "qwen7b-iougrpo-pc-lam001-s0": "--lam 0.01",
    "timezero7b-iougrpo-pc-lam001-s0": "--lam 0.01",
}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_nine_configs():
    assert len(CONFIGS) == 9 and {os.path.basename(c)[:-5] for c in CONFIGS} == set(RESEARCH)


@pytest.mark.parametrize("path", CONFIGS, ids=[os.path.basename(c) for c in CONFIGS])
def test_config_matches_research_command(old, path):
    from evidence_audit.cli import parse_with_config
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    name = os.path.basename(path)[:-5]
    S = _script(os.path.basename(cfg["script"])[:-3])
    from_cfg = vars(parse_with_config(S.build_argparser(), ["--config", path, "--out", "o"]))
    if cfg["script"].endswith("train.py"):
        from_cli = vars(parse_with_config(S.build_argparser(), RESEARCH[name].split() + ["--model", cfg["base"], "--out", "o"]))
        from_cfg.pop("config"); from_cli.pop("config")
        assert from_cfg == from_cli
    else:                                   # the research IoU-GRPO trainer's own parser and defaults
        research = vars(old.grpo_pc.build_argparser().parse_args(
            ["--pairs", "p", "--out", "o", "--model", cfg["base"]] + RESEARCH[name].split()))
        for k, v in research.items():
            if k in ("trainer", "trainer_sha16", "parser_module", "parser_sha16", "grpo_sha16", "pairs"):
                continue
            assert from_cfg[k] == v, k
        assert from_cfg["attn_implementation"] == "flash_attention_2"
    assert cfg["adapter"] == "jinzijie-bupt/" + cfg["name"]
