"""Shared fixtures: the research code of the paper, read from git tag ``iclr2027-research-code`` into a
temporary folder, so that every test compares the package with the code that produced the paper's numbers."""
import importlib.util
import os
import subprocess
import sys
import tarfile
import io

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
TAG = "iclr2027-research-code"


def _extract(dst):
    try:
        blob = subprocess.run(["git", "-C", REPO, "archive", "--format=tar", TAG, "code", "readers"],
                              check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"git tag {TAG} not available: {type(exc).__name__}")
    with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
        tf.extractall(dst)
    # the IoU-GRPO trainers read the training pairs from their own folder under this name
    src = os.path.join(REPO, "data_ids", "training_pairs_pool_8434.jsonl")
    with open(src, "rb") as f, open(os.path.join(dst, "code", "qcdro_v2_pairs_train.jsonl"), "wb") as g:
        g.write(f.read())


@pytest.fixture(scope="session")
def old_dir(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("research_code"))
    _extract(d)
    return d


def load_file(path, name):
    folder = os.path.dirname(path)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def old(old_dir):
    """Namespace of the old modules used by the tests."""
    code = os.path.join(old_dir, "code")
    rd = os.path.join(old_dir, "readers")

    class NS:
        pass
    ns = NS()
    ns.code = code
    ns.readers = rd
    ns.trainer = load_file(os.path.join(code, "27_papo_train_qcdro_v3seln_r5.py"), "old_trainer_r5")
    ns.trainer_v1 = load_file(os.path.join(code, "27_papo_train_qcdro_v3seln.py"), "v3seln")
    ns.base = ns.trainer.base
    ns.audit = load_file(os.path.join(code, "14Ln_native_sentinel_probe_r8.py"), "old_audit_r8")
    ns.gen_eval = load_file(os.path.join(code, "12p5n_native_perturb_eval_r3.py"), "old_generation_eval")
    ns.acc_eval = load_file(os.path.join(code, "12p4n_native_acc_eval_tf5meta_r8.py"), "old_accuracy_eval")
    ns.tl_eval = load_file(os.path.join(code, "12p6n_tlbench_eval_r4.py"), "old_tlbench_eval")
    ns.grpo = load_file(os.path.join(code, "29_grpo_native_iou.py"), "old_grpo")
    ns.grpo_pc = load_file(os.path.join(code, "30_grpo_plus_placebo.py"), "old_grpo_pc")
    ns.read_audit = load_file(os.path.join(rd, "read_14Ln_v1.py"), "old_read_audit")
    ns.read_acc = load_file(os.path.join(rd, "read_p4nat_v1.py"), "old_read_acc")
    ns.read_sel = load_file(os.path.join(rd, "read_p4nat_selective_v1.py"), "old_read_sel")
    ns.read_gen1 = load_file(os.path.join(rd, "read_p5n_v1.py"), "read_p5n_v1")
    ns.read_gen2 = load_file(os.path.join(rd, "read_p5n_v2.py"), "old_read_gen2")
    return ns
