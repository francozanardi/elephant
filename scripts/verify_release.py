#!/usr/bin/env python3
"""
Release integrity & smoke test for Elephant-1 (`francozanardi/elephant-1-123m`).

Checks:
  1. Bit-exact SHA256 of the 3 binary artifacts on Hugging Face Hub (`model.safetensors`,
     `onnx/elephant1_q8.onnx`, `onnx/elephant1_fp16.onnx`) via HF LFS metadata.
  2. File parity between local `hf_model/` code/configs in this GitHub repo and Hugging Face Hub.
  3. Clean `transformers` load (`0` missing/unexpected keys, `lm_head` tied to `wte`, exact sha256).
  4. End-to-end CPU smoke tests via `demo_1m.py` (4k multi-chunk NIAH + Doc -> JSON).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "francozanardi/elephant-1-123m"
ROOT = Path(__file__).resolve().parent.parent

EXPECTED_BINARY_SHA256 = {
    "model.safetensors": "24fe663223790dce3d0de22410d56e56f19d68e9a00cc44f7209c349e2b79a82",
    "onnx/elephant1_q8.onnx": "8eb9409dc11158da58f24cb70a9276813f3fd2c38154d62711943378b20adefd",
    "onnx/elephant1_fp16.onnx": "5411293a2bcfbe98471a8226136d0dd11688b8717c563fff22c60373415c2ba0",
}

SYNCED_CODE_FILES = [
    "modeling_elephant.py",
    "configuration_elephant.py",
    "config.json",
    "tokenizer_config.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_hf_binary_hashes() -> None:
    print("1) Checking HF Hub binary SHA256 hashes (LFS metadata)...")
    api = HfApi()
    infos = api.get_paths_info(repo_id=REPO_ID, paths=list(EXPECTED_BINARY_SHA256.keys()), repo_type="model")
    by_path = {info.path: info for info in infos}
    for rel, expected in EXPECTED_BINARY_SHA256.items():
        assert rel in by_path, f"Missing file on HF Hub: {rel}"
        info = by_path[rel]
        actual = info.lfs.sha256 if getattr(info, "lfs", None) is not None else None
        assert actual == expected, f"SHA256 mismatch on HF Hub for {rel}: got {actual}, expected {expected}"
        print(f"   OK  {rel:28s} sha256={actual[:16]}...")


def check_code_parity() -> None:
    print("2) Checking GitHub hf_model/ <-> HF Hub code parity...")
    for fname in SYNCED_CODE_FILES:
        local_p = ROOT / "hf_model" / fname
        hf_p = Path(hf_hub_download(repo_id=REPO_ID, filename=fname))
        h_loc = sha256_file(local_p)
        h_hf = sha256_file(hf_p)
        assert h_loc == h_hf, f"Drift between GitHub hf_model/{fname} ({h_loc[:12]}) and HF Hub ({h_hf[:12]})!"
        print(f"   OK  {fname:28s} sha256={h_loc[:16]}...")


def check_load_and_demos() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("3) Verifying clean transformers load + downloaded safetensors SHA256...")
    sf_path = Path(hf_hub_download(repo_id=REPO_ID, filename="model.safetensors"))
    actual_sf = sha256_file(sf_path)
    assert actual_sf == EXPECTED_BINARY_SHA256["model.safetensors"], (
        f"Downloaded model.safetensors corrupted! got {actual_sf}"
    )

    tok = AutoTokenizer.from_pretrained(REPO_ID, trust_remote_code=True)
    assert tok.model_max_length == 1048576, f"Unexpected model_max_length={tok.model_max_length}"

    model, info = AutoModelForCausalLM.from_pretrained(
        REPO_ID, dtype=torch.float32, trust_remote_code=True, output_loading_info=True
    )
    missing = info.get("missing_keys", set())
    unexpected = info.get("unexpected_keys", set())
    assert len(missing) == 0, f"Missing keys on load: {missing}"
    assert len(unexpected) == 0, f"Unexpected keys on load: {unexpected}"
    assert model.lm_head.weight.data_ptr() == model.wte.weight.data_ptr(), "lm_head.weight is not tied to wte.weight!"
    print("   OK  0 missing, 0 unexpected, tied=True, model_max_length=1048576")
    del model

    print("4) Running demo_1m.py 4k multi-chunk NIAH (CPU)...")
    r_niah = subprocess.run(
        [sys.executable, str(ROOT / "demo_1m.py"), "--seq-len", "4096", "--chunk-size", "2048", "--device", "cpu"],
        capture_output=True, text=True, check=True,
    )
    print(r_niah.stdout)
    assert "PASS" in r_niah.stdout and "2867825" in r_niah.stdout, f"4k NIAH failed!\n{r_niah.stdout}"

    print("5) Running demo_1m.py Doc -> JSON (CPU)...")
    r_json = subprocess.run(
        [sys.executable, str(ROOT / "demo_1m.py"), "--mode", "json", "--device", "cpu"],
        capture_output=True, text=True, check=True,
    )
    print(r_json.stdout)
    assert "Elena Morales" in r_json.stdout and "19" in r_json.stdout, f"JSON demo failed!\n{r_json.stdout}"
    # Extract the JSON output line and parse it strictly
    for line in r_json.stdout.splitlines():
        if line.startswith("Model output"):
            raw_json = line.split(":", 1)[1].strip().strip("'")
            obj = json.loads(raw_json)
            assert obj.get("owner") == "Elena Morales" and obj.get("mitigation_minutes") == 19
            print("   OK  Strict JSON parse verified:", obj)
            break


def main() -> None:
    check_hf_binary_hashes()
    check_code_parity()
    check_load_and_demos()
    print("\nALL RELEASE CHECKS PASSED.")


if __name__ == "__main__":
    main()
