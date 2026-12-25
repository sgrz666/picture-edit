#!/usr/bin/env python3
"""Download pinned model revisions, verify SHA256 checksums, and emit models.lock.json.

Respects existing verified files (read-only reuse). Never saves credentials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

MROOT = Path("/data/shangguanrz/pic-edit-models/手脸异常评测")
EXP_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人手脸畸形检测与身份保持离线对照-20261225")

HF_ALLOW_VLM = [
    "*.safetensors",
    "*.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.json",
    "chat_template.jinja",
    "video_preprocessor_config.json",
]

EXPECTED_SHAS: dict[str, dict[str, str]] = {
    "MagicAssessor-7B": {
        "model-00001-of-00004.safetensors": "37ec9384171e144be2621b55de1ede5be41833fe07ade196a494542bbc62bc2a",
        "model-00002-of-00004.safetensors": "23232ed6271138dee987d5695589e7425b330ea62ddd67dfb9d4174eb7db7d59",
        "model-00003-of-00004.safetensors": "9b647a92197e26d3ad1a51d1eb819b0f2cb9f5093fb7406386dc60b4134975a0",
        "model-00004-of-00004.safetensors": "0cf699de53180e6b4cb07b64eebe878b320eebdcbda17f006c90f1509f5a3853",
    },
    "SDG-SFT": {
        "model-00001-of-00002.safetensors": "37f6fed102df673f1f29be2e8e5e9779c98611f6333a1da308e7c5bb31c0c335",
        "model-00002-of-00002.safetensors": "4c98916e60f4f0df7650bb42f66d123bccc7ee7bcbd125f8f29d7bdca191e593",
    },
    "SDG-GRPO": {
        "model.safetensors": "7d37c57acbb1b1f5dab462514ffed8503834ee65179619720d96739bba9d25b1",
    },
    "mit-b5": {
        "pytorch_model.bin": "a389c0a604458fa205446fd08a2c01b74e6591a5da3e77de668c6ca5cbf75356",
    },
    "DiffDoctor": {
        "checkpoints/ad_pytorch_model.bin": "574db3ea1d2296051ec3edafbb921417c65ca6a933e779075eaf622934539612",
    },
    "antelopev2": {
        "scrfd_10g_bnkps.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
        "glintr100.onnx": "4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf",
    },
    "adaface_kprpe": {
        "model.safetensors": "3c6d37ea874c2f38ffc9a7f0e9247efc994c3fb5c12d044759ac294e19d127f7",
    },
}

HADM_URLS = {
    "HADM-L_0249999.pth": "https://www.dropbox.com/scl/fi/zwasvod906x1akzinnj3i/HADM-L_0249999.pth?rlkey=bqz5517tm8yt8l6ngzne4xejx&st=k1a1gzph&dl=1",
    "HADM-G_0249999.pth": "https://www.dropbox.com/scl/fi/bzj1m8p4cvm2vg4mai6uj/HADM-G_0249999.pth?rlkey=813x6wraigivc6qx02aut9p2r&st=n8rnb47r&dl=1",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dir_files(root: Path, expected: dict[str, str], record_all_small: bool = True) -> dict[str, Any]:
    files_meta: dict[str, Any] = {}
    for rel, exp_sha in expected.items():
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing expected file: {p}")
        got = sha256_file(p)
        if got != exp_sha:
            raise ValueError(f"SHA256 mismatch for {p}: got {got}, expected {exp_sha}")
        files_meta[rel] = {
            "bytes": p.stat().st_size,
            "sha256": got,
            "verified_against_upstream": True,
        }
    if record_all_small and root.is_dir():
        for p in sorted(root.iterdir()):
            if p.is_file() and p.name not in files_meta and p.stat().st_size < 50_000_000:
                files_meta[p.name] = {
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                    "verified_against_upstream": False,
                }
    return files_meta


def download_file_curl(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    cmd = [
        "curl",
        "-fSL",
        "--retry",
        "5",
        "--retry-delay",
        "5",
        "-C",
        "-",
        "-o",
        str(tmp),
        url,
    ]
    subprocess.run(cmd, check=True)
    os.replace(tmp, dst)


def validate_torch_binary_not_html(path: Path) -> str:
    head = path.read_bytes()[:64]
    low = head.lstrip().lower()
    if low.startswith(b"<!doctype") or low.startswith(b"<html") or low.startswith(b"{") or low.startswith(b"version https://git-lfs"):
        raise ValueError(f"Downloaded file {path} appears to be HTML/JSON/LFS-pointer: {head[:48]!r}")
    if path.stat().st_size < 10_000_000:
        raise ValueError(f"Downloaded file {path} unexpectedly small: {path.stat().st_size} bytes")
    if head[:2] == b"PK":
        return "zip_pytorch_checkpoint"
    if head[:1] == b"\x80":
        return "pickle_pytorch_checkpoint"
    return f"binary_magic_{head[:4].hex()}"


def run_hf_download(repo_id: str, revision: str, local_dir: Path, allow_patterns: list[str]) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
        max_workers=4,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["sdg_grpo", "face_id", "diffdoctor", "hadm", "sdg_sft", "magicassessor"],
        choices=["sdg_grpo", "face_id", "diffdoctor", "hadm", "sdg_sft", "magicassessor", "eva02"],
    )
    args = parser.parse_args()

    lock_path = EXP_ROOT / "data/models.lock.json"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    else:
        lock = {"schema": "dual_v3_defect_models_lock_v1", "models": {}}

    def save_lock() -> None:
        lock["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 1. SDG-GRPO (reuse verified local)
    if "sdg_grpo" in args.targets:
        print("[1/6] Verifying existing SDG-GRPO...", flush=True)
        d = Path("/data/shangguanrz/models/sdg-detector-grpo-c04b67d")
        fmeta = verify_dir_files(d, EXPECTED_SHAS["SDG-GRPO"])
        lock["models"]["SDG-GRPO"] = {
            "source": "https://huggingface.co/P1n3/sdg-detector-grpo",
            "revision": "c04b67d07bb6f0d51842e9ced5205215bb69f34f",
            "local_dir": str(d),
            "reused_existing": True,
            "license": "cc-by-nc-4.0",
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": fmeta,
        }
        save_lock()
        print("  SDG-GRPO OK", flush=True)

    # 2. Face ID assets (reuse verified local)
    if "face_id" in args.targets:
        print("[2/6] Verifying existing Face ID assets...", flush=True)
        ant_dir = Path("/data/shangguanrz/pic-edit-models/repo-models/antelopev2")
        ada_dir = Path("/data/shangguanrz/models/face/cvlface_adaface_vit_base_kprpe_webface4m")
        rpe_so = Path("/data/shangguanrz/pic-edit-experiments/姿态估计/face/build/rpe/rpe_index_cpp.cpython-312-x86_64-linux-gnu.so")
        lock["models"]["antelopev2"] = {
            "local_dir": str(ant_dir),
            "reused_existing": True,
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": verify_dir_files(ant_dir, EXPECTED_SHAS["antelopev2"], record_all_small=False),
        }
        ada_files = verify_dir_files(ada_dir, EXPECTED_SHAS["adaface_kprpe"], record_all_small=False)
        ada_files["rpe_index_cpp.so"] = {
            "path": str(rpe_so),
            "bytes": rpe_so.stat().st_size,
            "sha256": sha256_file(rpe_so),
            "verified_against_upstream": False,
        }
        lock["models"]["AdaFace-KPRPE"] = {
            "local_dir": str(ada_dir),
            "rpe_extension": str(rpe_so),
            "python_env": "/data/shangguanrz/pic-edit-experiments/姿态估计/face/.venv/bin/python",
            "reused_existing": True,
            "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": ada_files,
        }
        save_lock()
        print("  Face ID assets OK", flush=True)

    # 3. DiffDoctor + nvidia/mit-b5 (~0.67GB total, very fast!)
    if "diffdoctor" in args.targets:
        print("[3/6] Downloading & verifying nvidia/mit-b5 + DiffDoctor...", flush=True)
        mit_dir = MROOT / "mit-b5" / "40357155205b036cf11b61f132d53d2f8861f170"
        run_hf_download("nvidia/mit-b5", "40357155205b036cf11b61f132d53d2f8861f170", mit_dir, ["*.json", "pytorch_model.bin"])
        mit_files = verify_dir_files(mit_dir, EXPECTED_SHAS["mit-b5"])
        lock["models"]["mit-b5"] = {
            "source": "https://huggingface.co/nvidia/mit-b5",
            "revision": "40357155205b036cf11b61f132d53d2f8861f170",
            "local_dir": str(mit_dir),
            "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": mit_files,
        }
        dd_dir = MROOT / "DiffDoctor" / "8332a2207c9d331686c7cb2175a3903cae7db626"
        dd_bin = dd_dir / "checkpoints/ad_pytorch_model.bin"
        if not dd_bin.is_file() or sha256_file(dd_bin) != EXPECTED_SHAS["DiffDoctor"]["checkpoints/ad_pytorch_model.bin"]:
            # Download real LFS binary from media.githubusercontent.com
            lfs_url = "https://media.githubusercontent.com/media/ali-vilab/DiffDoctor/8332a2207c9d331686c7cb2175a3903cae7db626/checkpoints/ad_pytorch_model.bin"
            download_file_curl(lfs_url, dd_bin)
        dd_files = verify_dir_files(dd_dir, EXPECTED_SHAS["DiffDoctor"], record_all_small=False)
        lock["models"]["DiffDoctor"] = {
            "source": "https://github.com/ali-vilab/DiffDoctor",
            "revision": "8332a2207c9d331686c7cb2175a3903cae7db626",
            "local_dir": str(dd_dir),
            "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": dd_files,
        }
        save_lock()
        print("  DiffDoctor + mit-b5 OK", flush=True)

    # 4. HADM-L & HADM-G (Dropbox + git commit checkout)
    if "hadm" in args.targets:
        print("[4/6] Downloading HADM-L, HADM-G & locked HADM repo...", flush=True)
        hadm_rev = "d09f66758e169a9271efadf6233c7bb912eb1a9e"
        hadm_dir = MROOT / "HADM" / hadm_rev
        hadm_dir.mkdir(parents=True, exist_ok=True)
        repo_dir = hadm_dir / "repo"
        if not (repo_dir / ".git").is_dir():
            subprocess.run(["git", "clone", "https://github.com/wangkaihong/hadm.git", str(repo_dir)], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "checkout", "--force", hadm_rev], check=True)
        actual_head = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
        assert actual_head == hadm_rev, f"HADM git commit mismatch: {actual_head}"

        ckpt_dir = hadm_dir / "pretrained_models"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        hadm_files: dict[str, Any] = {}
        for fname, url in HADM_URLS.items():
            dst = ckpt_dir / fname
            if not dst.is_file() or dst.stat().st_size < 100_000_000:
                print(f"  Downloading {fname} from Dropbox...", flush=True)
                download_file_curl(url, dst)
            magic = validate_torch_binary_not_html(dst)
            hadm_files[fname] = {
                "path": str(dst),
                "bytes": dst.stat().st_size,
                "sha256": sha256_file(dst),
                "format_check": magic,
                "verified_against_upstream": False,
                "source_verification_note": "Upstream Dropbox links provide no published SHA256; verified non-HTML/non-LFS binary checkpoint format and recorded first-download byte size + local SHA256.",
            }
            print(f"  {fname}: {dst.stat().st_size:,} bytes, sha256={hadm_files[fname]['sha256'][:16]}...", flush=True)
        lock["models"]["HADM"] = {
            "source": "https://github.com/wangkaihong/hadm",
            "revision": hadm_rev,
            "local_dir": str(hadm_dir),
            "repo_dir": str(repo_dir),
            "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": hadm_files,
        }
        save_lock()
        print("  HADM OK", flush=True)

    # 5. SDG-SFT (~9.67GB, 2 shards)
    if "sdg_sft" in args.targets:
        print("[5/6] Downloading & verifying SDG-SFT (9.67GB)...", flush=True)
        rev = "414b1853b8b06db8626a1da995ba842aed47de99"
        d = MROOT / "SDG-SFT" / rev
        run_hf_download("P1n3/sdg-detector-sft", rev, d, HF_ALLOW_VLM)
        fmeta = verify_dir_files(d, EXPECTED_SHAS["SDG-SFT"])
        lock["models"]["SDG-SFT"] = {
            "source": "https://huggingface.co/P1n3/sdg-detector-sft",
            "revision": rev,
            "local_dir": str(d),
            "license": "cc-by-nc-4.0",
            "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": fmeta,
        }
        save_lock()
        print("  SDG-SFT OK", flush=True)

    # 6. MagicAssessor-7B (~16.60GB, 4 shards)
    if "magicassessor" in args.targets:
        print("[6/6] Downloading & verifying MagicAssessor-7B (16.60GB)...", flush=True)
        rev = "772c51b9be8e3165945072f70defd8360a1fe86a"
        d = MROOT / "MagicAssessor-7B" / rev
        run_hf_download("wj-inf/MagicAssessor-7B", rev, d, HF_ALLOW_VLM)
        fmeta = verify_dir_files(d, EXPECTED_SHAS["MagicAssessor-7B"])
        lock["models"]["MagicAssessor-7B"] = {
            "source": "https://huggingface.co/wj-inf/MagicAssessor-7B",
            "revision": rev,
            "local_dir": str(d),
            "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": fmeta,
        }
        save_lock()
        print("  MagicAssessor-7B OK", flush=True)

    if "eva02" in args.targets:
        print("[opt] Downloading & verifying EVA-02-L...", flush=True)
        rev = "5e2d173774b77fff142d315266fa38f668bc054e"
        d = MROOT / "EVA-02" / rev
        run_hf_download("Yuxin-CV/EVA-02", rev, d, ["eva02/det/eva02_L_coco_det_sys_o365.pth"])
        fmeta = verify_dir_files(
            d,
            {"eva02/det/eva02_L_coco_det_sys_o365.pth": "a647b7a904b4fb3d47b51b24ec8428c82957272930d41c09850e7c2ffb1a5f35"},
            record_all_small=False,
        )
        lock["models"]["EVA-02-L"] = {
            "source": "https://huggingface.co/Yuxin-CV/EVA-02",
            "revision": rev,
            "local_dir": str(d),
            "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": fmeta,
        }
        save_lock()
        print("  EVA-02-L OK", flush=True)

    print("ALL REQUESTED TARGETS COMPLETED & LOCKED ->", lock_path)


if __name__ == "__main__":
    main()
