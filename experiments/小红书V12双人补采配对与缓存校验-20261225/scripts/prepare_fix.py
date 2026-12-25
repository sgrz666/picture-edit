"""从已核验的旧入口生成可审计补丁。输出新的候选文件，不原地修改生产脚本。"""
from pathlib import Path
import sys
from inventory import BASE, sha

OLD = "bb43c08ed82ed654ca471aa052e75a781a6c8cb9b5cc3772effb872c3e9cc2b0"
PY = "/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python"


def patch(src):
    start = src.index("def extract_two_kps(")
    end = src.index("    all_imgs = []", start)
    src = src[:start] + '''def collect_and_describe(pics_dir, cache_path, force=False, min_dim=320, face_score_min=0.55):
    identity = binding.model_binding(Path(__file__).resolve().parent, min_dim, face_score_min)
    return binding.cached(cache_path, pics_dir, identity,
                          lambda: describe_current(pics_dir, min_dim, face_score_min), force)


def describe_current(pics_dir, min_dim, face_score_min):
    runtime = binding.setup_models(PM, B)
''' + src[end:]
    start = src.index("    os.makedirs(os.path.dirname(cache_path)")
    end = src.index("    return descs", start)
    src = src[:start] + "    print('[scan]', len(all_imgs), len(unique), len(descs), flush=True)\n" + src[end:]
    src = src.replace("import pickle\n", "from pathlib import Path\nimport cache_binding as binding\n")
    src = src.replace("KeypointRCNN", "SDPose-Wholebody + YOLO11x")
    src = src.replace("extract_two_kps(pil, fs)", "binding.keypoints(pil, fs, runtime)")
    src = src.replace("    descs = collect_and_describe(args.pics_dir", '''    if not args.dry_run and os.path.lexists(args.out_dir):
        raise FileExistsError("保留已有产物，请指定新 --out-dir: " + args.out_dir)
    descs, meta = collect_and_describe(args.pics_dir''')
    src = src.replace('''    if os.path.exists(args.out_dir):
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)''', '''    os.makedirs(args.out_dir, exist_ok=False)''')
    src = src.replace('"criteria": vars(args),', '''"criteria": vars(args),
        "pose_backend": "sdpose", "order": "geometry->coco17", "score_threshold": 0.30,
        "cache_manifest": str(meta.resolve()), "cache_manifest_sha256": binding.digest(meta),''')
    src = src.replace("import cv2", f'''if __name__ == "__main__":
    os.umask(0o077)
    os.environ.setdefault("CUDA_HOME", "/home/shangguanrz/nihaochen/envs/qwen21")
    py = "{PY}"
    if sys.executable != py:
        os.execv(py, [py, __file__, *sys.argv[1:]])

import cv2''')
    if any(unsafe in src for unsafe in ("rmtree", "pickle.", "kp_model(", "extract_two_kps")):
        raise ValueError("incomplete patch")
    compile(src, "two_man_pair_mine.py", "exec")
    return src


if __name__ == "__main__":
    old = BASE / "source/two_man_pair_mine.py"
    if sha(old) != OLD:
        raise RuntimeError("unknown source version")
    dest = BASE / "output" / sys.argv[1]
    dest.mkdir()
    with (dest / old.name).open("x") as f:
        f.write(patch(old.read_text()))
    for src in (BASE / "scripts/cache_binding.py", *(BASE / "source").glob("*.py")):
        if src != old:
            with (dest / src.name).open("xb") as f:
                f.write(src.read_bytes())
