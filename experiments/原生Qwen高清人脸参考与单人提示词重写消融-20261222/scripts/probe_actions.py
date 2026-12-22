"""Read-only Stage 0 diagnostic. Save raw answers, never feed images to the editor."""
import argparse
import json
from pathlib import Path
import time

import run_stage0_q4km as base

ROOT = base.SERVER_EXP_ROOT
OPTIONS = {
    "turn": "left right frontal unknown",
    "chin": "up down level unknown",
    "gaze": "camera left right down up unknown",
    "eyes": "open narrowed closed wink_left wink_right unknown",
    "lips": "closed parted wide unknown",
    "teeth": "visible hidden unknown",
    "expression": "smile neutral pout laugh other unknown",
}
TASK = """Read visible actions in this single photo, in viewer coordinates. Return exactly one JSON object. For turn use nose direction, for chin use vertical pitch, not sideways tilt. For gaze report pupil direction. For wink use screen side of closed eye. Teeth visible requires a distinct row of enamel between lips, never infer from smiling. Use unknown for occlusion or ambiguity. Fields and choices: """ + json.dumps(OPTIONS) + """
Last field hands: short English action clauses only. Locate each visible hand by screen position, contact, finger gesture and occlusion. Use 'at image left/right', never anatomical sides. Omit names of objects, clothing, colors, background and instructions. Say none if no hand visible. No minimum length."""
SCHEMA = {"type":"object","properties":{
    **{k: {"type":"string","enum":v.split()} for k,v in OPTIONS.items()},
    "hands":{"type":"string"}}, "required":[*OPTIONS,"hands"], "additionalProperties":False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["pe", "glimmer"])
    ap.add_argument("--face-only", action="store_true")
    ap.add_argument("--port", type=int)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    port = args.port or base.pick_free_port()
    proc = None
    samples = json.loads((ROOT/"data/samples.json").read_text())["val_16"]
    task, schema = TASK, SCHEMA
    if args.face_only:
        fields = {k: SCHEMA["properties"][k] for k in ("eyes","lips","teeth","expression")}
        schema = dict(SCHEMA, properties=fields, required=list(fields))
        task = ("Inspect just this face. Report visible actions in JSON. A smile can have sealed lips. "
                "Count teeth only if enamel is visible between lips. If unclear use unknown. "
                "Use viewer coordinates for wink. " + json.dumps({k: OPTIONS[k] for k in fields}))
    with args.out.open("x") as f:
        if args.model == "pe":
            proc, log = base.start_llama_server(port, args.out.with_suffix(".log"), args.gpu)
        elif not args.port:
            ap.error("Supply an existing local Glimmer port")
        try:
            endpoint = f"http://127.0.0.1:{port}/v1"
            model = base.http_json(endpoint+"/models")["data"][0]["id"]
            if args.model == "glimmer" and model != "glimmer":
                raise ValueError(model)
            for sample in samples:
                target = sample["target_rgb"]
                path = Path(target["path"])
                if base.sha256_file(path) != target["sha256"]:
                    raise ValueError(path)
                if args.face_only:
                    path = ROOT/"output"/"rois"/(sample["pair_id"]+"_face_roi.png")
                parts = [base.image_part(path), {"type":"text","text":task}]
                request = dict(model=model, messages=[dict(role="user", content=parts)],
                               temperature=0, seed=42, max_tokens=2048 if args.model == "glimmer" else 256,
                               chat_template_kwargs={"reasoning_effort":"low"} if args.model == "glimmer" else {"enable_thinking":False},
                               response_format={"type":"json_schema","json_schema":{
                                   "name":"actions","strict":True,"schema":schema}})
                start = time.monotonic()
                res = base.http_json(endpoint+"/chat/completions", request, timeout=180)
                choice = res["choices"][0]
                row = dict(pair=sample["pair_id"], model=model, sha256=base.sha256_file(path),
                           seconds=round(time.monotonic()-start,2), finish=choice["finish_reason"],
                           raw=choice["message"]["content"], usage=res.get("usage"))
                print(json.dumps(row),file=f,flush=True)
                print(row["pair"], row["seconds"], row["finish"],flush=True)
                if row["finish"] != "stop" or not row["raw"]:
                    raise RuntimeError("Incomplete reply")
        finally:
            if proc:
                proc.terminate()
                proc.wait(timeout=30)
                log.close()


if __name__ == "__main__":
    main()
