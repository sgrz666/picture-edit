"""Offline input boundary. No model loader is called by rollout workers."""

import json
from pathlib import Path
from typing import Protocol
from io import BytesIO
from PIL import Image
import torch
from ..config import sha256_bytes, sha256_json
from .templates import RELATIONS, PARTS, action_inputs


class ActionCaptioner(Protocol):
    def describe(self, request: dict) -> dict: ...


def request(group, mode):
    if (
        mode not in ("deployment-compatible", "oracle-reference")
        or group["scene"] != "dual"
        or len(group["target_people"]) != 2
    ):
        raise ValueError("Expected a dual task and explicit evidence mode")
    roles = ["source", "pose"] + (["target"] if mode == "oracle-reference" else [])
    mapping = group.get("person_mapping", [])
    if (
        not isinstance(mapping, list)
        or any(not isinstance(pair, list) or len(pair) != 2 or not set(pair) <= {"p1", "p2"} for pair in mapping)
        or any(len({pair[i] for pair in mapping}) != len(mapping) for i in (0, 1))
    ):
        raise ValueError("Expected one-to-one source and target person IDs")
    people = [{k: p[k] for k in ("points", "scores", "box_xyxy")} for p in group["target_people"]]
    people.sort(key=lambda p: (sum(p["box_xyxy"][::2]), *p["box_xyxy"]))
    constraints,facts=action_inputs(group)
    return dict(
        schema="dual-actions-v2",
        immutable_constraints=constraints,
        action_evidence=facts,
        evidence_mode=mode,
        group_id=group["group_id"],
        original_sha256=sha256_bytes(group["prompt"].encode()),
        original=group["prompt"],
        images={k: group[k]["sha256"] for k in roles},
        hw=group["hw"],
        target_people=people,
        mapping=mapping,
    )


def check_request(req):
    mode = req["evidence_mode"]
    roles = {"source", "pose"} | ({"target"} if mode == "oracle-reference" else set())
    if (
        mode not in ("deployment-compatible", "oracle-reference")
        or set(req["images"]) != roles
        or set(req)
        != {
            "schema",
            "evidence_mode",
            "group_id",
            "original_sha256",
            "immutable_constraints",
            "action_evidence",
            "original",
            "images",
            "hw",
            "target_people",
            "mapping",
        }
    ):
        raise ValueError("Unexpected caption inputs or target RGB leakage")


class Precomputed:
    def __init__(self, path):
        self.records = json.loads(Path(path).read_bytes())

    def describe(self, request):
        check_request(request)
        record = self.records[request["group_id"]]
        if set(record) != {"request_sha256", "description", "captioner"} or record[
            "request_sha256"
        ] != sha256_json(request):
            raise ValueError("Unbound action description")
        return record


class Mock:
    def describe(self, request):
        return dict(
            request_sha256=sha256_json(request),
            description={k: [] for k in RELATIONS},
            captioner=dict(backend="mock", model="fixture", revision="test", parameters={}),
        )


class FrozenLocal:
    """Local Transformers chat models. Custom adapters may supply their own infer function."""

    def __init__(self, model, infer, metadata):
        self.model = model.eval().requires_grad_(False)
        self.infer = infer
        self.metadata = metadata

    @torch.inference_mode()
    def describe(self, request):
        check_request(request)
        if any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("Captioner must stay frozen")
        return dict(
            request_sha256=sha256_json(request),
            description=self.infer(self.model, request),
            captioner=self.metadata,
        )


def local_captioner(path, revision, backend, assets):
    from transformers import AutoProcessor, AutoModelForImageTextToText

    path = Path(path).resolve(strict=True)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, device_map="auto", torch_dtype="auto"
    )
    settings = dict(do_sample=False, max_new_tokens=1536)

    def infer(model, req):
        content = []
        for role, digest in req["images"].items():
            data = assets[digest].read_bytes()
            if sha256_bytes(data) != digest:
                raise ValueError("Caption image changed")
            content.extend(
                [dict(type="text", text=role), dict(type="image", image=Image.open(BytesIO(data)).convert("RGB"))]
            )
        task = """Return JSON only. Describe target pose, never source action. Use anatomical sides.
Target p1 and p2 ordered by skeleton center from left to right. Never infer hidden fingers or depth.
Use empty lists for uncertain facts. Each field is an array of {person,part,relation,other,other_part,evidence,confidence}.
People p1/p2. Unary other fields null. Evidence pose, mapping or target_rgb only if provided. Confidence 0..1.
Copy depth, visibility or pose3d predicates only from matching action_evidence entries, using their kind as evidence.
Use matches_target only for supplied source to target mapping. Allowed fields and relations, parts and request follow."""
        content.append(dict(type="text", text=task + json.dumps([RELATIONS, PARTS, req])))
        inputs = processor.apply_chat_template(
            [dict(role="user", content=content)],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        ids = model.generate(**inputs, **settings)
        return json.loads(processor.decode(ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))

    return FrozenLocal(
        model, infer, dict(backend=backend, model=str(path), revision=revision, parameters=settings)
    )
