"""Frozen Mayradai Quality and ID LoRAs on the U100 dual 4Ref face audit."""
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn.functional import linear
from safetensors import safe_open
from split_global import (setup, read, check, write_json, file_sha, targets, attach, KEYS,
                          generate_native, SDPoseWorker, ImageRewardBank, evaluator_assets, SHA)
from face_sweep import FaceScale, LocalTrace
from src.pose_control.residual_ablation import residual_ablation

REV = "698288b45ee689cc37aa207f1b562e6df431753b"
FILES = {
    "Q2.1_Quality_lora.safetensors": (32,"f057cb05c9c16e6370d860e5ced8db4f920bd4b6d86435c51b3e3ec92d966dd4"),
    "Q2.1_id_lora.safetensors": (16,"e51caf407d6661bca05f9e0e606f53e2a97c14e7d01bd0ea305a877a6e85a9a7")
}
ARMS = {"plain":(0,0),"quality":(1,0),"both":(1,.6)}
PRIOR = Path("face-audit-20261219T1243Z")
SHARDS = dict(grass="a",table="a",heart="a",open="b",overlap="b")


def adapters(transformer,folder):
    banks=[]
    for file,(rank,sha) in FILES.items():
        path=folder/file
        check(file_sha(path)==sha,file)
        tensors={}
        with safe_open(path,framework="pt",device="cpu") as f:
            meta=json.loads(f.metadata()["lora_adapter_metadata"])
            check(meta["transformer.r"]==meta["transformer.lora_alpha"]==rank, "rank/alpha")
            keys=set(f.keys())
            for key in sorted(f.keys()):
                if not key.endswith(".lora_A.weight"):
                    continue
                check(key.startswith("transformer.transformer_blocks."),key)
                other=key.replace(".lora_A.",".lora_B.")
                name=key.removeprefix("transformer.").removesuffix(".lora_A.weight")
                layer=transformer.get_submodule(name)
                a,b=f.get_tensor(key),f.get_tensor(other)
                check(a.shape==(rank,layer.in_features) and b.shape==(layer.out_features,rank),name)
                check(torch.isfinite(a).all() and torch.isfinite(b).all(),name)
                tensors[name]=(a.to(layer.weight.device),b.to(layer.weight.device))
                keys.remove(key)
                keys.remove(other)
            check(not keys and len(tensors)==176,"missing or unexpected tensors")
        banks.append(tensors)
    check(banks[0].keys()==banks[1].keys(),"module sets")
    return banks


@contextmanager
def inject(transformer,banks,scales):
    calls,energy,handles={},{},[]
    def bind(name):
        mats=[(a,b,s) for bank,s in zip(banks,scales) if s for a,b in [bank[name]]]
        def hook(module,inputs,output):
            result=output.float()
            for a,b,scale in mats:
                result=result+linear(linear(inputs[0].to(a.dtype),a),b).float()*scale
            result=result.to(output.dtype)
            if name not in calls:
                energy[name]=(result-output).float().abs().amax().detach()
            calls[name]=calls.get(name,0)+1
            return result
        return hook
    try:
        if any(scales):
            for name in banks[0]:
                handles.append(transformer.get_submodule(name).register_forward_hook(bind(name),prepend=True))
        yield calls,energy
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def main(root,job,cases):
    folder=root/job
    folder.mkdir()
    policy,data,args,route,run=setup(folder)
    transformer=policy.pipe.transformer
    versions=[p._version for p in transformer.parameters()]
    banks=adapters(transformer,root/"weights")
    print("Loaded",len(banks[0]),len(banks[1]),flush=True)
    lock=read(PRIOR/"a/lock.json")
    assets={str(p):file_sha(p) for p in evaluator_assets(args.models)}
    check(lock["parent"]==SHA and assets==lock["evaluators"],"parent/evaluators")
    policy.pipe.vae.to(policy.device)
    with SDPoseWorker(args.pose_python,device="cuda:0") as pose:
        bank=ImageRewardBank(args.models,pose=pose)
        write_json(folder/"lock.json",dict(parent=SHA,policy=policy.identity,pose_backend="sdpose",
            pose=pose.identity,slots="geometry134",threshold=.30,evaluators=assets,
            arms=ARMS,seed=42,steps=40,sampler="ODE",cases=cases,revision=REV,files=FILES,
            modules=sorted(banks[0])))
        for case in cases:
            dest=folder/case
            dest.mkdir()
            key=KEYS[case]
            attach(data,policy.config,key,dest)
            bound,meta=targets(data,bank,key,run)
            c=policy.prepare_condition(*key,route)
            ref=data.conditions[key][0]
            old=PRIOR/SHARDS[case]/case
            check(read(old/"target.json")["meta"]==meta and ref["sha256"]==c.pair["condition_sha256"],"target")
            check(c.hand_strength==.25 and c.faceid_strength==1 and c.poselink_strength==1,"strength")
            for face in (1,0):
                original=read(old/("repeat.json" if face else "face-off.json"))
                for arm,scales in ARMS.items():
                    name=f"{arm}-f{face}"
                    report={}
                    trace=LocalTrace()
                    with inject(transformer,banks,scales) as (calls,energy), residual_ablation(FaceScale((1,face)),trace.record):
                        im=generate_native(policy.pipe,policy.runtime,c.batch,c.pair,options=c.options,
                            base_options=c.base_options,poselink_strength=c.poselink_strength,seed=42,steps=40,
                            sampling_report=report,bind_control=policy._binder(c))
                    check(report["initial_noise_sha256"]==original["noise"] and len(report["timesteps"])==40,"pairing")
                    delta={k:v.item() for k,v in energy.items()}
                    if any(scales):
                        check(len(calls)==176 and min(calls.values())>=40,"inactive projection")
                        check(all(0<v<float("inf") for v in delta.values()),"zero or invalid LoRA output")
                    check(versions==[p._version for p in transformer.parameters()],"weight mutation")
                    path=dest/(name+".png")
                    im.save(path)
                    rewards,detail=bank.score(*bound[key],im)
                    write_json(dest/(name+".json"),dict(arm=name,scales=scales,face=face,seed=42,
                        noise=original["noise"],condition=ref["sha256"],sha256=file_sha(path),
                        rewards=rewards,detail=detail,stats=trace.finish((1,face)),calls=calls,first_max_delta=delta))
                    print(case,name,len(calls),detail["id_cosine"],rewards,flush=True)
            policy._condition_cache.clear()


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],sys.argv[3:])
