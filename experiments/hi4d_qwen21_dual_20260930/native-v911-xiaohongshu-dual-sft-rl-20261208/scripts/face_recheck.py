"""Second-seed confirmation with per-person FaceID attention telemetry."""
from pathlib import Path
from dataclasses import replace
import sys
import statistics
import torch
from src.pose_control.native_faceid.diagnostics import FaceIDDiagnostics
from src.pose_control.residual_ablation import residual_ablation
from face_sweep import FaceScale
from split_global import (setup,read,check,write_json,file_sha,targets,attach,KEYS,generate_native,
                          SDPoseWorker,ImageRewardBank,evaluator_assets,SHA)


@torch.no_grad()
def main(out):
    check(torch.cuda.mem_get_info()[0] >= 32*1024**3,"insufficient free memory")
    out.mkdir()
    policy,data,args,route,run=setup(out)
    lock=read(out.parent/"a/lock.json")
    check(lock["parent"]==SHA and {str(p):file_sha(p) for p in evaluator_assets(args.models)}==
          lock["evaluators"],"parent/evaluator")
    policy.pipe.vae.to(policy.device)
    with SDPoseWorker(args.pose_python,device="cuda:0") as pose:
        bank=ImageRewardBank(args.models,pose=pose)
        for case in ("grass","overlap","open","heart","table"):
            folder=out/case
            folder.mkdir()
            key=KEYS[case]
            attach(data,policy.config,key,folder)
            bound,meta=targets(data,bank,key,run)
            c=policy.prepare_condition(*key,route)
            check(c.faceid_strength==1 and c.hand_strength==.25,"local strengths")
            noise=None
            for name,gain in (("repeat",1),("face-off",0)):
                report={}
                diag=FaceIDDiagnostics()
                with residual_ablation(FaceScale((1,gain))),diag.capture():
                    im=generate_native(policy.pipe,policy.runtime,c.batch,c.pair,options=c.options,
                        base_options=c.base_options,poselink_strength=c.poselink_strength,seed=43,steps=40,
                        sampling_report=report,bind_control=policy._binder(c))
                noise=noise or report["initial_noise_sha256"]
                check(report["initial_noise_sha256"]==noise,"noise")
                pic=folder/(name+".png")
                im.save(pic)
                rewards,detail=bank.score(*bound[key],im)
                stats=[]
                if gain:
                    check(len(diag.attention_records)==320,"FaceID calls")
                    for person in (0,1):
                        points=[x["persons"][person] for x in diag.attention_records]
                        stats.append({k:statistics.mean(v[k] for v in points) for k in
                                      ("delta_rms","sem_gate_mean","eff_gate_mean","roi_tokens")})
                write_json(folder/(name+".json"),dict(arm=name,seed=43,noise=noise,parent=SHA,
                    condition=data.conditions[key][0]["sha256"],sha256=file_sha(pic),
                    rewards=rewards,detail=detail,face_stats=stats))
                print(case,name,detail["id_cosine"],stats,flush=True)
            policy._condition_cache.clear()


if __name__=="__main__":
    main(Path(sys.argv[1]))
