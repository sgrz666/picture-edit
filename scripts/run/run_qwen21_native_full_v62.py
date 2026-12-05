#!/usr/bin/env python3
"""Native Full V6.2 explicit multi-reference inference."""
from pathlib import Path
import argparse,json,sys,math
from dataclasses import asdict
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.pose_control.qwen21_full.native_v5.cli import add_controls,options_for


def main(argv=None,*,runtime_type=None,installer=None,architecture='native_full_v62',add_arguments=None,
         configure_runtime=None,prepare_generation=None,legacy_hand=True):
    p=argparse.ArgumentParser(description=f'{architecture} explicit multi-reference inference.')
    for name in ('checkpoint','manifest','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--model',type=Path,default=Path(__file__).resolve().parents[2]/'models/Qwen-Image-2.1')
    p.add_argument('--pair-index',type=int,default=0);p.add_argument('--steps',type=int,default=20);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--prompt',default=None,help='Optional assertion; must equal the locked per-pair Prompt')
    p.add_argument('--poselink-strength',type=float,default=1.)
    p.add_argument('--diagnostics',action='store_true')
    add_controls(p,legacy_hand=legacy_hand)
    if add_arguments is not None:add_arguments(p)
    args=p.parse_args(argv)
    if args.output.exists(): raise FileExistsError(args.output)
    if args.steps<=0 or args.pair_index<0: raise ValueError('Positive steps and valid pair index required')
    if not math.isfinite(args.poselink_strength) or args.poselink_strength<0: raise ValueError('Finite nonnegative PoseLink strength required')
    import torch
    from diffusers import QwenImage21Pipeline
    from src.pose_control.qwen21_full.native_v62.runtime import NativeFullRuntimeV62
    from src.pose_control.qwen21_full.native_v62.data import NativeFullDatasetV62,collate_native_full_v62
    from src.pose_control.qwen21_full.native_v62.integration import install_native_full_v62
    from src.pose_control.qwen21_full.native_v6.conditioning import read_condition,encode_pair
    from src.pose_control.qwen21_full.native_v62.generation import generate_native
    runtime=(runtime_type or NativeFullRuntimeV62).from_checkpoint(torch.load(args.checkpoint,map_location='cpu',mmap=True,weights_only=True))
    extra_metadata={} if configure_runtime is None else configure_runtime(runtime,args)
    if runtime.config.verification_only: raise ValueError('Verification checkpoints cannot run production inference')
    reader=NativeFullDatasetV62(args.manifest,load_target=False,data_profile=args.data_profile)
    sample=reader[args.pair_index]
    batch=collate_native_full_v62([sample]);options,base=options_for(args,batch['native_scene_kind'],legacy_hand=legacy_hand)
    condition=reader.rows[args.pair_index].get('qwen_condition')
    if condition is not None:
        spec=read_condition(condition,sample)
        if args.prompt is not None and args.prompt!=spec['prompt']['text']:raise ValueError('Explicit Prompt differs from locked per-pair Plan A')
        protocol=spec['profile'];prompt_sha=spec['prompt']['sha256']
    else:
        raise ValueError(f'{architecture} requires explicit 2Ref/4Ref/5Ref qwen_condition for PoseLink')
    generation_options={}
    if prepare_generation is not None:
        generation_options,generation_metadata=prepare_generation(args,sample,batch,spec)
        extra_metadata.update(generation_metadata)
    runtime.eval().to('cuda')
    pipe=QwenImage21Pipeline.from_pretrained(str(args.model),dtype=torch.bfloat16,local_files_only=True).to('cuda')
    install=(installer or install_native_full_v62)(pipe.transformer,runtime);h,w=sample['target_canvas']['canvas_hw']
    pair=encode_pair(pipe,sample,spec,include_target=False)
    pipe.text_encoder.to('cpu')
    args.output.mkdir(parents=True,exist_ok=False)
    from src.pose_control.qwen21_full.native_v62.observation import DiagnosticsV62
    observer=DiagnosticsV62() if args.diagnostics else None
    sampling={} if args.diagnostics else None
    with torch.no_grad():
        image=generate_native(pipe,runtime,batch,pair,options=options,base_options=base,seed=args.seed,steps=args.steps,poselink_strength=args.poselink_strength,
            observer=observer,sampling_report=sampling,**generation_options)
    if image.size!=(w,h): raise ValueError('Generated image grid differs')
    image.save(args.output/'image.png')
    if observer is not None:
        with (args.output/'diagnostics.json').open('x',encoding='utf8') as f:json.dump({'diagnostics':observer.report(),'sampling':sampling},f,ensure_ascii=False,indent=2)
    with (args.output/'request.json').open('x') as f:
        json.dump({'architecture':architecture,'pose_config':runtime.pose_config.to_dict(),'poselink_strength':args.poselink_strength,'data_profile':sample['data_profile'],'pair':sample['pair_metadata'],
            'controls':asdict(options),'base':asdict(base),'installation':install,'qwen_condition_profile':protocol,'prompt_sha256':prompt_sha,
            'target_rgb_loaded':False,'steps':args.steps,'seed':args.seed,**extra_metadata},f,indent=2)


if __name__=='__main__': main()
