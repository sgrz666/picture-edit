"""Offline w600k_r50 check, using fixed SCRFD reference boxes for one-to-one matching."""
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import onnxruntime as ort
from insightface import model_zoo
from insightface.utils.face_align import norm_crop
from paired_forty import check, file_sha, read, write_json
from src.pose_control.qwen21_full.native_rl.rewards import _iou, _assign


def main(old,root,mayradai_inputs=None):
    out=root/"landmarks"
    out.mkdir()
    lock=read(old/"a/lock.json")
    model=Path("/data/shangguanrz/models/insightface/models/buffalo_l/w600k_r50.onnx")
    detector=next(Path(p) for p in lock["evaluators"] if p.endswith("scrfd_10g_bnkps.onnx"))
    check(file_sha(detector)==lock["evaluators"][str(detector)],"detector")
    check(file_sha(model)=="4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43","w600k")
    write_json(out/"lock.json",{str(p):file_sha(p) for p in (detector,model)})
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    opts.inter_op_num_threads=1
    det=model_zoo.get_model(str(detector),providers=["CPUExecutionProvider"],sess_options=opts)
    det.prepare(ctx_id=-1,input_size=(640,640))
    session=ort.InferenceSession(str(model),sess_options=opts,providers=["CPUExecutionProvider"])

    def embed(img,refs):
        pixels=cv2.imread(str(img))
        boxes,landmarks=det.detect(pixels)
        scores=np.array([[_iou(np.array(b[:4]),p[:4]) for p in boxes] for b in refs])
        result=[]
        for j in _assign(scores,.1):
            if j is None:
                result.append((None,None,None,None))
                continue
            face=norm_crop(pixels,landmark=landmarks[j])
            x=((face[:,:,::-1].astype(np.float32)-127.5)/127.5).transpose(2,0,1)[None]
            vec=session.run(None,{session.get_inputs()[0].name:x})[0][0]
            gray=cv2.cvtColor(face,cv2.COLOR_BGR2GRAY).astype(np.float32)
            lap=gray[:-2,1:-1]+gray[2:,1:-1]+gray[1:-1,:-2]+gray[1:-1,2:]-4*gray[1:-1,1:-1]
            result.append((vec/np.linalg.norm(vec),float(lap.var()),boxes[j].tolist(),landmarks[j]))
        return result

    pending,truth={},{}
    for case,shard,new in [("grass","a","a"),("overlap","b","b"),("open","b","b"),("table","a","a"),("heart","d","a")]:
        (out/case).mkdir()
        boxes=read((mayradai_inputs or root)/"inputs"/case/"check.json")["boxes"]
        src=old/shard/case
        refs=embed(src/"src_image.png",boxes["src_image"])
        truth[case]=embed(src/"tgt_image.png",boxes["tgt_image"])
        check(len(refs)==2 and all(r[0] is not None for r in refs),"source detection")
        if mayradai_inputs:
            for name in ("plain","quality","both"):
                for face in (0,1):
                    arm=f"{name}-f{face}"
                    pending[case,arm]=root/new/case/(arm+".png"),refs,boxes["tgt_image"]
            continue
        for folder,arms in [(src,read(old/shard/"lock.json")["arms"]),
                            (old/"c"/case,[] if shard=="d" else ["weak-body","without-body"]),
                            (root/new/case,["repeat","face-off","face-half","hand-off","global-only"])]:
            for arm in arms:
                pending[case,arm]=folder/(arm+".png"),refs,boxes["tgt_image"]
        pending[case,"target"]=src/"tgt_image.png",refs,boxes["tgt_image"]
        for mode in ("repeat","face-off"):
            pending[case,mode+"43"]=root/"confirm"/case/(mode+".png"),refs,boxes["tgt_image"]
    deadline=time.monotonic()+5400
    while pending and time.monotonic()<deadline:
        for (case,arm),(path,refs,boxes) in list(pending.items()):
            if arm!="target":
                rec=path.with_suffix(".json")
                if not rec.exists() or time.time()-rec.stat().st_mtime<2:
                    continue
                check(file_sha(path)==read(rec)["sha256"],"image digest")
            found=embed(path,boxes)
            rows=[dict(score=float(refs[i][0]@v) if v is not None else None,
                       cross=float(refs[1-i][0]@v) if v is not None else None,
                       sharpness=sharp,box=box,
                       nme=float(np.linalg.norm(lm-truth[case][i][3],axis=1).mean() /
                            max(1.,np.hypot(boxes[i][2]-boxes[i][0],boxes[i][3]-boxes[i][1])))
                       if lm is not None and truth[case][i][3] is not None else None)
                  for i,(v,sharp,box,lm) in enumerate(found)]
            write_json(out/case/(arm+".json"),dict(sha256=file_sha(path),rows=rows))
            del pending[case,arm]
            print(case,arm,[r["score"] for r in rows],flush=True)
        if pending:
            time.sleep(12)
    check(not pending,"incomplete scoring")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
