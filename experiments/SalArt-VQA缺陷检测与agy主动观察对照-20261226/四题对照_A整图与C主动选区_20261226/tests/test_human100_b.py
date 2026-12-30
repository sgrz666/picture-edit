"""Offline checks for fixed windows, evidence and pairwise scoring."""
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
pytest.importorskip("human_pairs20_runner",reason="Requires the frozen local runtime")
import human100_b as b
from human100_abc import compute


def test_fixed_views_no_oracle_or_arm():
    ids,_=b.h.plan()
    assert len(ids)==100
    for i in ids:
        pair=b.select_arm_b_windows(i)
        assert len(set(pair))==2 and set(pair)<=set(range(1,10))
        for q in ("q1","q2","q3","q4"):
            p=b.fixed_prompt(i,q,{"prompts":{"system_prompt":"Inspect",q+"_prompt":"the right arm appears"}},Path("/ws"))
            paths=[p.index("img_full.png")]+[p.index(f"img_w{w}.png") for w in pair]
            assert paths==sorted(paths) and p.count(".png")==3
            assert i not in p and "Arm B" not in p
            assert p.endswith("[Question]\nthe right arm appears")
            assert b.HIGH_RESOLUTION_INSTRUCTION in p


@pytest.mark.parametrize("windows,seq,count,ok",[
    ([3,7],True,3,True),([7,3],True,3,False),([3,7],False,3,False),
    ([3,3],True,3,False),([3,7],True,2,False)])
def test_strict_order(windows,seq,count,ok):
    trace=SimpleNamespace(observed_windows=windows,sequential_verified=seq,read_events=[None]*count)
    assert b.check_order(trace,[3,7])==ok


def test_pair_direction_and_denominators():
    data=b.read_json(b.h.DATA/"private/ac4_answer_map.json")["by_anon_id"]
    ids=b.h.plan()[0]
    records=[]
    for i in ids:
        for q in ("q1","q2","q3","q4"):
            gold=data[i][q+"_answer"]
            if not gold:
                continue
            for a in "ABC":
                pred="no" if q=="q1" and a=="B" else gold
                records.append(dict(anon_id=i,question_id=q,arm=a,is_valid=True,final_answer=pred,
                                    session_sha256=f"{i}{q}{a}",observed_windows=[1,2] if a!="A" else []))
    m=compute(records,data,ids)
    assert len(records)==1140
    assert m["comparisons"]["BC"]["metrics"]["artifact_q1"]["diff_right_minus_left"]==1
    assert m["comparisons"]["AB"]["metrics"]["artifact_all4"]["diff_right_minus_left"]==-1
    assert m["comparisons"]["AC"]["metrics"]["overall_q1"]["total"]==80
    assert m["comparisons"]["AC"]["metrics"]["overall_q3"]["total"]==100
    assert m["comparisons"]["BC"]["paired_q4"]["pairs_total"]==20
