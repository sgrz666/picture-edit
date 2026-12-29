import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
pytest.importorskip("human_pairs20_runner")
import human100 as h


def test_coverage():
    ids,t=h.plan()
    assert set(ids)-set(h.schedule()[1])=={i for i,q,a in t.values()}
    assert len(t)==480
    for win in (False,True):
        p=h.assigned(t,win)
        assert len(p)==240
        assert all(p[n][0:2]==p[n+1][0:2] and p[n][2]!=p[n+1][2] for n in p if n%2)
        assert all(sum(k[1:]==(q,"A") for n,k in p.items() if n%2)==15 for q in ("q1","q2","q3","q4"))
        done=set()
        while len(done)<240:
            wave=h.next_wave(p,done,8)
            assert wave and len({h.batch(n) for n in sum(wave,[])})==1
            done.update(sum(wave,[]))
        assert done==set(p)


def test_resume(tmp_path):
    db=tmp_path/"ledger"
    h.Ledger(db).db.close()
    ledger=h.Reservation(db)
    tasks=h.assigned(h.plan()[1],h.WIN)
    n=min(tasks)
    with pytest.raises(ValueError):
        ledger.begin(h.batch(n),n+1)
    assert ledger.begin(h.batch(n),n)==1
    with pytest.raises(ValueError):
        ledger.begin(h.batch(n),n)
    ledger.finish({"execution_seq":n,"attempt":1},[],"scored")
    assert h.next_wave(tasks,{n},1)==[[n+1]]
    assert ledger.begin(h.batch(n),n+1)==1
    ledger.db.close()
