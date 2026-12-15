import os
from types import SimpleNamespace

import pytest
import resume_48 as job


@pytest.mark.parametrize('good', ['direct','server','shared','desktop',None])
def test_order_and_proxy_restoration(monkeypatch,good):
    monkeypatch.setattr(job,'verify_binary',lambda p:None)
    monkeypatch.setattr(job,'routes',lambda:iter([('direct',None),('server','a'),('shared','b'),('desktop','c')]))
    for k in job.keys:
        monkeypatch.setenv(k,'before')
    sequence=[]
    def probe(args, **kwargs):
        proxy=os.getenv('HTTPS_PROXY')
        selected={None:'direct','a':'server','b':'shared','c':'desktop'}[proxy]
        if args[0]=='curl':
            if selected not in sequence:
                sequence.append(selected)
            assert os.getenv('ALL_PROXY') is None
            return SimpleNamespace(returncode=0,stdout=b'404')
        return SimpleNamespace(returncode=0,stdout=b'model  abc' if selected==good else b'other')
    monkeypatch.setattr(job.subprocess,'run',probe)
    result=job.available('model')
    order=['direct','server','shared','desktop']
    assert sequence==(order[:order.index(good)+1] if good else order)
    assert (result[0] if result else None)==good
    assert all(os.getenv(k)=='before' for k in job.keys)


def test_network_context_restored_on_failure(monkeypatch):
    monkeypatch.delenv('HTTPS_PROXY',raising=False)
    with pytest.raises(RuntimeError):
        with job.network('temporary'):
            assert os.getenv('HTTPS_PROXY')=='temporary'
            raise RuntimeError()
    assert 'HTTPS_PROXY' not in os.environ


def test_reject_writable_parent(tmp_path):
    binary=tmp_path/'agy'
    binary.write_text('stub')
    binary.chmod(0o555)
    with pytest.raises(RuntimeError,match='read-only'):
        job.verify_binary(binary)


def test_numeric_refresh_survives_route_outage(monkeypatch):
    runner=job.RoutingRunner(model='gemini-4-hydrogen-high',reasoning_effort='high')
    runner.chosen=('shared','old')
    routes=iter([None,('server','fresh')])
    monkeypatch.setattr(job,'available',lambda *args,**kwargs: next(routes))
    monkeypatch.setattr(job.GroupCLIRunner,'numeric_patch',lambda self,issues:os.environ['HTTPS_PROXY'])
    with pytest.raises(job.BackendError,match='network'):
        runner.numeric_patch({})
    assert runner.numeric_patch({})=='fresh'


def test_no_desktop_dependency(monkeypatch,tmp_path):
    monkeypatch.setattr(job,'profile',tmp_path/'absent')
    assert 'desktop' not in dict(job.routes())
