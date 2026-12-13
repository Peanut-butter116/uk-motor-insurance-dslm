import io
import json
import shutil
import tarfile

import pytest

from cloud.d1000.export import sha
from cloud.d2000.checkpoint import inventory, snapshot_delta, apply_delta, ReservationGate, reusable_session
from cloud.d2000.generate import metered_transport


def fixture(tmp_path):
    session = tmp_path/'session'; session.mkdir()
    (session/'baseline').write_text('unchanged original rows')
    (session/'ledger').write_text(json.dumps({'unknown': 'keep', 'reservations': [1]}))
    (session/'cache').mkdir(); (session/'cache/old_reply').write_text('exact old reply')
    original = tmp_path/'original'; shutil.copytree(session, original)
    base = {'format': 1, 'source_commit': 'fixture', 'archive_sha256': 'full-hash',
            'files': inventory(session)}
    anchor = {'dataset': 'fixture', 'version': 12, 'archive_sha256': 'full-hash',
              'manifest_sha256': 'manifest-hash'}
    return session, original, base, anchor


def test_cumulative_delta_restores_exact_latest_state_without_earlier_delta(tmp_path):
    session, original, base, anchor = fixture(tmp_path)
    (session/'ledger').write_text(json.dumps({'unknown': 'keep', 'reservations': [1, 2]}))
    (session/'cache/new_raw_reply').write_text('exact new reply')
    first = snapshot_delta(session, tmp_path/'first', anchor, base)
    assert set(first['files']) == {'ledger', 'cache/new_raw_reply'}
    (session/'new_records').write_text('new row')
    latest = snapshot_delta(session, tmp_path/'latest', anchor, base)
    assert 'cache/new_raw_reply' in latest['files']
    assert 'baseline' not in latest['files']
    restored = tmp_path/'restored'; shutil.copytree(original, restored)
    apply_delta(tmp_path/'latest/checkpoint.bin', latest, base, restored)
    assert inventory(restored) == inventory(session)
    assert json.loads((restored/'ledger').read_text())['unknown'] == 'keep'


def test_deletions_and_nonfull_anchors_fail_closed(tmp_path):
    session, original, base, anchor = fixture(tmp_path)
    (session/'cache/old_reply').unlink()
    with pytest.raises(ValueError, match='deletion'):snapshot_delta(session,tmp_path/'out',anchor,base)
    with pytest.raises(ValueError, match='full checkpoint'):
        snapshot_delta(original,tmp_path/'out',anchor,{**base,'format':2})


def test_corrupt_archive_or_base_inventory_is_not_accepted(tmp_path):
    session, original, base, anchor = fixture(tmp_path)
    (session/'new_records').write_text('row')
    manifest = snapshot_delta(session,tmp_path/'out',anchor,base)
    (original/'baseline').write_text('corrupted original')
    with pytest.raises(ValueError,match='inventory'):
        apply_delta(tmp_path/'out/checkpoint.bin',manifest,base,original)
    with (tmp_path/'out/checkpoint.bin').open('ab') as f:f.write(b'corrupt')
    with pytest.raises(ValueError,match='hash'):
        apply_delta(tmp_path/'out/checkpoint.bin',manifest,base,original)


@pytest.mark.parametrize('name,link', [('../escape',False),('/escape',False),('symlink',True)])
def test_unsafe_delta_members_are_refused(tmp_path,name,link):
    session, original, base, anchor = fixture(tmp_path)
    archive=tmp_path/'bad.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        item=tarfile.TarInfo(name)
        if link:item.type=tarfile.SYMTYPE;item.linkname='../escape';tar.addfile(item)
        else:item.size=1;tar.addfile(item,io.BytesIO(b'x'))
    manifest={'format':2,'base':anchor,'source_commit':'fixture','archive_sha256':sha(archive),'files':{name:'bad'}}
    with pytest.raises(ValueError):apply_delta(archive,manifest,base,original)
    assert not (tmp_path/'escape').exists()


def test_combined_reservation_readback_precedes_each_retry_http(tmp_path):
    order=[]; ledger=[]; state={'generation_requests':0}
    def reserve(quota,ident,tokens,now):
        ledger.append((ident,tokens));order.append('reserve');return len(ledger)-1
    def readback():
        assert state['active']['status']=='assigned' and ledger
        assert state['generation_requests']==len(ledger)
        order.append('readback')
    gate=ReservationGate(reserve,readback)
    def http(values,provider,body):
        order.append('http');return {'usage':{'prompt_tokens':3,'completion_tokens':2}},{}
    transport=metered_transport(http,state,gate.before_dispatch)
    state['active']={'status':'assigned'}
    for i in range(2):
        gate.reserve(None,str(i),50);transport({},'groq',{})
    assert order==['reserve','readback','http']*2
    assert state['usage']['groq']=={'prompt_tokens':6,'completion_tokens':4}
    with pytest.raises(RuntimeError,match='No quota'):transport({},'groq',{})
    assert order.count('http')==2


def test_readback_failure_keeps_reservation_and_never_dispatches():
    ledger=[];calls=[]
    def reserve(*args):ledger.append('unknown-preserved');return 0
    def fail():raise RuntimeError('readback failed')
    gate=ReservationGate(reserve,fail);gate.reserve(None,'request',50)
    transport=metered_transport(lambda *args:calls.append('http'),{'generation_requests':0},gate.before_dispatch)
    with pytest.raises(RuntimeError,match='readback failed'):transport({},'groq',{})
    assert ledger==['unknown-preserved'] and not calls and gate.pending


def reuse_fixture(tmp_path):
    session=tmp_path/'d2000_session_1';session.mkdir()
    path=session/'uk-insurance-QA-data-local/production-v1/d2000_v1/state.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'generation_requests':2,'jobs':{'pending':'retained'}}))
    (session/'baseline').write_text('original unchanged')
    manifest={'format':1,'files':inventory(session)}
    receipt={'checkpoint':{'version':152,'private':True,'readback_verified':True},
             'status':'batch_complete','generation_requests':2,'http_success_responses':2,
             'blocked_providers':{},'quota_wait_until':50}
    return session,path,manifest,receipt


def test_exact_idle_workspace_reuse_preserves_every_file_and_reservation(tmp_path):
    session,path,manifest,receipt=reuse_fixture(tmp_path)
    before=inventory(session)
    assert reusable_session(tmp_path,manifest,receipt,152,now=60)==session
    assert inventory(session)==before
    assert json.loads(path.read_text())['jobs']['pending']=='retained'


def test_workspace_mismatch_falls_back_without_modifying_or_deleting(tmp_path):
    session,path,manifest,receipt=reuse_fixture(tmp_path)
    (session/'baseline').write_text('changed')
    before=inventory(session)
    assert reusable_session(tmp_path,manifest,receipt,152,now=60) is None
    assert inventory(session)==before
    (session/'extra_raw_reply').write_text('must preserve')
    assert reusable_session(tmp_path,manifest,receipt,152,now=60) is None
    assert (session/'extra_raw_reply').exists()


@pytest.mark.parametrize('change', ['unknown','active','quota','version','readback','delta','running'])
def test_workspace_reuse_refuses_unsafe_state(tmp_path,change):
    session,path,manifest,receipt=reuse_fixture(tmp_path)
    if change=='unknown':receipt['http_success_responses']=1
    elif change=='active':
        path.write_text(json.dumps({'generation_requests':2,'active':{'request':'uncertain'}}))
        manifest['files']=inventory(session)
    elif change=='quota':receipt['quota_wait_until']=100
    elif change=='version':receipt['checkpoint']['version']=151
    elif change=='readback':receipt['checkpoint']['readback_verified']=False
    elif change=='delta':manifest['format']=2
    elif change=='running':receipt['status']='running'
    before=inventory(session)
    assert reusable_session(tmp_path,manifest,receipt,152,now=60) is None
    assert inventory(session)==before
