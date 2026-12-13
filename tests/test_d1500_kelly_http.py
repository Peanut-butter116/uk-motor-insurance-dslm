import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import urllib.error
import pytest
from cloud.d2000 import kelly_http as h

class SafeError(Exception):pass
class Pause(Exception):
    def __init__(self,p,until):self.provider=p;self.until=until
P=SimpleNamespace(SafeAPIError=SafeError,QuotaPause=Pause,retry_after=lambda headers:123)
B={'model':'grok-4.6','messages':[{'role':'user','content':'synthetic fixture'}],
   'temperature':0,'max_tokens':4096,'stream':False,'response_format':{'type':'json_object'}}


def setup(monkeypatch,result=None,error=None):
    calls=[]
    monkeypatch.setattr(h,'cloud_root',lambda p:Path('/content/d2000'))
    class Reply:
        headers={'x-request-id':'fixture-response'}
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def read(self):return json.dumps(result).encode()
    class Opener:
        def open(self,req,timeout):
            calls.append((req,timeout))
            if error:raise error
            return Reply()
    monkeypatch.setattr(h.urllib.request,'build_opener',lambda handler:Opener())
    return calls


def test_success_preserves_original_body_and_single_call(tmp_path,monkeypatch):
    raw={'choices':[],'usage':{'total_tokens':1}}
    calls=setup(monkeypatch,result=raw)
    result,headers=h.complete({'KELLY_API_KEY':'fixture-secret'},B,tmp_path,'a'*64,P)
    assert result==raw and len(calls)==1 and calls[0][1]==300
    assert json.loads(calls[0][0].data)==B
    assert calls[0][0].full_url=='https://ai.kelly.cloud/v1/chat/completions'
    assert not list(tmp_path.iterdir())


def test_502_preserves_exact_bytes_and_never_retries(tmp_path,monkeypatch):
    body=b'{"error":{"message":"synthetic gateway failure"}}\n'
    calls=setup(monkeypatch,error=urllib.error.HTTPError('https://fixture',502,'Bad Gateway',
        {'x-request-id':'fixture-id','Authorization':'do-not-record'},io.BytesIO(body)))
    with pytest.raises(SafeError):h.complete({'KELLY_API_KEY':'fixture-secret'},B,tmp_path,'a'*64,P)
    assert len(calls)==1 and (tmp_path/('a'*64+'.http_error.bin')).read_bytes()==body
    metadata=json.loads((tmp_path/('a'*64+'.http_error.json')).read_text())
    assert metadata['raw_response_sha256']==hashlib.sha256(body).hexdigest()
    assert metadata['retry_authorised'] is False and metadata['headers']=={'x-request-id':'fixture-id'}
    assert (tmp_path/('a'*64+'.http_error.bin')).stat().st_mode & 0o777==0o600


def test_429_persists_response_before_original_pause(tmp_path,monkeypatch):
    setup(monkeypatch,error=urllib.error.HTTPError('https://fixture',429,'limited',{'Retry-After':'12'},io.BytesIO(b'limited')))
    with pytest.raises(Pause) as e:h.complete({'KELLY_API_KEY':'fixture-secret'},B,tmp_path,'b'*64,P)
    assert e.value.until==123 and (tmp_path/('b'*64+'.http_error.bin')).exists()


def test_no_reply_does_not_invent_a_raw_response(tmp_path,monkeypatch):
    calls=setup(monkeypatch,error=urllib.error.URLError('synthetic no response'))
    with pytest.raises(SafeError):h.complete({'KELLY_API_KEY':'fixture-secret'},B,tmp_path,'c'*64,P)
    assert len(calls)==1 and not list(tmp_path.iterdir())


def test_secret_echo_is_not_written_to_checkpoint(tmp_path,monkeypatch):
    setup(monkeypatch,error=urllib.error.HTTPError('https://fixture',502,'bad',{},io.BytesIO(b'fixture-secret')))
    with pytest.raises(SafeError):h.complete({'KELLY_API_KEY':'fixture-secret'},B,tmp_path,'d'*64,P)
    assert not (tmp_path/('d'*64+'.http_error.bin')).exists()
    text=(tmp_path/('d'*64+'.http_error.json')).read_text()
    assert 'fixture-secret' not in text and json.loads(text)['secret_echo_blocked'] is True


def test_wrong_model_is_rejected_before_any_network(tmp_path,monkeypatch):
    calls=setup(monkeypatch,result={})
    with pytest.raises(RuntimeError):h.complete({'KELLY_API_KEY':'fixture-secret'},{**B,'model':'other'},tmp_path,'e'*64,P)
    assert calls==[]


def test_explicit_kaggle_route_still_checks_hosted_runtime(tmp_path,monkeypatch):
    calls=setup(monkeypatch,result={'usage':{}})
    checked=[]
    monkeypatch.setenv('D2000_CLOUD_PLATFORM','kaggle')
    monkeypatch.setattr(h,'cloud_root',lambda platform:checked.append(platform))
    h.complete({'KELLY_API_KEY':'fixture-secret'},B,tmp_path,'c'*64,P)
    assert checked==['kaggle'] and len(calls)==1
