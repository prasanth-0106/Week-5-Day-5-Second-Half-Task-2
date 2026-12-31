import asyncio, json
import httpx, pytest
from fastapi.testclient import TestClient
from backend.main import config, create_app, stream_llm

A, B = {"X-API-Key": "a"}, {"X-API-Key": "b"}

async def fake(cfg, messages):
    yield "Hel"
    yield "lo"
    yield {"prompt_tokens": 10, "completion_tokens": 2}

async def broken(cfg, messages):
    raise RuntimeError("down")
    yield

def make(tmp_path, llm=fake, **over):
    cfg = config(api_keys="a,b", db=str(tmp_path / "t.db"), mock=False, **over)
    return TestClient(create_app(cfg, llm))

def new(c):
    return c.post("/sessions", headers=A).json()["id"]

def say(c, sid, headers=A):
    return c.post(f"/sessions/{sid}/chat", headers=headers, json={"content": "hi"})

def test_auth(tmp_path):
    c = make(tmp_path)
    assert c.get("/health").status_code == 200
    assert c.get("/sessions").status_code == 401
    assert c.get("/sessions", headers={"X-API-Key": "x"}).status_code == 401

def test_session_isolation(tmp_path):
    c = make(tmp_path)
    sid = new(c)
    assert c.get("/sessions", headers=B).json() == []
    assert c.get(f"/sessions/{sid}/messages", headers=B).status_code == 404
    assert say(c, sid, B).status_code == 404

def test_rate_limit(tmp_path):
    c = make(tmp_path, rate_limit=1)
    sid = new(c)
    assert say(c, sid).status_code == 200
    r = say(c, sid)
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0

def test_streaming_history_usage(tmp_path):
    c = make(tmp_path, price_in=1, price_out=1)
    sid = new(c)
    body = say(c, sid).text
    assert '"delta": "Hel"' in body and '"done": true' in body
    history = c.get(f"/sessions/{sid}/messages", headers=A).json()
    assert [m["content"] for m in history] == ["hi", "Hello"]
    u = c.get("/usage", headers=A).json()
    assert (u["requests"], u["tokens_in"], u["cost_usd"]) == (1, 10, 0.000012)

def test_llm_down(tmp_path):
    c = make(tmp_path, llm=broken)
    assert "unavailable" in say(c, new(c)).text

def collect(cfg, transport=None):
    async def run():
        return [p async for p in stream_llm(cfg, [{"role": "user", "content": "hi"}], transport)]
    return asyncio.run(run())

def test_provider_parsing():
    lines = [{"choices": [{"delta": {"content": "Yo"}}]}, {"choices": [], "usage": {"prompt_tokens": 1}}]
    text = "".join(f"data: {json.dumps(x)}\n\n" for x in lines) + "data: [DONE]\n\n"
    t = httpx.MockTransport(lambda r: httpx.Response(200, text=text))
    assert collect(config(mock=False), t) == ["Yo", {"prompt_tokens": 1}]

def test_provider_error():
    t = httpx.MockTransport(lambda r: httpx.Response(500))
    with pytest.raises(httpx.HTTPStatusError):
        collect(config(mock=False), t)

def test_mock_mode():
    assert "".join(collect(config(mock=True))).startswith("Mock reply")
