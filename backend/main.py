import asyncio, hashlib, json, os, sqlite3, time, uuid
from collections import defaultdict, deque
from contextlib import closing

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


def config(**over):
    e = os.getenv
    cfg = dict(
        api_keys=e("API_KEYS", ""), db=e("DB_PATH", "chat.db"),
        origins=e("CORS_ORIGINS", "http://localhost:5500"),
        rate_limit=int(e("RATE_LIMIT", "5")), mock=e("MOCK_LLM", "0") == "1",
        llm_key=e("LLM_API_KEY", ""), base=e("LLM_BASE_URL", "https://api.openai.com/v1"),
        model=e("LLM_MODEL", "gpt-4o-mini"), max_tokens=int(e("MAX_OUTPUT_TOKENS", "500")),
        history=int(e("MAX_HISTORY", "10")),
        price_in=float(e("PRICE_IN_PER_1M", "0")), price_out=float(e("PRICE_OUT_PER_1M", "0")))
    return {**cfg, **over}


async def stream_llm(cfg, messages, transport=None):
    """Yields text pieces (str), then possibly a usage dict."""
    if cfg["mock"]:
        for word in f"Mock reply to: {messages[-1]['content']}".split():
            await asyncio.sleep(0.15)
            yield word + " "
        return
    body = {"model": cfg["model"], "messages": messages, "stream": True,
            "max_tokens": cfg["max_tokens"], "stream_options": {"include_usage": True}}
    async with httpx.AsyncClient(timeout=30, transport=transport) as client:
        async with client.stream("POST", cfg["base"] + "/chat/completions", json=body,
                                 headers={"Authorization": f"Bearer {cfg['llm_key']}"}) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                data = json.loads(line[6:])
                if data.get("choices"):
                    text = data["choices"][0].get("delta", {}).get("content")
                    if text:
                        yield text
                if data.get("usage"):
                    yield data["usage"]


class Message(BaseModel):
    content: str = Field(min_length=1, max_length=4000)


def create_app(cfg=None, llm=stream_llm):
    cfg = cfg or config()
    keys = {k.strip() for k in cfg["api_keys"].split(",") if k.strip()}
    hits = defaultdict(deque)
    app = FastAPI(title="AI Chat")
    app.add_middleware(CORSMiddleware, allow_origins=cfg["origins"].split(","),
                       allow_methods=["GET", "POST"], allow_headers=["X-API-Key", "Content-Type"],
                       expose_headers=["Retry-After"])

    def query(sql, *args):
        with closing(sqlite3.connect(cfg["db"])) as con, con:
            con.row_factory = sqlite3.Row
            return [dict(r) for r in con.execute(sql, args).fetchall()]

    query("CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, owner TEXT, title TEXT, created REAL)")
    query("CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, session TEXT, role TEXT, content TEXT)")
    query("CREATE TABLE IF NOT EXISTS usage(owner TEXT, tokens_in INT, tokens_out INT)")

    def auth(x_api_key: str = Header("")):
        if x_api_key not in keys:
            raise HTTPException(401, "Invalid or missing API key")
        return hashlib.sha256(x_api_key.encode()).hexdigest()

    def own(sid, owner):
        if not query("SELECT 1 FROM sessions WHERE id=? AND owner=?", sid, owner):
            raise HTTPException(404, "Session not found")

    def limit(owner: str = Depends(auth)):
        now, q = time.monotonic(), hits[owner]
        while q and now - q[0] >= 60:
            q.popleft()
        if len(q) >= cfg["rate_limit"]:
            wait = int(60 - (now - q[0])) + 1
            raise HTTPException(429, "Rate limit reached", headers={"Retry-After": str(wait)})
        q.append(now)
        return owner

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/sessions", status_code=201)
    def new_session(owner: str = Depends(auth)):
        sid = uuid.uuid4().hex
        query("INSERT INTO sessions VALUES(?,?,?,?)", sid, owner, "New chat", time.time())
        return {"id": sid, "title": "New chat"}

    @app.get("/sessions")
    def sessions(owner: str = Depends(auth)):
        return query("SELECT id, title FROM sessions WHERE owner=? ORDER BY created DESC", owner)

    @app.get("/sessions/{sid}/messages")
    def messages(sid: str, owner: str = Depends(auth)):
        own(sid, owner)
        return query("SELECT role, content FROM messages WHERE session=? ORDER BY id", sid)

    @app.post("/sessions/{sid}/chat")
    async def chat(sid: str, msg: Message, owner: str = Depends(limit)):
        own(sid, owner)
        add = "INSERT INTO messages(session, role, content) VALUES(?,?,?)"
        query(add, sid, "user", msg.content)
        query("UPDATE sessions SET title=? WHERE id=? AND title='New chat'", msg.content[:40], sid)
        history = messages(sid, owner)[-cfg["history"]:]

        async def events():
            reply, usage = "", None
            try:
                async for piece in llm(cfg, history):
                    if isinstance(piece, dict):
                        usage = piece
                    else:
                        reply += piece
                        yield f"data: {json.dumps({'delta': piece})}\n\n"
                yield 'data: {"done": true}\n\n'
            except Exception:
                yield 'data: {"error": "The AI service is unavailable. Try again shortly."}\n\n'
            finally:  # also runs when the user presses Stop
                if reply:
                    query(add, sid, "assistant", reply)
                    # about 4 characters per token when the provider sends no usage
                    u = usage or {"prompt_tokens": sum(len(m["content"]) for m in history) // 4,
                                  "completion_tokens": len(reply) // 4}
                    query("INSERT INTO usage VALUES(?,?,?)", owner,
                          u["prompt_tokens"], u["completion_tokens"])

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    @app.get("/usage")
    def report(owner: str = Depends(auth)):
        r = query("SELECT COUNT(*) requests, COALESCE(SUM(tokens_in),0) tokens_in, "
                  "COALESCE(SUM(tokens_out),0) tokens_out FROM usage WHERE owner=?", owner)[0]
        r["cost_usd"] = round((r["tokens_in"] * cfg["price_in"] +
                               r["tokens_out"] * cfg["price_out"]) / 1e6, 6)
        return r

    return app
