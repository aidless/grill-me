"""
grill-me 的 HTTP 服务。纯标准库，不装依赖，直接跑。

  python3 server.py            # 默认 http://127.0.0.1:8765

接口：
  POST /api/start   {jd, resume}          -> {session, plan, question, snapshot}
  POST /api/answer  {session, answer}     -> {question, verdict, trigger, scores, done, snapshot}
  POST /api/report  {session}             -> {summary, report, grades, transcript}
  GET  /                                   -> 前端单页
"""

import json
import os
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import engine

SESSIONS = {}
SESSION_LOCK = threading.Lock()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")


class Handler(BaseHTTPRequestHandler):
    server_version = "grill-me/0.1"

    # -- 工具方法 -----------------------------------------------------------
    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path, content_type):
        if not os.path.exists(path):
            self._send_json({"error": "not found"}, 404)
            return
        with open(path, "rb") as handle:
            body = handle.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            return {}

    def log_message(self, fmt, *args):
        # 只留错误，别把每轮问答刷到终端上
        if args and str(args[0]).startswith(("4", "5")):
            print("[http]", fmt % args)

    # -- 路由 ---------------------------------------------------------------
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send_file(os.path.join(WEB_DIR, "index.html"), "text/html; charset=utf-8")
        elif self.path == "/api/health":
            self._send_json({"ok": True, "model": engine.MODEL, "sessions": len(SESSIONS)})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        data = self._read_json()

        if self.path == "/api/start":
            jd = (data.get("jd") or "").strip()
            resume = (data.get("resume") or "").strip()
            if not jd or not resume:
                self._send_json({"error": "jd 和 resume 都不能为空"}, 400)
                return
            try:
                session = engine.InterviewSession(
                    jd,
                    resume,
                    max_turns=int(data.get("max_turns") or 12),
                )
                question = session.start()
            except Exception as error:  # noqa: BLE001
                self._send_json({"error": f"开局失败: {error}"}, 500)
                return

            session_id = uuid.uuid4().hex[:12]
            with SESSION_LOCK:
                SESSIONS[session_id] = session

            self._send_json(
                {
                    "session": session_id,
                    "plan": session.plan,
                    "question": question,
                    "snapshot": session.snapshot(),
                }
            )
            return

        if self.path == "/api/answer":
            session = SESSIONS.get(data.get("session"))
            if not session:
                self._send_json({"error": "会话不存在或已过期"}, 404)
                return
            answer = (data.get("answer") or "").strip()
            if not answer:
                self._send_json({"error": "回答不能为空"}, 400)
                return
            try:
                step = session.step(answer)
            except Exception as error:  # noqa: BLE001
                self._send_json({"error": f"推进失败: {error}"}, 500)
                return
            step["snapshot"] = session.snapshot()
            self._send_json(step)
            return

        if self.path == "/api/report":
            session = SESSIONS.get(data.get("session"))
            if not session:
                self._send_json({"error": "会话不存在或已过期"}, 404)
                return
            try:
                result = session.report()
            except Exception as error:  # noqa: BLE001
                self._send_json({"error": f"结算失败: {error}"}, 500)
                return
            self._send_json(result)
            return

        self._send_json({"error": "not found"}, 404)


def main():
    port = int(os.environ.get("GRILL_PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"grill-me 已启动：http://127.0.0.1:{port}  （模型 {engine.MODEL}）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n退出")


if __name__ == "__main__":
    main()