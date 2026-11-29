#!/usr/bin/env python3
"""Kaggle agent: mount dataset, merge GGUF shards, run llama-server + gateway + cloudflared.

Pushed as a private Kaggle script kernel. One kernel = one 12 h session.
"""
import glob
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ---------------------------------------------------------------- config
DATASET = "/kaggle/input/qwen36-35b-a3b-mtp-q4k"
API_KEY = "sk-kg-PLACEHOLDER"
TUNNEL_TOKEN = "PLACEHOLDER"
ALIAS = "qwen3.6-35b-a3b"
LLAMA_PORT = 18080
GW_PORT = 8080
SESSION_SECONDS = int(11.75 * 3600)
MODEL_FILE = "/tmp/model.gguf"

HF_REPO = "huihui-ai/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-MTP-GGUF"
HF_FILE = "Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-ggml-model-Q4_K.gguf"
GH_BASE = "https://github.com/ggml-org/llama.cpp/releases/download/b12816"
LL_TAR = "llama-b12816-bin-ubuntu-cuda-12.8-x64.tar.gz"
CU_TAR = "cudart-llama-b12816-bin-ubuntu-cuda-12.8-x64.tar.gz"

LL_DIR = "/tmp/llama"
CF_BIN = "/tmp/cloudflared"
CF_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"

WORK_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") and os.access("/kaggle/working", os.W_OK) else "/tmp"
LOG_PATH = os.path.join(WORK_DIR, "agent.log")
LLAMA_LOG_PATH = os.path.join(WORK_DIR, "llama.log")
CF_LOG_PATH = os.path.join(WORK_DIR, "cf.log")


def _open_log(path):
    try:
        return open(path, "a", buffering=1)
    except OSError:
        return open("/tmp/" + os.path.basename(path), "a", buffering=1)


LOG = _open_log(LOG_PATH)
LLAMA_LOG = _open_log(LLAMA_LOG_PATH)
CF_LOG = _open_log(CF_LOG_PATH)


def tail(path, n=40):
    try:
        with open(path, "r", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError as e:
        return "<no %s: %s>" % (path, e)


def log(*a):
    msg = "%s %s" % (time.strftime("%H:%M:%S"), " ".join(str(x) for x in a))
    print(msg, flush=True)
    LOG.write(msg + "\n")


def run(cmd, env=None, check=True):
    log("+", " ".join(cmd))
    return subprocess.run(cmd, env=env, check=check)


# ---------------------------------------------------------------- boot: bins + model
def find_libdirs():
    dirs = set()
    for p in glob.glob(LL_DIR + "/**/*.so*", recursive=True):
        dirs.add(os.path.dirname(p))
    # cudart runtime libs from the dataset (libcublas/libcudart), never llama libs from read-only input
    for pat in ("/**/libcublasLt.so*", "/**/libcublas.so*", "/**/libcudart.so*"):
        for p in glob.glob(DATASET + pat, recursive=True):
            dirs.add(os.path.dirname(p))
    return sorted(dirs)


def repair_so(d):
    """Kaggle dataset may drop symlinks, leaving 0-byte .so placeholders."""
    for p in glob.glob(d + "/*"):
        if not os.path.isfile(p) or os.path.getsize(p) or ".so" not in os.path.basename(p):
            continue
        cands = [q for q in glob.glob(p + ".*") if os.path.isfile(q) and os.path.getsize(q) > 0]
        if cands:
            target = os.path.basename(sorted(cands, key=len)[0])
            try:
                os.remove(p)
                os.symlink(target, p)
                log("relink", os.path.basename(p), "->", target)
            except OSError as e:
                log("relink failed", p, e)


def prepare():
    global LL_DIR, MODEL_FILE
    os.makedirs(LL_DIR, exist_ok=True)
    ds_servers = glob.glob(DATASET + "/**/llama-server", recursive=True)
    if ds_servers:
        src = os.path.dirname(ds_servers[0])
        log("copy dataset llama binaries:", src)
        shutil.rmtree(LL_DIR, ignore_errors=True)
        os.makedirs(LL_DIR)
        run(["cp", "-rL", src + "/.", LL_DIR + "/"])
        repair_so(LL_DIR)
    else:
        tars = sorted(glob.glob(DATASET + "/*.tar.gz"))
        if not tars:
            tars = ["/tmp/" + LL_TAR, "/tmp/" + CU_TAR]
            for tar, name in zip(tars, (LL_TAR, CU_TAR)):
                if not os.path.exists(tar) or os.path.getsize(tar) < 100_000_000:
                    run(["curl", "-L", "--fail", "--retry", "10", "-C", "-", "-o", tar, GH_BASE + "/" + name])
        for tar in tars:
            log("extract", tar)
            run(["tar", "-xzf", tar, "-C", LL_DIR])

    libdirs = find_libdirs()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(libdirs + [env.get("LD_LIBRARY_PATH", "")]).strip(":")
    log("libdirs:", libdirs)

    split = glob.glob(LL_DIR + "/**/llama-gguf-split", recursive=True)[0]
    server = glob.glob(LL_DIR + "/**/llama-server", recursive=True)[0]
    for b in (split, server):
        os.chmod(b, 0o755)

    shards = sorted(glob.glob(DATASET + "/model-*.gguf"))
    if shards:
        log("shards:", [os.path.basename(s) for s in shards])
        # llama.cpp can load a split GGUF directly from its first shard: no 20 GB merge copy needed
        MODEL_FILE = shards[0]
        log("direct split-GGUF load:", MODEL_FILE, os.path.getsize(MODEL_FILE))
    else:
        log("no dataset shards; download from HF instead")
        if not os.path.exists(MODEL_FILE) or os.path.getsize(MODEL_FILE) < 20_000_000_000:
            run(["curl", "-L", "--fail", "--retry", "10", "-C", "-", "-o", MODEL_FILE,
                 "https://huggingface.co/%s/resolve/main/%s?download=true" % (HF_REPO, HF_FILE)])
    log("model bytes", os.path.getsize(MODEL_FILE))
    return server, env


# ---------------------------------------------------------------- llama supervisor
class Llama:
    def __init__(self, server, env):
        self.server, self.env = server, env
        self.proc = None
        self.lock = threading.Lock()

    def cmd(self):
        return [
            self.server, "-m", MODEL_FILE, "--alias", ALIAS,
            "-ngl", "99", "--split-mode", "layer",
            "-c", "65536", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
            "-b", "2048", "-ub", "512", "-fa", "on", "--jinja",
            "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
            "--metrics", "--reasoning-budget", "4096",
        ]

    def start(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return
            self.proc = subprocess.Popen(
                self.cmd(), env=self.env, stdout=LLAMA_LOG, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log("start llama-server pid=", self.proc.pid)
            log("cmd:", " ".join(self.cmd()))

    def alive(self):
        try:
            c = http.client.HTTPConnection("127.0.0.1", LLAMA_PORT, timeout=3)
            c.request("GET", "/health")
            return c.getresponse().status == 200
        except Exception:
            return False

    def wait_ready(self, timeout=1200):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.alive():
                log("llama ready in %.1fs" % (time.time() - t0))
                return True
            if self.proc and self.proc.poll() is not None:
                log("llama exited rc=", self.proc.returncode)
                return False
            time.sleep(3)
        log("llama not ready before timeout")
        return False

    def restart(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self.proc.pid), 15)
                except Exception:
                    pass
                time.sleep(3)
        self.start()
        self.wait_ready()


# ---------------------------------------------------------------- gateway
class ResponseStore:
    def __init__(self, ttl=6 * 3600, cap=500):
        self.ttl, self.cap = ttl, cap
        self.data = {}
        self.lock = threading.Lock()

    def get(self, rid):
        with self.lock:
            v = self.data.get(rid)
            if not v:
                return []
            ts, items = v
            if time.time() - ts > self.ttl:
                self.data.pop(rid, None)
                return []
            return list(items)

    def put(self, rid, items):
        with self.lock:
            self.data[rid] = (time.time(), list(items))
            while len(self.data) > self.cap:
                self.data.pop(next(iter(self.data)))


STORE = ResponseStore()


def text_of(content):
    if isinstance(content, str):
        return content
    out = []
    if isinstance(content, list):
        for c in content:
            if isinstance(c, dict):
                if c.get("type") in ("input_text", "output_text", "text"):
                    out.append(c.get("text", ""))
                elif c.get("type") == "message":
                    out.append(text_of(c.get("content")))
    return "".join(out)


def input_to_messages(inp):
    if isinstance(inp, str):
        return [{"role": "user", "content": inp}]
    msgs = []
    for it in inp or []:
        if isinstance(it, str):
            msgs.append({"role": "user", "content": it})
        elif isinstance(it, dict) and it.get("role"):
            msgs.append({"role": it["role"], "content": text_of(it.get("content"))})
    return msgs


def to_resp_items(msgs):
    """Chat messages -> Responses-API input items (llama-server requires a type on every item)."""
    items = []
    for m in msgs or []:
        role = m.get("role", "user")
        text = text_of(m.get("content"))
        typ = "output_text" if role == "assistant" else "input_text"
        items.append({"type": "message", "role": role, "content": [{"type": typ, "text": text}]})
    return items


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    # -- helpers
    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")

    def send_json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.cors()
        self.end_headers()
        try:
            self.wfile.write(data)
        except Exception:
            pass

    def auth_ok(self):
        if not API_KEY:
            return True
        a = self.headers.get("Authorization", "")
        k = self.headers.get("x-api-key", "")
        return a == "Bearer " + API_KEY or k == API_KEY

    def read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def llama_request(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", LLAMA_PORT, timeout=600)
        h = {"Content-Type": "application/json"}
        if self.headers.get("Accept"):
            h["Accept"] = self.headers["Accept"]
        c.request(method, path, body=body, headers=h)
        return c, c.getresponse()

    # -- routes
    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/v1"):
            return self.send_json(200, {
                "service": "kaggle-llm-gateway",
                "endpoints": ["/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/models"],
                "alias": ALIAS,
            })
        if path == "/health":
            ok = False
            try:
                c = http.client.HTTPConnection("127.0.0.1", LLAMA_PORT, timeout=3)
                c.request("GET", "/health")
                ok = c.getresponse().status == 200
            except Exception:
                pass
            return self.send_json(200 if ok else 503, {"status": "ok" if ok else "llama_down", "alias": ALIAS})
        if not self.auth_ok():
            return self.send_json(401, {"error": {"message": "invalid api key"}})
        if path in ("/v1/models", "/models"):
            try:
                _, r = self.llama_request("GET", path)
                data = r.read()
                self.send_response(r.status)
                self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(data)))
                self.cors()
                self.end_headers()
                self.wfile.write(data)
            except Exception as e:
                self.send_json(502, {"error": {"message": str(e)}})
            return
        self.send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        path = self.path.split("?")[0]
        if not self.auth_ok():
            return self.send_json(401, {"error": {"message": "invalid api key"}})
        raw = self.read_body()
        try:
            body = json.loads(raw) if raw else {}
        except Exception:
            return self.send_json(400, {"error": {"message": "bad json"}})

        # 默认关闭 thinking；显式 thinking.enabled / reasoning 才开启
        want_think = False
        th = body.get("thinking")
        if isinstance(th, dict) and th.get("type") == "enabled":
            want_think = True
        if body.get("reasoning") not in (None, False):
            want_think = True
        ctk = body.get("chat_template_kwargs") or {}
        ctk.setdefault("enable_thinking", want_think)
        body["chat_template_kwargs"] = ctk

        # Responses: replay previous_response_id from memory
        prior_msgs, new_msgs = [], []
        if path in ("/v1/responses", "/responses"):
            prev = body.pop("previous_response_id", None)
            new_msgs = input_to_messages(body.get("input"))
            prior_msgs = STORE.get(prev) if prev else []
            body["input"] = to_resp_items(prior_msgs + new_msgs)

        payload = json.dumps(body).encode()
        stream_req = bool(body.get("stream"))
        try:
            _, r = self.llama_request("POST", path, payload)
        except Exception as e:
            return self.send_json(502, {"error": {"message": "llama unreachable: " + str(e)}})

        ct = r.getheader("Content-Type", "application/json")
        if r.status != 200 or "text/event-stream" not in ct:
            data = r.read()
            if path in ("/v1/responses", "/responses") and r.status == 200:
                try:
                    obj = json.loads(data)
                    items = prior_msgs + new_msgs
                    items += [{"role": "assistant", "content": text_of(obj.get("output"))}]
                    STORE.put(obj["id"], items)
                except Exception:
                    pass
            self.send_response(r.status)
            self.send_header("Content-Type", ct)
            self.send_header("Content-Length", str(len(data)))
            self.cors()
            self.end_headers()
            try:
                self.wfile.write(data)
            except Exception:
                pass
            return

        # SSE passthrough + keepalive + optional response capture (chunked framing, so the
        # client sees an explicit end-of-stream; a bare Connection: close hangs some proxies)
        self.send_response(200)
        self.send_header("Content-Type", ct)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self.cors()
        self.end_headers()

        def out_chunk(data):
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

        capture = bytearray() if path in ("/v1/responses", "/responses") else None
        try:
            r.fp.raw._sock.settimeout(10)
        except Exception:
            pass
        while True:
            try:
                chunk = r.read1(65536)
            except (socket.timeout, TimeoutError):
                try:
                    out_chunk(b": keep-alive\n\n")
                except Exception:
                    return
                continue
            except Exception:
                return
            if not chunk:
                break
            if capture is not None and len(capture) < 4_000_000:
                capture.extend(chunk)
            try:
                out_chunk(chunk)
            except Exception:
                return
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except Exception:
            pass
        if capture is not None:
            try:
                rid = None
                output = None
                for line in capture.decode("utf-8", "replace").splitlines():
                    if line.startswith("data: "):
                        try:
                            obj = json.loads(line[6:])
                        except Exception:
                            continue
                        if obj.get("type") == "response.created":
                            rid = (obj.get("response") or {}).get("id")
                        if obj.get("type") == "response.completed":
                            output = (obj.get("response") or {}).get("output")
                if rid:
                    items = prior_msgs + new_msgs
                    items += [{"role": "assistant", "content": text_of(output)}]
                    STORE.put(rid, items)
            except Exception:
                pass


def start_gateway():
    srv = ThreadingHTTPServer(("127.0.0.1", GW_PORT), Handler)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    log("gateway on 127.0.0.1:%d" % GW_PORT)
    return srv


# ---------------------------------------------------------------- cloudflared
def ensure_cloudflared():
    if not os.path.exists(CF_BIN):
        log("download cloudflared")
        urllib.request.urlretrieve(CF_URL, CF_BIN)
        os.chmod(CF_BIN, 0o755)


def start_cloudflared():
    ensure_cloudflared()
    env = os.environ.copy()
    env["TUNNEL_TOKEN"] = TUNNEL_TOKEN
    log("start cloudflared", CF_BIN, os.path.getsize(CF_BIN))
    return subprocess.Popen(
        [CF_BIN, "tunnel", "--no-autoupdate", "--protocol", "http2", "run"],
        env=env, stdout=CF_LOG, stderr=subprocess.STDOUT, start_new_session=True,
    )


# ---------------------------------------------------------------- main
def diagnose():
    import traceback
    log("DIAG traceback:\n" + traceback.format_exc())
    log("DIAG env", "user=", os.environ.get("KAGGLE_USERNAME"), "dataset=", DATASET)
    for cmd in (["nvidia-smi", "-L"], ["df", "-h", "/tmp", "/kaggle/working"],
                ["free", "-g"], ["ls", "-la", LL_DIR], ["ls", "-la", DATASET]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            log("DIAG", " ".join(cmd), "rc=", r.returncode)
            LOG.write((r.stdout or "") + (r.stderr or "") + "\n")
        except Exception as e:
            log("DIAG failed", cmd, e)
    log("DIAG llama.log tail:\n" + tail(LLAMA_LOG_PATH, 80))
    log("DIAG cf.log tail:\n" + tail(CF_LOG_PATH, 40))


def main():
    t0 = time.time()
    try:
        log("BOOT user=%s dataset=%s hf=%s" % (os.environ.get("KAGGLE_USERNAME"), DATASET, HF_REPO))
        server, env = prepare()
        log("BOOT prepare done in %.1fs" % (time.time() - t0))
        llama = Llama(server, env)
        llama.start()
        if not llama.wait_ready():
            log("FATAL llama not ready; llama.log tail:\n" + tail(LLAMA_LOG_PATH, 60))
            raise SystemExit(1)
        log("BOOT llama ready at %.1fs" % (time.time() - t0))

        start_gateway()
        cf = start_cloudflared()
        log("BOOT cf pid=%d; boot complete in %.1fs" % (cf.pid, time.time() - t0))

        last = time.time()
        fails = 0
        while time.time() - t0 < SESSION_SECONDS:
            time.sleep(30)
            if cf.poll() is not None:
                log("cloudflared exited rc=", cf.returncode, "restarting; cf.log tail:\n" + tail(CF_LOG_PATH, 20))
                cf = start_cloudflared()
            if llama.alive():
                fails = 0
            else:
                fails += 1
                log("llama health fail", fails)
                if fails >= 3:
                    log("restarting llama; llama.log tail:\n" + tail(LLAMA_LOG_PATH, 40))
                    llama.restart()
                    fails = 0
            if time.time() - last > 300:
                log("alive; llama=", llama.alive(), "cf=", cf.poll() is None)
                last = time.time()

        log("session limit reached, exiting")
        for p in (cf, llama.proc):
            try:
                p.terminate()
            except Exception:
                pass
        raise SystemExit(0)
    except SystemExit:
        raise
    except BaseException:
        diagnose()
        raise


if __name__ == "__main__":
    main()
