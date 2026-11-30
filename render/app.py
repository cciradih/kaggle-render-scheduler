import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from flask import Flask, jsonify, request

app = Flask(__name__)

API_KEY = os.environ.get("API_KEY", "")
TUNNEL_HOST = os.environ.get("TUNNEL_HOST", "https://k.cciradih.eu.org").rstrip("/")
TUNNEL_TOKEN = os.environ.get("TUNNEL_TOKEN", "")
DATASET = os.environ.get("DATASET", "cciradih/qwen36-35b-a3b-mtp-q4k")
ACCOUNTS = json.loads(os.environ.get("ACCOUNTS", "[]"))
SERVE_MAIN = os.environ.get(
    "SERVE_MAIN",
    os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "serve", "main.py")),
)

LOCK = threading.Lock()
STATE = {
    "active": None,          # {"user":..., "slug":...}
    "started_at": 0.0,
    "fail_count": 0,
    "first_fail": 0.0,
    "last_health": None,
    "last_action": "",
    "last_tick": 0.0,
    "job": False,
}
QUOTA_CACHE = {}
ACCOUNT_CACHE = {"ts": 0.0, "data": None}


def log(*a):
    print("[sched]", *a, flush=True)


def kaggle_env(acct):
    env = os.environ.copy()
    env["KAGGLE_USERNAME"] = acct["user"]
    env["KAGGLE_KEY"] = acct["key"]
    env["KAGGLE_CONFIG_DIR"] = tempfile.mkdtemp(prefix="kgcfg-")
    return env


def kaggle_cli(args, acct, timeout=120):
    r = subprocess.run(
        [sys.executable, "-m", "kaggle"] + args,
        env=kaggle_env(acct), capture_output=True, text=True, timeout=timeout,
    )
    return r


def quota_gpu_hours(acct):
    key = acct["user"]
    now = time.time()
    cached = QUOTA_CACHE.get(key)
    if cached and now - cached[0] < 1800:
        return cached[1]
    try:
        r = kaggle_cli(["quota", "--format", "json"], acct, timeout=60)
        data = json.loads(r.stdout)
        hours = next((float(x["remaining"].rstrip("h")) for x in data if x.get("resource") == "GPU"), 0.0)
    except Exception as e:
        log("quota fail", key, e)
        hours = 0.0
    QUOTA_CACHE[key] = (now, hours)
    return hours


def kernel_status(acct):
    try:
        r = kaggle_cli(["kernels", "status", f"{acct['user']}/{acct['slug']}"], acct, timeout=60)
        return r.stdout.strip()
    except Exception:
        return ""


def kernel_started_at(acct):
    """Best-effort session start time from kernels list lastRunTime (Kaggle returns UTC)."""
    try:
        r = kaggle_cli(["kernels", "list", "--user", acct["user"], "--format", "json", "--page-size", "50"], acct, timeout=90)
        for k in json.loads(r.stdout or "[]"):
            if k.get("ref", "").lower() != f"{acct['user']}/{acct['slug']}".lower():
                continue
            t = k.get("lastRunTime") or ""
            m = re.match(r"(\d{4})/(\d{1,2})/(\d{1,2}) (\d{1,2}):(\d{1,2}):(\d{1,2})", t)
            if m:
                y, mo, d, hh, mi, ss = (int(x) for x in m.groups())
                return datetime(y, mo, d, hh, mi, ss, tzinfo=timezone.utc).timestamp()
    except Exception as e:
        log("start time fail", acct["user"], e)
    return None


def find_running():
    for acct in ACCOUNTS:
        st = kernel_status(acct).upper()
        if "RUNNING" in st:
            started = kernel_started_at(acct)
            log("found running", acct["user"], acct["slug"], st, "started", started)
            return {"acct": acct, "started_at": started}
    return None


def code_text():
    with open(SERVE_MAIN, encoding="utf-8") as f:
        code = f.read()
    code = re.sub(r'^API_KEY = ".*"$', 'API_KEY = "%s"' % API_KEY, code, flags=re.M)
    code = re.sub(r'^TUNNEL_TOKEN = ".*"$', 'TUNNEL_TOKEN = "%s"' % TUNNEL_TOKEN, code, flags=re.M)
    return code


def push(acct):
    d = tempfile.mkdtemp(prefix="serve-")
    with open(os.path.join(d, "main.py"), "w", encoding="utf-8") as f:
        f.write(code_text())
    meta = {
        "id": f"{acct['user']}/{acct['slug']}",
        "title": acct["slug"],
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [DATASET],
        "competition_sources": [],
        "kernel_sources": [],
        "session_timeout_seconds": 43200,
    }
    with open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    log("push", meta["id"])
    r = kaggle_cli(["kernels", "push", "-p", d, "-t", "43200"], acct, timeout=180)
    log("push rc", r.returncode, (r.stdout or "")[-300:], (r.stderr or "")[-300:])
    return r.returncode == 0


def health():
    try:
        req = urllib.request.Request(TUNNEL_HOST + "/health", headers={"User-Agent": "Mozilla/5.0 (kaggle-scheduler)"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        return {"status": "error", "error": str(e)}


def notify(msg):
    try:
        topic = os.environ.get("NTFY_TOPIC", "")
        if not topic:
            return
        req = urllib.request.Request(
            f"https://ntfy.sh/{topic}", data=msg.encode(), method="POST",
            headers={"Title": "kaggle-scheduler"},
        )
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


def account_ready(acct):
    """True only if the target kernel already exists (pushing a new slug can queue for a long time)."""
    st = kernel_status(acct)
    if not st:
        return False
    low = st.lower()
    if "404" in st or "not found" in low:
        return False
    return True


def choose_next():
    with LOCK:
        cur = STATE["active"]
    start = 0
    if cur:
        for i, a in enumerate(ACCOUNTS):
            if a["user"] == cur["user"]:
                start = i + 1
    for i in range(len(ACCOUNTS)):
        acct = ACCOUNTS[(start + i) % len(ACCOUNTS)]
        if cur and acct["user"] == cur["user"]:
            continue
        if quota_gpu_hours(acct) < 3.0:
            log("skip low quota", acct["user"])
            continue
        if not account_ready(acct):
            log("skip no kernel", acct["user"], acct["slug"])
            continue
        return acct
    return None


def rotate(reason):
    with LOCK:
        STATE["last_action"] = "rotate: " + reason
    acct = choose_next()
    if not acct:
        notify("no account with quota available")
        log("rotate failed: no account")
        return False
    if push(acct):
        with LOCK:
            STATE["active"] = {"user": acct["user"], "slug": acct["slug"]}
            STATE["started_at"] = time.time()
            STATE["fail_count"] = 0
            STATE["first_fail"] = 0.0
            STATE["last_action"] = f"pushed {acct['user']}/{acct['slug']} ({reason})"
        notify(f"pushed {acct['user']}/{acct['slug']} ({reason})")
        return True
    notify(f"push failed for {acct['user']}")
    return False


def ensure():
    now = time.time()
    with LOCK:
        STATE["last_tick"] = now
        active = STATE["active"]
        started = STATE["started_at"]
    if not active:
        found = find_running()
        if found:
            with LOCK:
                STATE["active"] = {"user": found["acct"]["user"], "slug": found["acct"]["slug"]}
                STATE["started_at"] = found.get("started_at") or now
            log("adopted running kernel", STATE["active"], "age_h", round((now - STATE["started_at"]) / 3600, 2))
            return
        rotate("no active kernel")
        return

    age = now - started
    h = health()
    with LOCK:
        STATE["last_health"] = h
    if h.get("status") == "ok":
        with LOCK:
            STATE["fail_count"] = 0
            STATE["first_fail"] = 0.0
        if age > 10 * 3600:
            rotate("10h rotation")
        return

    with LOCK:
        STATE["fail_count"] += 1
        if not STATE["first_fail"]:
            STATE["first_fail"] = now
        fails = STATE["fail_count"]
        down_for = now - STATE["first_fail"]
    log("health down", h.get("status"), "fails", fails, "down_for", int(down_for))
    if age > 10 * 3600:
        rotate("10h rotation while unhealthy")
    elif down_for > 900 and fails >= 3:
        rotate("health down >15min")


def ensure_async():
    with LOCK:
        if STATE["job"]:
            return
        if time.time() - STATE["last_tick"] < 20:
            return
        STATE["job"] = True

    def run():
        try:
            ensure()
        except Exception as e:
            log("ensure error", repr(e))
        finally:
            with LOCK:
                STATE["job"] = False

    threading.Thread(target=run, daemon=True).start()


@app.get("/healthz")
def healthz():
    ensure_async()
    return "ok", 200


@app.get("/status")
def status():
    with LOCK:
        s = dict(STATE)
    return jsonify(s)


@app.get("/debug")
def debug():
    global ACCOUNT_CACHE
    out = {
        "accounts": len(ACCOUNTS),
        "env_accounts_len": len(os.environ.get("ACCOUNTS", "")),
        "serve_main": SERVE_MAIN,
        "serve_main_exists": os.path.exists(SERVE_MAIN),
        "tunnel_host": TUNNEL_HOST,
    }
    with LOCK:
        out["active"] = dict(STATE["active"]) if STATE["active"] else None
        if STATE["active"] and STATE["started_at"]:
            out["active_age_hours"] = round((time.time() - STATE["started_at"]) / 3600, 2)
    now = time.time()
    cache = ACCOUNT_CACHE
    if not cache["data"] or now - cache["ts"] > 120:
        def info(acct):
            st = (kernel_status(acct) or "").strip()
            return {
                "user": acct["user"],
                "slug": acct["slug"],
                "status": st[:160] if st else "no-kernel",
                "gpu_remaining_hours": round(quota_gpu_hours(acct), 2),
            }
        try:
            with ThreadPoolExecutor(max_workers=6) as ex:
                data = list(ex.map(info, ACCOUNTS))
            cache = {"ts": now, "data": data}
            ACCOUNT_CACHE = cache
        except Exception as e:
            out["error"] = repr(e)
    out["accounts_detail"] = cache["data"] or []
    out["cached_at"] = cache["ts"]
    return jsonify(out)


@app.route("/tick", methods=["GET", "POST", "HEAD"])
def tick():
    ensure_async()
    return jsonify({"ok": True, "job": STATE["job"]})


@app.get("/")
def root():
    return jsonify({"service": "kaggle-scheduler", "tunnel": TUNNEL_HOST})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "10000")))
