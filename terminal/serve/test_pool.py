"""serve/test_pool.py - the pool's server side without a GPU: the pool config, the worker supervisor, discovery,
and switching a running server between the roles (a scripted engine stands in for `strata`).

    python -m unittest serve.test_pool -v
"""
from __future__ import annotations

import json
import os
import socket
import stat
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.pool import (Discovery, PoolConfig, PoolManager, WorkerSupervisor, config_problems,  # noqa: E402
                        coordinator_args, normalize_addr, parse_engine_pool, pool_env, strip_pool_args, worker_args)
from serve.server import ByteTokenizer, Service, StrataEngine, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# A stand-in for `strata --serve`: a worker prints its POOL lines; a chat engine speaks the stdin protocol.
FAKE = textwrap.dedent('''\
    #!{python}
    import os, sys, time
    if os.name == "nt":   # started by a .cmd: end with it (killing cmd.exe leaves its child running, holding the logs)
        import ctypes, threading
        def _watch(ppid=os.getppid()):
            h = ctypes.windll.kernel32.OpenProcess(0x100000, False, ppid)   # SYNCHRONIZE
            if h:
                ctypes.windll.kernel32.WaitForSingleObject(h, 0xFFFFFFFF)
            os._exit(0)
        threading.Thread(target=_watch, daemon=True).start()
    args = sys.argv[1:]
    log = sys.stderr
    if "--pool-listen" in args:
        print("POOL LISTEN 7701", flush=True)
        if os.environ.get("FAKE_RELOAD_ONCE") and not os.path.exists(os.environ["FAKE_RELOAD_ONCE"]):
            open(os.environ["FAKE_RELOAD_ONCE"], "w").close()
            print("POOL COORD 10.0.0.1:5555", flush=True)
            print("POOL RELOAD", flush=True)
            sys.exit(3)
        print("POOL COORD 10.0.0.1:5555", flush=True)
        print("POOL CONFIG 24 48 4096", flush=True)
        print("POOL READY lb=24 le=48 slots=900 cache_mib=1800 chunk=2048 vram_free_mib=600 arena_mib=12000", flush=True)
        print("POOL REQ windows=10 tokens=17 prompt=100 ms_verify=55.5 ms_prompt=200.0 hits=90 lookups=100", flush=True)
        while True:
            time.sleep(1)
    if "--pool-peers" in args:
        if os.environ.get("FAKE_POOL_FAIL"):
            print("strata pool: pool worker 10.0.0.9:7701 is not reachable: no answer (timed out)", file=log, flush=True)
            sys.exit(1)
        peers = args[args.index("--pool-peers") + 1]
        if os.environ.get("STRATA_POOL_SECRET", "") == "":
            print("strata pool: no secret", file=log, flush=True)
            sys.exit(1)
        print("INFO pool=coordinator pool_layers=0-23 pool_workers=" + peers.split(",")[0] + "@24-47/900 "
              "pool_wire=f32 pool_slots_here=1000", flush=True)
    print("INFO kv=int8 expert_slots=1900 engine=0.1.30", flush=True)
    print("READY 4096 stop", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if line == "QUIT":
            break
        if line.startswith("GEN"):
            print("RESUME 0", flush=True)
            print("REUSED 0", flush=True)
            for t in (60, 47, 116, 104, 105, 110, 107, 62, 10, 10, 111, 107, 257):
                print(f"T {{t}}", flush=True)
            print("DONE 13 5 1.0 1.0 stop 0 0 0 0 0", flush=True)
''')


def fake_engine(tmp: Path) -> str:
    if os.name == "nt":   # no shebangs on Windows: a .cmd runs the same fake engine (as test_fatal_recovery does)
        py = tmp / "strata-fake.py"
        py.write_text(FAKE.format(python=sys.executable))
        cmd = tmp / "strata-fake.cmd"
        # the rem line: engine_has_pool() looks for the split's flag in the engine file. The base interpreter: a venv's
        # python.exe is a launcher that runs it as a child, which would hide cmd.exe's end from the watchdog above.
        real = getattr(sys, "_base_executable", None) or sys.executable
        cmd.write_text(f'@rem fake engine with --pool-listen\r\n@"{real}" "{py}" %*\r\n')
        return str(cmd)
    p = tmp / "strata-fake"
    p.write_text(FAKE.format(python=sys.executable))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def wait_for(cond, timeout=20.0, step=0.1):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = cond()
        if v:
            return v
        time.sleep(step)
    return None


class Config(unittest.TestCase):
    def test_defaults_and_secret(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.pool.json")
            pc = PoolConfig.load(path)
            self.assertEqual(pc.role, "off")
            self.assertTrue(len(pc["secret"]) >= 16)            # made once, then kept
            self.assertEqual(PoolConfig.load(path)["secret"], pc["secret"])

    def test_validation(self):
        ok = PoolConfig.clean({"role": "coordinator", "peers": ["laptop", {"addr": "10.0.0.5:7800", "enabled": False}],
                               "split": " 30 "})
        self.assertEqual(ok["peers"][0]["addr"], "laptop:7701")
        self.assertEqual(ok["peers"][1]["addr"], "10.0.0.5:7800")
        self.assertEqual(ok["split"], "30")
        for bad in ({"role": "boss"}, {"worker_port": 0}, {"split": "abc"}, {"wire": "int4"},
                    {"peers": ["bad host!"]}, {"role": "coordinator", "peers": ["a", "b"], "split": "30"},
                    {"split": "30,20"}, {"split": "1"}, {"secret": "a\nb"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                PoolConfig.clean(bad)
        # duplicates collapse, unknown keys go
        c = PoolConfig.clean({"peers": ["a", "a:7701"], "zzz": 1})
        self.assertEqual(len(c["peers"]), 1)
        self.assertNotIn("zzz", c)

    def test_addresses(self):
        self.assertEqual(normalize_addr("pc", 7701), "pc:7701")
        self.assertEqual(normalize_addr("pc:80", 7701), "pc:80")
        self.assertEqual(normalize_addr("fe80::1", 7701), "[fe80::1]:7701")
        self.assertEqual(normalize_addr("[fe80::1]:9", 7701), "[fe80::1]:9")
        for bad in ("", "a b", "pc:x", "pc:70000", "[zz"):
            self.assertIsNone(normalize_addr(bad, 7701), bad)

    def test_engine_arguments(self):
        pc = PoolConfig(None, {"role": "coordinator", "peers": ["a", {"addr": "b", "enabled": False}, "c"],
                               "split": "auto", "wire": "f16"})
        self.assertEqual(coordinator_args(pc), ["--pool-peers", "a:7701,c:7701", "--pool-split", "auto",
                                                "--pool-wire", "f16", "--pool-draft-wire", "f16",
                                                "--pool-prefill-wire", "f32"])
        self.assertEqual(worker_args(pc), ["--pool-listen", "0.0.0.0:7701"])
        # several chats at once: one batch slot per PC (the worker's count comes from its coordinator)
        self.assertNotIn("--batch", coordinator_args(pc))           # off by default
        two = PoolConfig(None, {"role": "coordinator", "peers": ["a"], "several_chats": True})
        self.assertEqual(coordinator_args(two)[-2:], ["--batch", "2"])
        three = PoolConfig(None, {"role": "coordinator", "peers": ["a", "b"], "several_chats": "on"})
        self.assertEqual(coordinator_args(three)[-2:], ["--batch", "3"])
        self.assertEqual(worker_args(two), ["--pool-listen", "0.0.0.0:7701"])
        for bad in (2, "maybe", None):
            with self.assertRaises(ValueError, msg=str(bad)):
                PoolConfig.clean({"several_chats": bad})
            with self.assertRaises(ValueError, msg=str(bad)):
                PoolConfig.clean({"overlap_windows": bad})
        # overlapped windows and the chats' drafts (each off by default)
        self.assertNotIn("--pipeline-windows", coordinator_args(two))
        self.assertNotIn("--batch-mtp", coordinator_args(two))
        ov = PoolConfig(None, {"role": "coordinator", "peers": ["a"], "overlap_windows": "on"})
        self.assertEqual(coordinator_args(ov)[-2:], ["--pipeline-windows", "2"])
        cd = PoolConfig(None, {"role": "coordinator", "peers": ["a"], "several_chats": True, "chat_drafts": True})
        self.assertEqual(coordinator_args(cd)[-3:], ["--batch", "2", "--batch-mtp"])
        nd = PoolConfig(None, {"role": "coordinator", "peers": ["a"], "chat_drafts": True})
        self.assertNotIn("--batch-mtp", coordinator_args(nd))       # only with several chats
        self.assertEqual(strip_pool_args(["--x", "1", "--pool-peers", "a", "--pool-wire=f16", "--y"]), ["--x", "1", "--y"])
        # Strata's own CPU-pool flags stay
        self.assertEqual(strip_pool_args(["--pool-affinity", "auto", "--pool-workers", "15", "--pool-listen", "0.0.0.0:7701"]),
                         ["--pool-affinity", "auto", "--pool-workers", "15"])

    def test_env_switches(self):
        """The pool config's "env": STRATA_* switches for this PC's engine in a split (the coordinator forwards the
        pool-wide ones); anything else is refused with the field named."""
        pc = PoolConfig(None, {"role": "coordinator", "env": {"STRATA_PARK_ASYNC": "1", "STRATA_PREFILL_COPY_EVENT_EVERY": 4}})
        self.assertEqual(pc["env"], {"STRATA_PARK_ASYNC": "1", "STRATA_PREFILL_COPY_EVENT_EVERY": "4"})
        env = pool_env(pc, {"PATH": "x", "STRATA_PARK_ASYNC": "0"})
        self.assertEqual((env["STRATA_PARK_ASYNC"], env["STRATA_PREFILL_COPY_EVENT_EVERY"], env["PATH"]), ("1", "4", "x"))
        self.assertEqual(PoolConfig(None, {})["env"], {})
        self.assertNotIn("STRATA_PW_WITH_BATCH", env)

    def test_overlap_with_several_chats(self):
        """Overlap and Several chats both ticked: the overlap for a chat that is alone (STRATA_PW_WITH_BATCH=1) is only
        an opt-in in the pool config's "env" (it measured slower on the desktop + laptop pool)."""
        both = {"role": "coordinator", "several_chats": True, "overlap_windows": True}
        self.assertNotIn("STRATA_PW_WITH_BATCH", pool_env(PoolConfig(None, both), {}))
        on = pool_env(PoolConfig(None, {**both, "env": {"STRATA_PW_WITH_BATCH": "1"}}), {})
        self.assertEqual(on["STRATA_PW_WITH_BATCH"], "1")
        for bad in ({"PATH": "x"}, {"STRATA_X": "a;b"}, {"STRATA_X": True}, {"STRATA_X": "a\nb"}, ["STRATA_X"]):
            with self.assertRaises(ValueError):
                PoolConfig(None, {"env": bad})

    def test_problems(self):
        pc = PoolConfig(None, {"role": "worker"})
        self.assertEqual(config_problems({"args": []}, pc), [])
        self.assertEqual(len(config_problems({"args": [], "vision": {"exe": "v"}}, pc)), 1)
        self.assertEqual(len(config_problems({"args": ["--control-vector-scaled", "x:1"], "gpu": "0,1"}, pc)), 1)
        # the speed projection (a control vector) runs in a split: the coordinator sends each worker its layers' rows
        self.assertEqual(config_problems({"args": ["--control-vector-scaled", "x:1"]},
                                         PoolConfig(None, {"role": "coordinator"})), [])
        self.assertEqual(config_problems({"args": [], "vision": {}}, PoolConfig(None, {"role": "off"})), [])
        # an engine without the layer split's code: the split roles say so, routing does not need it
        with tempfile.TemporaryDirectory() as d:
            old, new = Path(d) / "old.exe", Path(d) / "new.exe"
            old.write_bytes(b"MZ... --layer-split ...")
            new.write_bytes(b"MZ... --pool-listen [H:]P ...")
            self.assertIn("built without", config_problems({"args": [], "exe": str(old)}, pc)[0])
            self.assertEqual(config_problems({"args": [], "exe": str(new)}, pc), [])
            self.assertEqual(config_problems({"args": [], "exe": str(old)}, PoolConfig(None, {"role": "router"})), [])

    def test_engine_pool_info(self):
        p = parse_engine_pool({"pool": "coordinator", "pool_layers": "0-21",
                               "pool_workers": "10.0.0.5:7701@22-35/800,10.0.0.6:7701@36-47/700", "pool_wire": "f32"})
        self.assertEqual(p["le"], 22)
        self.assertEqual([(w["lb"], w["le"], w["slots"]) for w in p["workers"]], [(22, 36, 800), (36, 48, 700)])
        self.assertIsNone(parse_engine_pool({}))


class Supervisor(unittest.TestCase):
    def test_states_and_reload(self):
        with tempfile.TemporaryDirectory() as d:
            exe = fake_engine(Path(d))
            marker = os.path.join(d, "reloaded")
            env = dict(os.environ, FAKE_RELOAD_ONCE=marker)
            msgs = []
            w = WorkerSupervisor(exe, ["--pool-listen", "0.0.0.0:7701"], log=os.path.join(d, "w.log"), env=env,
                                 echo=msgs.append)
            w.start()
            try:
                st = wait_for(lambda: w.snapshot()["state"] == "serving" and w.snapshot())
                self.assertTrue(st, w.snapshot())
                self.assertEqual(st["restarts"], 1)              # exit 3 = reload: started again at once
                self.assertEqual((st["lb"], st["le"]), (24, 48))
                self.assertEqual(st["ready"]["slots"], 900)
                self.assertTrue(wait_for(lambda: w.snapshot()["requests"] == 1))
                self.assertAlmostEqual(w.snapshot()["last_request"]["ms_verify"], 55.5)
                self.assertTrue(any("serving layers 24-47" in m for m in msgs))
            finally:
                w.stop()
            self.assertEqual(w.snapshot()["state"], "stopped")


class Beacons(unittest.TestCase):
    def test_two_pcs_hear_each_other(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        a = Discovery(lambda: {"name": "desktop", "role": "coordinator", "http_port": 8080, "worker_port": 7701},
                      port=port, dests=("127.0.0.1",))
        b = Discovery(lambda: {"name": "laptop", "role": "worker", "http_port": 8081, "worker_port": 7701},
                      port=port, dests=("127.0.0.1",))
        a.start()
        b.start()
        try:
            # both bind the same port (SO_REUSEADDR); unicast to 127.0.0.1 reaches one of them - enough to see the
            # parsing, the self-filter and freshness
            seen = wait_for(lambda: a.peers() + b.peers(), timeout=10)
            self.assertTrue(seen)
            names = {p["name"] for p in seen}
            self.assertTrue(names <= {"desktop", "laptop"})
            for p in seen:
                self.assertTrue(p["fresh"])
                self.assertEqual(p["ip"], "127.0.0.1")
        finally:
            a.stop()
            b.stop()


class Switching(unittest.TestCase):
    """A server that starts as a worker, becomes a PC alone, then a coordinator - without restarting."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.exe = fake_engine(d)
        self.cfg = {"exe": self.exe, "args": ["--max-context", "4096", "--spec", "4"], "cwd": None,
                    "log": str(d / "engine.log")}
        self.pc = PoolConfig.load(str(d / "x.pool.json"))
        self.pc.data["role"] = "worker"
        self.pc.data["discovery"] = False
        self.pc.save()
        env = dict(os.environ)
        env.pop("FAKE_POOL_FAIL", None)
        self.engine = StrataEngine.deferred(self.exe, self.cfg["args"], log=self.cfg["log"], env=env)
        tok = ByteTokenizer()
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.pool = PoolManager(self.svc, self.cfg, self.pc, self.cfg["args"], env, 0, echo=lambda m: None)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.svc.pool.start()

    def tearDown(self):
        self.svc.pool.close()
        try:
            self.svc.engine.close()
        except Exception:  # noqa: BLE001
            pass
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def req(self, method, path, body=None, headers=None):
        h = {"Content-Type": "application/json", **(headers or {})}
        r = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                   headers=h, method=method)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read().decode() or "{}")

    def chat(self):
        return self.req("POST", "/v1/chat/completions",
                        {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20})

    def test_roles(self):
        code, st = self.req("GET", "/pool")
        self.assertEqual(code, 200)
        self.assertEqual(st["config"]["role"], "worker")
        self.assertTrue(st["config"]["secret"])              # this PC itself sees the secret
        self.assertTrue(wait_for(lambda: self.req("GET", "/pool")[1]["worker"]["state"] == "serving"))
        code, node = self.req("GET", "/pool/node")
        self.assertEqual((code, node["role"], node["layers"]), (200, "worker", "24-47"))
        self.assertNotIn("secret", json.dumps(node))
        # a worker does not chat
        code, body = self.chat()
        self.assertEqual(code, 503)
        self.assertIn("pool coordinator", body["error"]["message"])
        # from another page: refused
        code, _ = self.req("POST", "/pool/config", {"role": "off"}, headers={"Origin": "http://evil.example"})
        self.assertEqual(code, 403)
        # bad settings: 400 with the reason
        code, body = self.req("POST", "/pool/config", {"role": "coordinator", "peers": []})
        self.assertEqual(code, 400)
        self.assertIn("worker", body["error"]["message"])
        # -> this PC alone: the worker stops, the chat engine loads
        code, body = self.req("POST", "/pool/config", {"role": "off"})
        self.assertEqual((code, body["status"]), (200, "applying"))
        self.assertTrue(wait_for(lambda: self.svc.loaded() and not self.svc.pool.applying), self.svc.pool.last_error)
        self.assertIsNone(self.svc.pool.worker)
        code, body = self.chat()
        self.assertEqual(code, 200, body)
        self.assertEqual(body["choices"][0]["message"]["content"], "ok")
        # -> coordinator of one worker: the engine restarts with the pool's arguments and its secret
        code, body = self.req("POST", "/pool/config", {"role": "coordinator", "peers": ["10.0.0.9"], "split": "24"})
        self.assertEqual(code, 200, body)
        self.assertTrue(wait_for(lambda: self.svc.loaded() and not self.svc.pool.applying and
                                 self.svc.engine.info.get("pool") == "coordinator"), self.svc.pool.last_error)
        self.assertIn("--pool-peers", self.svc.engine.spawn[1])
        self.assertEqual(self.svc.engine.spawn[4]["STRATA_POOL_SECRET"], self.pc["secret"])
        code, st = self.req("GET", "/pool")
        self.assertEqual(st["engine"]["pool"]["workers"][0]["addr"], "10.0.0.9:7701")
        self.assertEqual(st["engine"]["pool"]["le"], 24)
        # its beacon / GET /pool/node names its own layers and experts in VRAM (a worker's layer map shows them)
        self.assertEqual((st["node"]["layers"], st["node"]["slots"]), ("0-23", 1000))
        self.assertIsNone(st["coordinator"])
        code, body = self.chat()
        self.assertEqual(code, 200, body)
        # the saved file has the new role (the next start keeps it)
        self.assertEqual(json.loads(Path(self.pc.path).read_text())["role"], "coordinator")
        # a LAN neighbour does not get the secret
        self.assertEqual(self.svc.pool.state(reveal_secret=False)["config"]["secret"], "")

    def test_coordinator_that_cannot_reach_its_worker(self):
        self.svc.pool.base_env["FAKE_POOL_FAIL"] = "1"
        code, _ = self.req("POST", "/pool/config", {"role": "coordinator", "peers": ["10.0.0.9"]})
        self.assertEqual(code, 200)
        err = wait_for(lambda: self.svc.pool.last_error)
        self.assertIn("not reachable", err or "")
        code, st = self.req("GET", "/pool")
        self.assertIn("not reachable", st["error"])


# ------------------------------------------------------------------------------------------------ routing mode
from serve import route  # noqa: E402


class RoutingPieces(unittest.TestCase):
    def test_chain_follows_a_conversation(self):
        a = {"messages": [{"role": "user", "content": "hi"}]}
        b = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}]}
        b2 = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]},
                           {"role": "assistant", "content": "hello"}, {"role": "user", "content": "more"}]}
        ha, ca = route.chain("/v1/chat/completions", a)
        hb, _ = route.chain("/v1/messages", b)
        hb2, cb2 = route.chain("/v1/messages", b2)
        self.assertEqual(len(ha), 1)
        self.assertEqual(hb[0], hb2[0])                    # the caching marker does not change the conversation
        self.assertNotEqual(ha[0], hb[0])                  # another API's prompt is another conversation
        self.assertEqual(ca, [len("user") + len("hi")])
        self.assertEqual(cb2[-1], len("user" + "text" + "hi" + "assistant" + "hello" + "user" + "more"))
        t = route.Table(cap=3)
        t.add(hb)
        self.assertEqual(t.match(hb2), 1)
        t.add(hb2)
        self.assertEqual(t.match(hb2), 3)
        t.add(["x", "y", "z"])                             # the oldest go first
        self.assertEqual(t.match(hb2), 0)

    def test_signatures(self):
        v = route.Verifier(lambda: "s3cret")
        sig = route.sign("s3cret", "/v1/messages", b"{}")
        self.assertTrue(v.ok(sig, "/v1/messages", b"{}"))
        self.assertFalse(v.ok(sig, "/v1/messages", b"{}"))           # a replay
        self.assertFalse(v.ok(route.sign("other", "/v1/messages", b"{}"), "/v1/messages", b"{}"))
        self.assertFalse(v.ok(route.sign("s3cret", "/v1/messages", b"{}"), "/v1/messages", b"{ }"))
        self.assertFalse(v.ok(route.sign("s3cret", "/v1/messages", b"{}", now=time.time() - 600), "/v1/messages", b"{}"))
        self.assertFalse(v.ok("garbage", "/v1/messages", b"{}"))
        self.assertNotEqual(route.secret_id("a"), route.secret_id("b"))

    def test_choices(self):
        chars = [1000, 50000, 350000]                       # ~100K tokens
        me = {"local": True, "match": 0, "busy": False, "queued": 0, "max_context": 262144, "loaded": True}
        peer = {"local": False, "addr": "lap:8080", "match": 0, "busy": False, "queued": 0, "max_context": 196608,
                "loaded": True}
        tok = route.est_tokens(chars[-1])
        # a new conversation: the primary when idle, else this PC
        d = route.pick([me, {**peer, "primary": True}], chars, tok, 8000)
        self.assertEqual(d.get("addr"), "lap:8080")
        d = route.pick([me, peer], chars, tok, 8000)
        self.assertTrue(d["local"])
        d = route.pick([{**me, "busy": True}, peer], chars, tok, 8000)
        self.assertEqual(d.get("addr"), "lap:8080")
        # it stays where its context is
        d = route.pick([me, {**peer, "match": 2}], chars, tok, 8000)
        self.assertEqual(d.get("addr"), "lap:8080")
        # that PC is busy: a long conversation waits there, a short one moves
        d = route.pick([me, {**peer, "match": 2, "busy": True}], chars, tok, 8000)
        self.assertEqual(d.get("addr"), "lap:8080")
        short = [100, 200, 3000]
        d = route.pick([me, {**peer, "match": 2, "busy": True}], short, route.est_tokens(3000), 8000)
        self.assertTrue(d["local"])
        # a peer whose window is too small is never chosen
        big = [1000, 50000, 800000]                         # ~228K tokens
        d = route.pick([{**me, "busy": True}, {**peer, "primary": True, "match": 2}], big, route.est_tokens(big[-1]), 8000)
        self.assertTrue(d["local"])


def router_server(tmp: Path, name: str, secret: str, primary=False):
    exe = fake_engine(tmp)
    cfg = {"exe": exe, "args": ["--max-context", "4096", "--spec", "4"], "cwd": None, "log": str(tmp / f"{name}.log")}
    pc = PoolConfig.load(str(tmp / f"{name}.pool.json"))
    pc.data.update(role="router", name=name, secret=secret, discovery=False, primary=primary)
    env = dict(os.environ)
    engine = StrataEngine(exe, cfg["args"], log=cfg["log"], env=env)
    svc = Service(engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
    svc.pool = PoolManager(svc, cfg, pc, cfg["args"], env, 0, echo=lambda m: None)
    httpd = serve(svc, port=0)
    return svc, httpd, pc


class Routing(unittest.TestCase):
    """Two PCs in routing mode, each a server with a scripted engine: a request reaching either runs where it should,
    and a PC whose peer is gone answers on its own."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / "a").mkdir()
        (d / "b").mkdir()
        self.a, self.ha, pa = router_server(d / "a", "desk", "pw", primary=True)
        self.b, self.hb, pb = router_server(d / "b", "lap", "pw")
        self.pa, self.pb = self.ha.server_address[1], self.hb.server_address[1]
        pa.data["route_peers"] = [{"addr": f"127.0.0.1:{self.pb}", "enabled": True, "label": ""}]
        pb.data["route_peers"] = [{"addr": f"127.0.0.1:{self.pa}", "enabled": True, "label": ""}]
        self.a.pool.start()
        self.b.pool.start()
        ok = wait_for(lambda: all(p.get("usable") for p in self.a.pool.router.peers.values()) and
                      all(p.get("usable") for p in self.b.pool.router.peers.values()) and
                      self.a.pool.router.peers and self.b.pool.router.peers, timeout=15)
        self.assertTrue(ok, (self.a.pool.router.state(), self.b.pool.router.state()))

    def tearDown(self):
        for svc, h in ((self.a, self.ha), (self.b, self.hb)):
            svc.pool.close()
            try:
                svc.engine.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                h.shutdown()
                h.server_close()
            except Exception:  # noqa: BLE001
                pass
        self.tmp.cleanup()

    def chat(self, port, messages, headers=None):
        r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                   data=json.dumps({"model": "m", "messages": messages, "max_tokens": 20}).encode(),
                                   headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, resp.headers.get("X-Strata-Pool-Ran-On"), json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, None, json.loads(e.read().decode() or "{}")

    def test_routes_and_islands(self):
        conv = [{"role": "user", "content": "a new question"}]
        # a new conversation reaching the laptop runs on the idle primary (the desktop)
        code, ran, body = self.chat(self.pb, conv)
        self.assertEqual((code, ran), (200, "desk"), body)
        self.assertEqual(body["choices"][0]["message"]["content"], "ok")
        self.assertEqual(self.b.pool.router.counts["routed_out"], 1)
        self.assertEqual(self.a.pool.router.counts["routed_in"], 1)
        # its next turn, reaching the laptop again, goes back to the desktop: it holds the conversation
        conv2 = conv + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "and then?"}]
        code, ran, _ = self.chat(self.pb, conv2)
        self.assertEqual((code, ran), (200, "desk"))
        # a conversation the laptop holds stays there, also when it reaches the desktop
        self.b.pool.router.table.add(route.chain("/v1/chat/completions", [{"role": "user", "content": "lap's"}] and
                                                 {"messages": [{"role": "user", "content": "lap's"}]})[0])
        code, ran, _ = self.chat(self.pa, [{"role": "user", "content": "lap's"}, {"role": "assistant", "content": "x"},
                                           {"role": "user", "content": "go on"}])
        self.assertEqual((code, ran), (200, "lap"))
        # a stream stays a stream through the other PC
        r = urllib.request.Request(f"http://127.0.0.1:{self.pb}/v1/chat/completions",
                                   data=json.dumps({"model": "m", "stream": True, "max_tokens": 20,
                                                    "messages": [{"role": "user", "content": "stream it"}]}).encode(),
                                   headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(r, timeout=30) as resp:
            self.assertEqual(resp.headers.get("X-Strata-Pool-Ran-On"), "desk")
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            text = resp.read().decode()
        self.assertIn("data: [DONE]", text)
        # routing off and on again: the same engine keeps running (no reload)
        proc = self.a.engine.proc
        self.a.pool.apply({"role": "off"})
        self.assertTrue(wait_for(lambda: not self.a.pool.applying and self.a.pool.router is None))
        self.a.pool.apply({"role": "router"})
        self.assertTrue(wait_for(lambda: not self.a.pool.applying and self.a.pool.router is not None))
        self.assertIs(self.a.engine.proc, proc)
        self.assertTrue(wait_for(lambda: any(p.get("usable") for p in self.a.pool.router.peers.values()), timeout=15))
        # a request signed with another secret is turned away; an unsigned "routed" one too
        code, _, _ = self.chat(self.pa, conv, headers={route.ROUTED_HEADER: "x",
                                                       route.AUTH_HEADER: route.sign("nope", "/v1/chat/completions", b"")})
        self.assertEqual(code, 503)
        # the laptop goes away: the desktop answers its own requests at once and keeps looking
        self.b.pool.close()
        self.hb.shutdown()
        self.hb.server_close()
        code, ran, body = self.chat(self.pa, [{"role": "user", "content": "while alone"}])
        self.assertEqual((code, ran), (200, None), body)
        self.assertTrue(wait_for(lambda: self.a.pool.router.state()["islanded"], timeout=15))
        code, _, st = 200, None, self.a.pool.state(reveal_secret=False)
        self.assertTrue(st["router"]["islanded"])


if __name__ == "__main__":
    unittest.main()


class PoolMainBindsUpstreamNames(unittest.TestCase):
    """main()'s pool branches skip upstream's replica / split-serve setup: the names upstream reads after it must be
    bound before the branches (0.2.x: `split` was unbound on a coordinator and a worker - UnboundLocalError)."""

    def test_split_and_groups_bound_before_the_pool_branches(self):
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py"), encoding="utf-8").read()
        branch = src.index('        if pc.role == "worker":\n            # the chat engine stays off')
        head = src[:branch]
        for name in ("groups", "split"):
            self.assertRegex(head[head.rindex("def main("):], rf"\n        {name} = (\[\]|None) ",
                             f"{name} is not bound before main()'s pool branches")
        # 0.2.26: upstream's replica / split starts take `extra_args` (the effort level + Loop's think ids): bound before the branches too
        self.assertRegex(head[head.rindex("def main("):], r"\n        extra_args = ", "extra_args is not bound before main()'s pool branches")


class PoolRolesStartWithoutLoop(unittest.TestCase):
    """Qwen4's Loop (2 steps) reruns layers 16..31, which would cross the PCs' split: a pool role's run config drops it (the engine
    refuses --loop-adapter on a pool PC), and everything else is kept."""

    def test_pool_cfg_drops_the_loop_keys(self):
        from serve.server import pool_cfg
        cfg = {"arch": "qwen4exp_q4_lite", "qwen4_loop": "Qwen4-35B-A3B-Loop.safetensors", "loop_direct_t1": True,
               "drafting": "off", "args": ["--max-context", "32768"]}
        got = pool_cfg(cfg)
        self.assertNotIn("qwen4_loop", got)
        self.assertNotIn("loop_direct_t1", got)
        self.assertEqual(got["args"], cfg["args"])
        self.assertIn("qwen4_loop", cfg)                     # the caller's dict is not changed
        self.assertEqual(pool_cfg({"arch": "x", "drafting": "off"}), {"arch": "x", "drafting": "off"})


class EndAStartThatWaits(unittest.TestCase):
    """A coordinator whose worker is offline (or runs alone) waits at its start for up to 15 minutes holding the engine's
    turn: Apply (Off) and Restart engine must end that start, not wait behind it or be refused."""

    class Proc:
        def __init__(self):
            self.killed = threading.Event()

        def poll(self):
            return -9 if self.killed.is_set() else None

        def kill(self):
            self.killed.set()

    def make(self, role="coordinator"):
        test = self

        class Engine:
            def __init__(self):
                self.spawn = ("strata.exe", [], None, None, {}, False, None)
                self.proc = None
                self.running = False

            def alive(self):
                return self.running

            def unload(self):
                self.running = False

        class Svc:
            def __init__(self):
                self.fifo = threading.Lock()
                self.engine = Engine()
                self.starts = []                     # the args of each start, and how it ended

            def loaded(self):
                return self.engine.running

            def load(self):
                with self.fifo:
                    args = list(self.engine.spawn[1])
                    proc = test.Proc()
                    self.engine.proc = proc
                    if "--pool-peers" in args:   # a coordinator: waits for its workers until the process is killed
                        if not proc.killed.wait(20):
                            self.starts.append((args, "timed out"))
                            raise RuntimeError("waited for the workers")
                        self.starts.append((args, "killed"))
                        raise RuntimeError("the engine exited before it was ready")
                    self.engine.running = True
                    self.starts.append((args, "ready"))

        svc = Svc()
        cfg = {"args": ["--max-context", "4096"]}
        pc = PoolConfig(None, {**PoolConfig.clean({}), "role": role, "secret": "s3cret-s3cret",
                               "peers": [{"addr": "192.168.10.81:7701", "enabled": True}]})
        pm = PoolManager(svc, cfg, pc, cfg["args"], {}, 0, echo=lambda m: None)
        pm.pc.save = lambda: None
        svc.engine.spawn = ("strata.exe", pm.engine_args(), None, None, {}, False, None)
        return svc, pm

    def wait(self, cond, s=10.0):
        end = time.time() + s
        while not cond() and time.time() < end:
            time.sleep(0.02)
        self.assertTrue(cond())

    def test_off_ends_a_coordinator_start_that_waits_for_its_workers(self):
        svc, pm = self.make()
        pm.load_in_background()
        self.wait(lambda: svc.engine.proc is not None and pm.starting())
        self.assertTrue(pm.starting())                          # GET /pool: "starting" (the tab enables Apply)
        self.assertEqual(pm.apply({"role": "off"}), {"status": "applying"})   # not "a change is still being applied"
        self.wait(lambda: svc.loaded() and pm.applying is None)
        self.assertEqual([how for _, how in svc.starts], ["killed", "ready"])
        self.assertNotIn("--pool-peers", svc.starts[-1][0])    # the second start runs the model alone
        self.assertIsNone(pm.last_error)                        # an ended start is not reported as a failure
        self.assertFalse(pm.starting())

    def test_restart_ends_the_waiting_start_and_starts_again(self):
        svc, pm = self.make()
        pm.load_in_background()
        self.wait(lambda: svc.engine.proc is not None and pm.starting())
        first = svc.engine.proc
        pm.restart_engine()
        self.wait(lambda: first.killed.is_set())
        self.wait(lambda: len(svc.starts) == 1 and svc.engine.proc is not first and pm.starting())
        self.assertIn("--pool-peers", svc.engine.spawn[1])      # still a coordinator: it waits for the workers again
        pm.apply({"role": "off"})                               # and that start can be ended too
        self.wait(lambda: svc.loaded())

    def test_an_env_change_while_off_restarts_the_engine(self):
        svc, pm = self.make(role="off")
        sp = list(svc.engine.spawn)
        sp[4] = pm.engine_env()                                 # the running engine: the model alone, today's env
        svc.engine.spawn = tuple(sp)
        svc.engine.running = True
        pm.apply({"role": "off"})                               # nothing changed: the same engine keeps running
        self.wait(lambda: pm.applying is None)
        self.assertEqual(svc.starts, [])
        pm.apply({"role": "off", "env": {"STRATA_ROUTE_RESIDENT": "1e30"}})   # a switch: read at start, so a restart
        self.wait(lambda: pm.applying is None and svc.loaded())
        self.assertEqual([how for _, how in svc.starts], ["ready"])
        self.assertEqual(svc.engine.spawn[4].get("STRATA_ROUTE_RESIDENT"), "1e30")

    def test_a_change_behind_another_change_is_still_refused(self):
        svc, pm = self.make(role="off")
        pm.applying = "stopping the current engine"            # no start under way: an apply in progress
        with self.assertRaises(ValueError):
            pm.apply({"role": "off"})


class StartNarratorNamesTheWorker(unittest.TestCase):
    """A coordinator's start that waits for an offline worker says so in the server window, not "still starting"."""

    def test_waiting_for_a_worker_is_said(self):
        import contextlib
        import io
        from serve import server
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "engine.log")
            with open(log, "w", encoding="utf-8") as f:
                f.write("strata pool: coordinator: connecting to 1 worker (192.168.10.81:7701)\n"
                        "strata pool: waiting for worker 192.168.10.81:7701 (192.168.10.81:7701: no answer "
                        "(timed out)) ...\n")
            done, out = threading.Event(), io.StringIO()
            with contextlib.redirect_stdout(out):
                t = threading.Thread(target=server.narrate_start, args=(log, 0, [], done, 0.3), daemon=True)
                t.start()
                time.sleep(1.5)
                done.set()
                t.join(5)
            text = out.getvalue()
            self.assertIn("[pool] waiting for the worker 192.168.10.81:7701 (192.168.10.81:7701: no answer (timed out))",
                          text)
            self.assertIn("Off in the Pool tab", text)
            self.assertIn("[pool] still waiting for the worker 192.168.10.81:7701", text)
            self.assertNotIn("still starting", text)
