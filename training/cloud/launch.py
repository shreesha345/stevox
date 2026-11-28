r"""Rent one AMD MI300X GPU server, start the training run on it, and make sure it is deleted at the cap.

    python training\cloud\launch.py create  --secrets D:\path\to\.env --hours 12
    python training\cloud\launch.py start                       # upload code + secrets, start watchdog and run
    python training\cloud\launch.py status                      # progress (pipeline log + last training step)
    python training\cloud\launch.py destroy                     # delete the server now

Cost: $1.99 per hour. The server deletes itself at the cap (default 12 h = about $24) even if this PC is off:
a separate "watchdog" process on the server waits until the cap and calls the delete API.
Only four secrets are sent, into /root/secrets.env on the server (outside the repo): HF_TOKEN (model upload),
DEVCLOUD_TOKEN (self-delete), RESEND_KEY + NOTIFY_EMAIL (progress emails).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "training" / "cloud" / ".droplet.json"   # git-ignored
API = "https://api.devcloud.amd.com/v2"
SIZE, REGION, IMAGE = "gpu-mi300x1-192gb-devcloud", "atl1", "amddeveloperclou-pytorch2100rocm7"
KEYS = ("HF_TOKEN", "DEVCLOUD_TOKEN", "RESEND_KEY", "NOTIFY_EMAIL")
REMOTE = "/root/stevox"
PORT = "443"   # many networks block SSH's port 22; the server also listens on 443 (set up at boot below)
USER_DATA = r"""#!/bin/bash
# add port 443 next to 22; Ubuntu 24.04 turns sshd_config Port lines into the ssh.socket listeners itself
cp /etc/ssh/sshd_config /root/sshd_config.bak
grep -q '^Port 443' /etc/ssh/sshd_config || printf '
Port 22
Port 443
' >> /etc/ssh/sshd_config
systemctl daemon-reload
systemctl restart ssh.socket 2>/dev/null; systemctl restart ssh 2>/dev/null
sleep 5
if ! ss -ltn | grep -q ':22 '; then   # never lock ourselves out: undo if port 22 is not listening
  cp /root/sshd_config.bak /etc/ssh/sshd_config; systemctl daemon-reload; systemctl restart ssh.socket ssh
fi
"""


def read_env(path) -> dict:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            if k.strip() in KEYS:
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def api(method, path, token, body=None):
    req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        txt = r.read()
        return json.loads(txt) if txt else {}


def ssh(ip, cmd, check=True, capture=False):
    args = ["ssh", "-n", "-p", PORT, "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=15", "-o", "BatchMode=yes",
            f"root@{ip}", cmd]
    r = subprocess.run(args, capture_output=capture, text=True)
    if check and r.returncode:
        raise SystemExit(f"ssh failed ({r.returncode}): {cmd[:80]}\n{r.stderr if capture else ''}")
    return r.stdout if capture else r.returncode


def scp(ip, src, dst):
    subprocess.run(["scp", "-P", PORT, "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes", str(src), f"root@{ip}:{dst}"],
                   check=True)


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def create(a):
    sec = read_env(a.secrets)
    missing = [k for k in KEYS if not sec.get(k)]
    if missing:
        raise SystemExit(f"missing in {a.secrets}: {missing}")
    if load_state().get("id"):
        raise SystemExit(f"a droplet is already recorded in {STATE}; destroy it first")
    keys = api("GET", "/account/keys", sec["DEVCLOUD_TOKEN"])["ssh_keys"]
    local = subprocess.run(["ssh-keygen", "-E", "md5", "-lf", str(Path.home() / ".ssh" / "id_ed25519.pub")],
                           capture_output=True, text=True).stdout.split()[1].removeprefix("MD5:")
    key = next((k["id"] for k in keys if k["fingerprint"] == local), None)
    if not key:
        raise SystemExit("this PC's SSH key is not registered on the AMD cloud account")
    d = api("POST", "/droplets", sec["DEVCLOUD_TOKEN"], {"name": "stevox-train", "region": REGION, "size": SIZE,
                                                         "image": IMAGE, "ssh_keys": [key], "tags": ["stevox"],
                                                         "user_data": USER_DATA})["droplet"]
    cap_end = int(time.time() + a.hours * 3600)
    STATE.write_text(json.dumps({"id": d["id"], "cap_end": cap_end, "secrets": str(a.secrets)}))
    print(f"created droplet {d['id']} (${1.99 * a.hours:.0f} max, deleted at cap {time.ctime(cap_end)}); waiting for IP...")
    for _ in range(90):
        d = api("GET", f"/droplets/{d['id']}", sec["DEVCLOUD_TOKEN"])["droplet"]
        ips = [n["ip_address"] for n in d["networks"]["v4"] if n["type"] == "public"]
        if d["status"] == "active" and ips:
            st = load_state(); st["ip"] = ips[0]; STATE.write_text(json.dumps(st))
            print("active:", ips[0])
            return
        time.sleep(10)
    print("droplet not active yet; run `status` later")


def start(a):
    st = load_state()
    ip, did, cap_end = st["ip"], st["id"], st["cap_end"]
    sec = read_env(st["secrets"])
    for _ in range(30):
        if ssh(ip, "true", check=False) == 0:
            break
        time.sleep(10)
    with tempfile.TemporaryDirectory() as td:
        env = Path(td) / "secrets.env"
        env.write_text("".join(f"{k}={v}\n" for k, v in sec.items()) + f"DROPLET_ID={did}\n", encoding="utf-8")
        tar = Path(td) / "stevox.tgz"
        files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        with tarfile.open(tar, "w:gz") as t:
            for f in files:
                t.add(ROOT / f, arcname=f)
        # 1) watchdog first: deletes the server at the cap no matter what
        scp(ip, env, "/root/secrets.env")
        ssh(ip, "chmod 600 /root/secrets.env")
        scp(ip, tar, "/root/stevox.tgz")
    wait = max(60, cap_end - int(time.time()))
    armed = ssh(ip, "pgrep -f '[n]otify.py destroy' >/dev/null", check=False) == 0
    ssh(ip, f"mkdir -p {REMOTE} && tar xzf /root/stevox.tgz -C {REMOTE}")
    if not armed:
      ssh(ip, f"setsid -f bash -c 'sleep {wait}; python3 {REMOTE}/training/cloud/notify.py destroy \"hard cap reached\"' "
            f"> /root/watchdog.log 2>&1 < /dev/null")
    print(f"watchdog armed: server deletes itself in {wait / 3600:.1f} h")
    # 2) the pipeline, in whichever environment has GPU PyTorch
    host_torch = ssh(ip, "python3 -c 'import torch; assert torch.cuda.is_available()'", check=False) == 0
    run = f"cd {REMOTE} && CAP_END={cap_end} STEVOX_SECRETS=/root/secrets.env setsid -f bash training/cloud/run.sh > /root/run.log 2>&1 < /dev/null"
    if host_torch:
        ssh(ip, run)
        print("pipeline started on the host")
    else:
        ctr = ssh(ip, "docker ps --format '{{.Names}}' | head -1", capture=True).strip()
        if not ctr:
            raise SystemExit("no GPU PyTorch on the host and no running container")
        ssh(ip, f"docker cp {REMOTE} {ctr}:/root/ && docker cp /root/secrets.env {ctr}:/root/secrets.env && "
                f"docker exec -d {ctr} bash -c \"{run}\"")
        print(f"pipeline started in container {ctr}")
    st["container"] = None if host_torch else ctr
    STATE.write_text(json.dumps(st))


def status(a):
    st = load_state()
    if not st:
        return print("no droplet recorded")
    pre = f"docker exec {st['container']} " if st.get("container") else ""
    print(f"droplet {st['id']} at {st.get('ip')}, cap in {(st['cap_end'] - time.time()) / 3600:.1f} h")
    print(ssh(st["ip"], f"{pre}bash -c 'tail -n 15 {REMOTE}/runs/stevox/pipeline.log; "
                        f"tail -n 2 {REMOTE}/runs/stevox/train_log.jsonl 2>/dev/null'", check=False, capture=True))


def destroy(a):
    st = load_state()
    if not st:
        return print("no droplet recorded")
    tok = read_env(st["secrets"])["DEVCLOUD_TOKEN"]
    try:
        api("DELETE", f"/droplets/{st['id']}", tok)
        print("destroy requested")
    except Exception as e:
        print("destroy:", e)
    STATE.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create"); c.add_argument("--secrets", required=True); c.add_argument("--hours", type=float, default=12)
    sub.add_parser("start"); sub.add_parser("status"); sub.add_parser("destroy")
    a = ap.parse_args()
    {"create": create, "start": start, "status": status, "destroy": destroy}[a.cmd](a)
