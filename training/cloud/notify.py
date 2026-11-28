"""Small helpers that run on the cloud GPU server: send a progress email, and destroy the server.

Secrets come from a file OUTSIDE the repo (default /root/secrets.env): HF_TOKEN, DEVCLOUD_TOKEN, RESEND_KEY,
NOTIFY_EMAIL, DROPLET_ID. Nothing secret is ever written into the project.

    python3 notify.py email "subject" [file-to-attach-tail]
    python3 notify.py destroy "reason"
"""
import json
import os
import sys
import urllib.request

SECRETS = os.environ.get("STEVOX_SECRETS", "/root/secrets.env")


def secret(name):
    if os.environ.get(name):
        return os.environ[name]
    try:
        for line in open(SECRETS, encoding="utf-8"):
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def email(subject, body=""):
    key, to = secret("RESEND_KEY"), secret("NOTIFY_EMAIL")
    if not (key and to):
        return "no email settings"
    req = urllib.request.Request("https://api.resend.com/emails", method="POST",
                                 data=json.dumps({"from": "stevox training <onboarding@resend.dev>", "to": [to],
                                                  "subject": f"[stevox] {subject}",
                                                  "text": body[-15000:] or subject}).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "User-Agent": "stevox-training"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return f"email {r.status}"
    except Exception as e:
        return f"email failed: {e}"


def destroy(reason):
    tok, did = secret("DEVCLOUD_TOKEN"), secret("DROPLET_ID")
    email(f"destroying the GPU server: {reason}")
    if not (tok and did):
        return "missing token or droplet id"
    req = urllib.request.Request(f"https://api.devcloud.amd.com/v2/droplets/{did}", method="DELETE",
                                 headers={"Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return f"destroy HTTP {r.status}"
    except Exception as e:
        return f"destroy failed: {e}"


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "email":
        body = ""
        if len(sys.argv) > 3 and os.path.exists(sys.argv[3]):
            body = open(sys.argv[3], encoding="utf-8", errors="replace").read()
        print(email(sys.argv[2], body))
    elif cmd == "destroy":
        print(destroy(sys.argv[2] if len(sys.argv) > 2 else "done"))
