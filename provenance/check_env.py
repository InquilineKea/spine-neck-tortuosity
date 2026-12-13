#!/usr/bin/env python3
"""Static environment report: nothing is imported from the inspected packages.
Verifies installed files against each distribution's RECORD hashes, lists install
source, .pth / sitecustomize hooks, credential-like environment variable NAMES,
and whether the network is reachable.  Writes JSON to argv[1]."""
import base64, hashlib, importlib.metadata as md, json, os, socket, subprocess, sys

PKGS = ["numpy", "scipy", "matplotlib", "contourpy", "kiwisolver", "pillow", "cycler", "fonttools", "pyparsing", "python-dateutil",
        "packaging", "nbconvert", "nbclient", "nbformat", "jupyter_core", "traitlets", "ipykernel", "jupyter_client", "pyzmq", "tornado", "jinja2"]
DEB = ["python3-ipykernel", "python3-jupyter-client", "python3-zmq", "python3-tornado", "python3-jinja2", "python3-packaging", "python3.10", "python3.10-minimal", "libpython3.10-stdlib"]
rep = dict(python=sys.version, executable=sys.executable, packages=[], hooks=[])
for name in PKGS:
    try:
        d = md.distribution(name)
    except md.PackageNotFoundError:
        rep["packages"].append(dict(name=name, status="MISSING")); continue
    ok = bad = 0; badfiles = []
    for f in d.files or []:
        if f.hash is None: continue
        p = f.locate()
        if not os.path.exists(p): continue
        h = base64.urlsafe_b64encode(hashlib.new(f.hash.mode, open(p, "rb").read()).digest()).rstrip(b"=").decode()
        if h == f.hash.value: ok += 1
        else: bad += 1; badfiles.append(str(f))
    rep["packages"].append(dict(name=name, version=d.version, installer=(d.read_text("INSTALLER") or "apt/dpkg").strip(), location=str(d.locate_file("")),
                                record_hash_ok=ok, record_hash_mismatch=bad, mismatched_files=badfiles, direct_url=bool(d.read_text("direct_url.json"))))
for site in {str(md.distribution("numpy").locate_file("")), "/usr/lib/python3/dist-packages", "/usr/lib/python3.10"}:
    for fn in sorted(os.listdir(site)):
        if fn.endswith(".pth") or "customize" in fn: rep["hooks"].append(os.path.join(site, fn))
try:
    r = subprocess.run(["dpkg", "-V"] + DEB, capture_output=True, text=True, timeout=120)
    rep["dpkg_verify"] = dict(packages=DEB, returncode=r.returncode, output=r.stdout.strip())
except Exception as e:
    rep["dpkg_verify"] = dict(error=repr(e))
try:
    socket.create_connection(("1.1.1.1", 443), timeout=2).close(); rep["network_reachable"] = True
except OSError:
    rep["network_reachable"] = False
rep["credential_like_env_names"] = sorted(k for k in os.environ if any(t in k.upper() for t in ("KEY", "TOKEN", "SECRET", "PASSW", "CRED", "AWS_")))
rep["env_names"] = sorted(os.environ)
json.dump(rep, open(sys.argv[1], "w"), indent=1)
print(f"packages: {sum(p.get('record_hash_mismatch', 0) == 0 and p.get('status') != 'MISSING' for p in rep['packages'])}/{len(PKGS)} clean; "
      f"network_reachable={rep['network_reachable']}; credential-like env vars={len(rep['credential_like_env_names'])}")
