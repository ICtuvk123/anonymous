#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-scMRDR}"

conda run -n "$ENV_NAME" python - <<'PY'
mods = ["torch", "anndata", "h5py", "scanpy", "networkx", "numpy"]
ok = True
for m in mods:
    try:
        mod = __import__(m)
        print(f"{m}: OK {getattr(mod, '__version__', 'no_version')}")
    except Exception as e:
        ok = False
        print(f"{m}: ERR {type(e).__name__}: {e}")
raise SystemExit(0 if ok else 1)
PY

