"""Append-only machine log of analysis runs. Usage in any script:
    from runlog import log_run
    log_run(script=__file__, seed=SEED, data=DATA_PATH, note="what this run is for", outputs=["results.csv"])
Writes one JSON line per run to runlog.jsonl (time, script hash, seed, data file hash, outputs)."""
import json, hashlib, time, os, platform, sys
def _h(path):
    try:
        with open(path, "rb") as f: return hashlib.sha256(f.read()).hexdigest()[:16]
    except Exception: return None
def log_run(script, seed=None, data=None, note="", outputs=()):
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S %z"), script=os.path.basename(script), script_sha=_h(script),
               seed=seed, data=data, data_sha=_h(data) if data else None, note=note, outputs=list(outputs),
               python=platform.python_version(), argv=sys.argv[1:])
    with open(os.path.join(os.path.dirname(os.path.abspath(script)), "runlog.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec
