#!/usr/bin/env python
"""Poll vLLM /metrics on each port and append compact samples to a JSONL file until killed.

Keeps every `vllm:` counter and gauge (queue depth, KV-cache use, prefix-cache queries and hits,
preemptions, token counters, request counts) plus histogram _sum/_count. Bucket lines are dropped
to keep the file small. Full end-of-run snapshots with buckets are saved separately by answer.sh.
"""
import argparse
import json
import re
import time
import urllib.request

LINE = re.compile(r"^(vllm:[a-zA-Z0-9_:]+)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)$")


def scrape(port: int) -> dict:
    text = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read().decode()
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or "_bucket" in line:
            continue
        m = LINE.match(line)
        if not m:
            continue
        name, labels, value = m.groups()
        labels = re.sub(r'model_name="[^"]*",?', "", labels or "").replace("{}", "")
        out[name + labels] = float(value)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ports", required=True)
    ap.add_argument("--interval", type=float, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ports = [int(p) for p in args.ports.split(",")]
    with open(args.out, "a", buffering=1, encoding="utf-8") as f:
        while True:
            t = time.time()
            for p in ports:
                try:
                    f.write(json.dumps({"t": t, "port": p, "m": scrape(p)}) + "\n")
                except Exception as e:  # noqa: BLE001
                    f.write(json.dumps({"t": t, "port": p, "error": repr(e)}) + "\n")
            time.sleep(max(0.0, args.interval - (time.time() - t)))


if __name__ == "__main__":
    main()
