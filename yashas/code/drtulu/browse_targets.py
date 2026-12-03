"""List what the DR Tulu webterminal was asked to open across all trajectories."""
import json, re, sys
from collections import Counter
cmds, firsts = [], Counter()
for line in open(sys.argv[1]):
    t = json.loads(line)["payload"]
    for n in t.get("nodes") or []:
        for tc in (n.get("message") or {}).get("tool_calls") or []:
            f = tc.get("function") or tc
            if f.get("name") == "webterminal":
                a = f.get("arguments")
                a = json.loads(a) if isinstance(a, str) else (a or {})
                c = str(a.get("command", a))
                cmds.append(c)
                firsts[c.split()[0] if c.split() else ""] += 1
print("webterminal calls:", len(cmds), "| first word:", dict(firsts.most_common(8)))
print("targets that look like URLs:", sum(bool(re.search(r"https?://", c)) for c in cmds))
print("contain curl/wget:", sum(bool(re.search(r"\b(curl|wget)\b", c)) for c in cmds))
for c in cmds[:6]:
    print("  e.g.", c[:140])
