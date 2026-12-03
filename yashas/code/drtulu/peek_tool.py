import json, sys
t = json.loads(open(sys.argv[1]).readline())["payload"]
for n in t["nodes"]:
    m = n.get("message") or {}
    if m.get("role") == "tool":
        print(repr(m.get("content"))[:900]); break
