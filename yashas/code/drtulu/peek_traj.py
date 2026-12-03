import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
print("rows", len(rows))
d = rows[0]
def show(x, depth=0, key=""):
    if isinstance(x, dict):
        print("  " * depth + f"{key}{{dict}} keys={list(x.keys())[:30]}")
        for k, v in list(x.items())[:30]:
            if isinstance(v, (dict, list)) and depth < 2:
                show(v, depth + 1, k + " ")
            elif depth < 3:
                print("  " * (depth + 1) + f"{k}: {str(v)[:160]!r}")
    elif isinstance(x, list):
        print("  " * depth + f"{key}[list {len(x)}]")
        if x and depth < 2:
            show(x[0], depth + 1, "[0] ")
show(d)
