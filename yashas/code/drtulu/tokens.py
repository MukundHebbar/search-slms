import json, sys, statistics as st
for path in sys.argv[1:]:
    P, C, MX, T = [], [], [], []
    for line in open(path):
        t = json.loads(line)["payload"]
        us = [c.get("usage") or {} for c in t.get("calls", [])]
        p = [u.get("prompt_tokens") or u.get("input_tokens") or 0 for u in us]
        c = [u.get("completion_tokens") or u.get("output_tokens") or 0 for u in us]
        P.append(sum(p)); C.append(sum(c)); MX.append(max(p) if p else 0)
        T.append(float((t.get("timing") or {}).get("generation", {}).get("end") or 0))
    n = len(P)
    print(f"{path.split('/runs/')[1].split('/')[0]}: per question: generated tokens mean {st.mean(C)/1e3:.0f}K (median {st.median(C)/1e3:.0f}K) | "
          f"largest context mean {st.mean(MX)/1e3:.0f}K, max {max(MX)/1e3:.0f}K | prompt tokens processed {st.mean(P)/1e6:.1f}M | "
          f"wall per question mean {st.mean(T)/60:.0f} min, median {st.median(T)/60:.0f} min")
