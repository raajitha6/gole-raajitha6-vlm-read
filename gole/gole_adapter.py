
# Small adapter: no official Python package is listed. The symbol table comes from gole-core.
import json
_D = json.load(open("gole_vectors.json"))
_S = _D["symbols"]
_R = {v: k for k, v in _S.items()}
def toGole(v):
    s = str(v); return "0" + s if len(s) % 2 else s
def golePairs(v):
    s = toGole(v); return [s[i:i+2] for i in range(0, len(s), 2)]
def goleCount(v): return len(golePairs(v))
def toGolePUA(v): return "".join(_S[p] for p in golePairs(v))
def fromGole(t): return int(t)
def fromGolePUA(t): return "".join(_R[c] for c in t)
