import json, random, re
from math import comb
from pathlib import Path
from collections import defaultdict
D=Path("runs/distill_s26_pretrained/preds")
def lab(p):
    try: o=json.loads(p)
    except Exception: return None
    if not isinstance(o,dict): return None
    t=o.get("tool"); a=o.get("args")
    return f"abstain:{a.get('reason')}" if t=="abstain" and isinstance(a,dict) else t
R={f.stem:[json.loads(l) for l in f.open()] for f in D.glob("*.jsonl")}
ref=R["scratch_teacher"]
for k,v in R.items(): assert [r["input"] for r in v]==[r["input"] for r in ref],k
C={k:[int(lab(r["pred"])==r["label"]) for r in v] for k,v in R.items()}
def mc(a,b,idx):
    f=sum(C[a][i]>C[b][i] for i in idx); g=sum(C[a][i]<C[b][i] for i in idx); n=f+g
    p=min(1,2*sum(comb(n,j) for j in range(min(f,g)+1))/2**n) if n else 1
    return f,g,p
allI=list(range(len(ref))); tool=[i for i in allI if not ref[i]["label"].startswith("abstain")]
oos=[i for i in allI if ref[i]["kind"]=="out_of_scope"]; noos=[i for i in allI if i not in set(oos)]
miss=[i for i in noos if i not in set(tool)]
sets={"all":allI,"tool":tool,"missing":miss,"oos":oos,"all-but-oos":noos}
for k in sorted(C): print(k,{s:round(100*sum(C[k][i] for i in I)/len(I),2) for s,I in sets.items()})
print("n",{s:len(I) for s,I in sets.items()})
for a in ("ft_teacher_s42","ft_teacher_s1","ft_teacher_s2"):
    for b in ("scratch_teacher","scratch_base"):
        print(a,b,{s:(x[0],x[1],float(f"{x[2]:.2g}")) for s,I in sets.items() for x in [mc(a,b,I)]})
# near-duplicate clusters: same kind and token Jaccard >= 0.5, single link
T=[set(re.findall(r"\w+",r["input"].lower())) for r in ref]
par=allI[:]
def find(x):
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
for i in allI:
    for j in range(i):
        if ref[i]["kind"]==ref[j]["kind"] and len(T[i]&T[j])/len(T[i]|T[j])>=0.5: par[find(i)]=find(j)
cl=defaultdict(list)
for i in allI: cl[find(i)].append(i)
cl=list(cl.values()); print("clusters",len(cl),"largest",sorted(map(len,cl))[-5:])
rng=random.Random(26)
for a in ("ft_teacher_s42","ft_teacher_s1","ft_teacher_s2"):
    for b in ("scratch_teacher","scratch_base"):
        d=[]
        for _ in range(4000):
            s=[i for c in rng.choices(cl,k=len(cl)) for i in c]
            d.append(100*sum(C[a][i]-C[b][i] for i in s)/len(s))
        d.sort(); print("cluster CI",a,b,round(d[100],1),round(d[3899],1))
