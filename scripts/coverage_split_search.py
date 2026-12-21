"""Search used for decision D019 (run from the project root after the sampling stage of the notebook).
Coverage-only search over whole-date assignments (11/4/4). No model scores are used.
Objective (fixed before running): maximize, over the six validation+test weather cells,
the smallest minority-class crop count, requiring >=2 dates in every such cell with data;
extra rule: train needs >=3 rainy dates and >=20 crops of each class in every weather; tie-break: maximize the smallest minority count over the three train cells."""
import csv, itertools, sys
from collections import defaultdict
W=("Sunny","Cloudy","Rainy")
cnt=defaultdict(lambda:[0,0])
for r in csv.DictReader(open("outputs/split_manifest.csv")):
    if r["label_valid"]=="True": cnt[(r["capture_date"],r["weather"])][int(r["label"])]+=1
dates=sorted({d for d,_ in cnt}); assert len(dates)==19
REF="2012-12-18"
vec={d:[cnt.get((d,w),[0,0]) for w in W] for d in dates}
has={d:[(d,w) in cnt for w in W] for d in dates}
def cells(group):
    out=[]
    for wi in range(3):
        f=o=n=0
        for d in group:
            if has[d][wi]: f+=vec[d][wi][0]; o+=vec[d][wi][1]; n+=1
        out.append((f,o,n))
    return out
others=[d for d in dates if d!=REF]
best=None; evaluated=0; ties=[]
for test in itertools.combinations(others,4):
    rest=[d for d in others if d not in test]
    ct=cells(test)
    if any(n<2 for f,o,n in ct): continue
    tm=min(min(f,o) for f,o,n in ct)
    for val in itertools.combinations(rest,4):
        cv=cells(val)
        if any(n<2 for f,o,n in cv): continue
        vm=min(min(f,o) for f,o,n in cv)
        m=min(tm,vm)
        train=[REF]+[d for d in rest if d not in val]
        cr=cells(train)
        trm=min(min(f,o) for f,o,n in cr)
        if trm<20 or cr[2][2]<3: continue
        evaluated+=1
        key=(m,trm)
        if best is None or key>best[0]:
            best=(key,test,val,train); ties=[best]
        elif key==best[0]:
            ties.append((key,test,val,train))
print("feasible assignments evaluated:",evaluated)
print("best key (min val/test minority, min train minority):",best[0],"| number of ties:",len(ties))
for key,test,val,train in ties[:5]:
    print("test",test,"\n val",val)
    for name,g in (("train",train),("validation",val),("test",test)):
        print(" ",name,[ (w,)+c for w,c in zip(W,cells(g))])
