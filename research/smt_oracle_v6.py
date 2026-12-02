"""SMT upstream oracle court, synthetic analytic fixtures only.
No private corpus, training, or product authority. No topology labels passed
to upstream. Preserve event order and global edge signatures.
"""
import sys, json, math
from collections import Counter
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import subgrid_mt as smt
POS=[(0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(0.,0.,1.)]
EDGES=[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]

def xyz(v): return (float(v.x),float(v.y),float(v.z))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def planes(cuts):
    ts=[];ns=[]
    for i,j in EDGES:
        a,b=sum(POS[i]),sum(POS[j])
        t=sorted((c-a)/(b-a) for c in cuts if min(a,b)<c<max(a,b))
        ts.append(t);ns.append([(1/math.sqrt(3),)*3]*len(t))
    return ts,ns

def topology(vertices,faces):
    p=list(range(len(vertices)))
    def root(i):
        while p[i]!=i:
            p[i]=p[p[i]];i=p[i]
        return i
    counts=Counter()
    for face in faces:
        for a,b in zip(face,face[1:]+face[:1]):
            p[root(a)]=root(b)
            counts[tuple(sorted((a,b)))]+=1
    used={i for f in faces for i in f}
    return dict(vertices=len(vertices),faces=len(faces),components=len({root(i) for i in used}),
                boundary_edges=sum(v==1 for v in counts.values()),nonmanifold_edges=sum(v>2 for v in counts.values()))

def run(name,ts,ns,cuts=None):
    p=smt.subgrid_primal(POS,list(range(4)),ts)
    d=smt.subgrid_dual(POS,list(range(4)),ts,ns,reg_alpha=.1,project_duals=True)
    out=dict(name=name,events=sum(map(len,ts)),primal=topology(p.vertices,p.faces),
             dual=topology(d.vertices,d.faces),dual_points=len(d.dual_positions),
             non_even=p.non_even,non_normal=p.non_normal)
    if cuts:
        out["max_plane_residual"]=max((min(abs(sum(xyz(v))-c) for c in cuts) for v in p.vertices),default=None)
    return out

rows=[]
for cuts in ([.3],[.3,.7],[.49,.51],[.2,.3,.4,.5,.6,.7,.8,.9]):
    t,n=planes(cuts);row=run("parallel_"+str(len(cuts))+"_"+str(cuts[0]),t,n,cuts)
    rows.append(row)
# A finite patch intersecting two incident edges, one on each of two faces.
ts=[[.35],[.35],[],[],[],[]]
rows.append(run("open_two_events",ts,[[(0.,0.,1.)] for _ in range(2)]+[[] for _ in range(4)]))
# Interior patch and empty tet have exactly identical edge events.
rows.append(run("empty_or_interior_patch", [ [] for _ in range(6)], [[] for _ in range(6)]))
# Identical multi-hit event arrays can describe different interior connections.
t,n=planes([.3,.7]);rows.append(run("ambiguous_same_observation",t,n,[.3,.7]))
assert rows[0]["primal"]["components"]==1
assert rows[-2]["primal"]["faces"]==0
print("SMT_ORACLE_REPORT "+json.dumps(rows,sort_keys=True))
Path("smt_oracle_results.json").write_text(json.dumps(rows,indent=2))
