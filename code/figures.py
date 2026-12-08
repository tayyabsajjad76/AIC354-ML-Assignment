import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

os.makedirs("Images", exist_ok=True)
rng = np.random.default_rng(21)
def save(name):
    plt.tight_layout(); plt.savefig(f"Images/{name}.png", dpi=170); plt.close()

# Q1 K-Means: income, purchases, spending, visits
means = [(35,12,2,6),(75,40,5,15),(140,18,9,5),(120,62,12,25)]
X = np.vstack([rng.normal(m,(9,6,.9,2.2),(75,4)) for m in means]).clip(0)
Xs = StandardScaler().fit_transform(X)
Ks = range(1,10)
models = [KMeans(k,n_init=10,random_state=3).fit(Xs) for k in Ks]
sil = {k: silhouette_score(Xs,models[k-1].labels_) for k in range(2,10)}
fig,ax = plt.subplots(1,2,figsize=(10,4))
ax[0].scatter(X[:,0],X[:,1],c=models[3].labels_,cmap="viridis",s=14)
ax[0].set(title="Customer groups (K = 4)",xlabel="Income (thousand PKR)",ylabel="Purchases per year")
ax[1].plot(Ks,[m.inertia_ for m in models],"s-",color="#7a3b69")
ax[1].axvline(4,ls="--",color="gray"); ax[1].set(title="Elbow curve",xlabel="K",ylabel="WCSS")
save("Q1_kmeans")
print("silhouette",{k:round(v,2) for k,v in sil.items()})

# Q2 DBSCAN
G = np.vstack([rng.normal((2.5,7.5),.45,(80,2)), rng.normal((7.5,6),.45,(65,2)),
               rng.normal((4.5,2),.45,(70,2)), rng.uniform(0,10,(18,2))])
db = DBSCAN(eps=.6,min_samples=5).fit(G); lab = db.labels_
core = np.zeros(len(G),bool); core[db.core_sample_indices_] = True
noise = lab==-1; border = ~core & ~noise
print("hotspots",lab.max()+1,"core",core.sum(),"border",border.sum(),"noise",noise.sum())
def draw(a):
    a.scatter(G[core,0],G[core,1],c=lab[core],cmap="Set2",s=18,label="Core")
    a.scatter(G[border,0],G[border,1],facecolors="none",edgecolors="black",s=24,label="Border")
    a.scatter(G[noise,0],G[noise,1],marker="x",c="crimson",label="Noise")
plt.figure(figsize=(6,5)); draw(plt.gca()); plt.legend()
plt.title("DBSCAN on complaint locations"); plt.xlabel("Longitude (scaled)"); plt.ylabel("Latitude (scaled)")
save("Q2_dbscan")
fig,ax = plt.subplots(1,2,figsize=(10,4))
ax[0].scatter(G[:,0],G[:,1],c=KMeans(3,n_init=10,random_state=3).fit_predict(G),cmap="Set2",s=16)
ax[0].set_title("K-Means (every point gets a group)"); draw(ax[1]); ax[1].set_title("DBSCAN (noise kept apart)")
save("Q2_compare")

# Q3 Hierarchical
S = np.vstack([rng.normal(m,4,(n,4)) for m,n in [((92,85,88,84),5),((74,64,70,62),5),((50,38,45,36),4)]])
names = [f"S{i+1}" for i in range(len(S))]
fig,ax = plt.subplots(1,2,figsize=(10,4))
for a,meth in zip(ax,["single","complete"]):
    Z = linkage(S,meth); cut = (Z[-3,2]+Z[-2,2])/2
    dendrogram(Z,labels=names,ax=a,color_threshold=cut)
    a.axhline(cut,ls="--",color="gray"); a.set_title(f"{meth.title()} linkage"); a.set_ylabel("Distance")
    print(meth,"cut",round(cut,1),fcluster(Z,3,"maxclust"))
save("Q3_dendrogram")

# Q4 network diagram
plt.figure(figsize=(9,4.5)); a=plt.gca(); a.axis("off")
layers=[[(0,y) for y in (3.6,2.4,1.2,0)],[(3,y) for y in (4,2.9,1.8,.7,-.4)],[(6,1.8)]]
for l,r in zip(layers,layers[1:]):
    for p in l:
        for q in r: a.plot([p[0],q[0]],[p[1],q[1]],color="#bbb",lw=.7,zorder=1)
for l,c in zip(layers,["#7a3b69","#2f6f8f","#d9822b"]):
    for p in l: a.add_patch(Circle(p,.25,color=c,zorder=2))
for t,p in zip(["Attendance","Assignments","Quizzes","Study hours"],layers[0]): a.text(-.4,p[1],t,ha="right",va="center")
a.text(6.4,1.8,"Pass / Fail",va="center")
a.text(3,-1.2,"Forward pass: left to right   |   Backpropagation: right to left",ha="center")
a.set_xlim(-2,8); a.set_ylim(-1.5,4.5); a.set_aspect("equal"); save("ANN-Backpropagation")

# Q5 training loop
def boxes(name,items,w):
    plt.figure(figsize=(w,1.6)); a=plt.gca(); a.axis("off")
    for i,t in enumerate(items):
        a.add_patch(FancyBboxPatch((i*2,0),1.5,1,boxstyle="round,pad=0.05",color="#2f6f8f"))
        a.text(i*2+.75,.5,t,color="white",ha="center",va="center",fontsize=9)
        if i<len(items)-1: a.annotate("",(i*2+1.95,.5),(i*2+1.55,.5),arrowprops={"arrowstyle":"->"})
    a.set_xlim(-.2,len(items)*2-.3); a.set_ylim(-.2,1.2); save(name)
boxes("Q5_loop",["Forward\npass","Find\nloss","Output\nerror","Send error\nback","Get\ngradients","Update\nweights"],10)

# learning rate experiment (NumPy ANN)
n=400
Xp=rng.uniform(0,1,(n,4))
yp=((Xp@np.array([1.2,1.0,.9,1.5])+rng.normal(0,.25,n))>2.3).astype(float).reshape(-1,1)
def train(lr,epochs=150):
    r=np.random.default_rng(5)
    W1,b1=r.normal(0,.5,(4,5)),np.zeros((1,5)); W2,b2=r.normal(0,.5,(5,1)),np.zeros((1,1)); hist=[]
    for _ in range(epochs):
        z1=Xp@W1+b1; a1=np.maximum(0,z1)
        yh=1/(1+np.exp(-np.clip(a1@W2+b2,-30,30)))
        hist.append(min(-np.mean(yp*np.log(yh+1e-9)+(1-yp)*np.log(1-yh+1e-9)),3))
        d2=(yh-yp)/n; d1=(d2@W2.T)*(z1>0)
        W2-=lr*(a1.T@d2); b2-=lr*d2.sum(0); W1-=lr*(Xp.T@d1); b1-=lr*d1.sum(0)
    return hist,((yh>.5)==yp).mean()
plt.figure(figsize=(7,4))
for lr in (.005,.8,40):
    h,acc=train(lr); plt.plot(h,label=f"rate {lr}: accuracy {acc:.0%}"); print(lr,round(acc*100),h[0],h[-1])
plt.legend(); plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Effect of learning rate"); save("Q5_learning_rate")
boxes("Clustering",["K-Means\ncentre based","Hierarchical\ntree based","DBSCAN\ndensity based"],7)

