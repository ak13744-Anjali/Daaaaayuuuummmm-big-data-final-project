import sys, numpy as np, json, time
sys.path.insert(0,'.')
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_info
f=np.load('.cache_embeddings/civil_comments_toxicity_ge_0.5_pool_3515bac8f86f2df1__00af0c9cd3ea5c5b.npz',allow_pickle=False)
X=f['embeddings']
dev=np.load('.cache_embeddings/civil_3515bac8f86f2df1__kmeans50__d8b5d4b49c688ff3.npz')['labels']
w2=np.load('<scratch>/work2/.cache_embeddings/civil_3515bac8f86f2df1__kmeans50__d8b5d4b49c688ff3.npz')['labels']
print('threadpools', [(i['internal_api'],i['num_threads']) for i in threadpool_info()])
t=time.time(); lab=KMeans(n_clusters=50,random_state=0,n_init=10).fit_predict(X).astype(np.int32)
print('recompute here: equals dev cached:', np.array_equal(lab,dev), ' equals work2:', np.array_equal(lab,w2), ' dev==work2:', np.array_equal(dev,w2), 'sec',round(time.time()-t))
def ari(a,b):
    from sklearn.metrics import adjusted_rand_score as r; return r(a,b)
print('ARI dev vs work2', ari(dev,w2), 'ARI here vs dev', ari(lab,dev))
