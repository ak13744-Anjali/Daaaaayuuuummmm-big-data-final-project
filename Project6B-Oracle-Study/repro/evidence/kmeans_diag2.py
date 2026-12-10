import numpy as np, sys
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
X=np.load('.cache_embeddings/civil_comments_toxicity_ge_0.5_pool_3515bac8f86f2df1__00af0c9cd3ea5c5b.npz',allow_pickle=False)['embeddings']
a=KMeans(n_clusters=50,random_state=0,n_init=10).fit_predict(X); b=KMeans(n_clusters=50,random_state=0,n_init=10).fit_predict(X)
print('same process, same threads, two refits identical:', np.array_equal(a,b), 'ARI', ari(a,b))
