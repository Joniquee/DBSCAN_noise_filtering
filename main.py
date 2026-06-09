from DBSCAN import DBSCAN
from sklearn.datasets import make_moons
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def make_moons_with_outliers(n_samples=200, noise=0.05, n_outliers=15):
    X, y = make_moons(n_samples=n_samples, noise=noise)
    
    outliers = np.random.uniform(
        low=[-2, -2], 
        high=[3, 2.5], 
        size=(n_outliers, 2)
    )
    
    X = np.vstack([X, outliers])
    return X

def main():
    df = make_moons_with_outliers()
    Xlim = (df[:,0].min() - 1, df[:,0].max() + 1)
    Ylim = (df[:,1].min() - 1, df[:,1].max() + 1)
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    sns.scatterplot(x=df[:,0], y=df[:,1], ax=axs[0])
    plt.xlim(Xlim)
    plt.ylim(Ylim)
    dbscan = DBSCAN()
    cleaned = dbscan.fit(df, 0.2, 3)
    X = [cleaned[i].data[0] for i in range(len(cleaned))]
    Y = [cleaned[i].data[1] for i in range(len(cleaned))]
    hue = [cleaned[i].cluster for i in range(len(cleaned))]
    sns.scatterplot(x=X, y=Y, hue=hue, ax = axs[1])
    plt.xlim(Xlim)
    plt.ylim(Ylim)
    plt.show()


if __name__ == "__main__":
    main()
