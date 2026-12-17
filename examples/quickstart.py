from pathlib import Path

import matplotlib.pyplot as plt

import motifcompass as mc
from motifcompass.datasets import make_demo

Path("results").mkdir(exist_ok=True)

# ---------------------------------------------------------------- 1. Data
# Y: genes x samples expression, meta: samples x annotations, promoters: gene -> sequence.
demo = make_demo(seed=0)
Y, meta, promoters = demo.Y, demo.meta, demo.promoters
# With your own data, replace step 1 with something like:
#   Y = pd.read_csv("expression.csv", index_col=0)         # genes x samples
#   meta = pd.read_csv("samples.csv", index_col=0)         # one row per sample column of Y
#   promoters = mc.read_fasta("promoters.fa")              # FASTA IDs = gene names

# ------------------------------------------------- 2. Promoter representation
# Count every 6-mer in each promoter (reverse complements merged): genes x k-mers.
X = mc.KmerRepresentation(k=6, canonical=True, min_similarity=None).fit_transform(promoters)
X, Y = mc.match_genes(X, Y)  # keep the genes present in both tables

# ------------------------------------------------------------------- 3. Fit
# Optuna tunes the penalties by cross-validation, then refits on all genes.
# (n_trials / max_iter are small so the demo is fast; raise them for real analyses.)
model_cv = mc.SparseRDA_CV(
    alpha=(0.01, 10),
    n_components=(2, 10),
    l1_ratio=(0.1, 0.9),
    n_trials=2,
    n_splits=3,
    tol=1e-4,
    max_iter=10,
    random_state=1,
)
model_cv.fit(X, Y)
best = model_cv.best_estimator_

# ------------------------------------------------------------ 4. Visualise
# Turn the k-mer loadings into motifs, then draw the triplot.
pwms = mc.generate_PWMs_from_A(best.A_, ic_threshold=10, threshold_increase=0.75, signed=True)

fig, axes = mc.triplot(
    best.A_,
    best.B_,
    meta,
    best.variance_explained_,
    color="treatment",
    size="time",
    Y=Y,
    motifs=pwms,
    components=((1, 2),),
)
plt.show()
