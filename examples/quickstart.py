"""Quickstart: which promoter features go with which expression patterns?

This is the TARGET API: it will not run until the package provides these names.

Every step hands on a table whose rows are named genes, and the names are checked:
    promoters  one sequence per gene
    X          genes x features   (promoter representation)
    Y          genes x samples    (expression)
"""

import matplotlib.pyplot as plt
import pandas as pd

import motifcompass as mc

# ---------------------------------------------------------------- 1. Expression
Y = pd.read_csv("data/PTI_log2FC.csv", index_col=0)  # row names = gene names

# drop PTI_ from the columns
Y.columns = Y.columns.str.replace("PTI_", "", regex=False)
meta = pd.DataFrame(index=Y.columns)
meta["treatment"] = [name.split("_")[0] for name in Y.columns]
meta["time"] = [name.split("_")[1] for name in Y.columns]

# ---------------------------------------------------- 2. Promoter representation
# Pick ONE of the three. Each gives a table: genes x features.
promoters = mc.read_fasta("data/gene_sequences.fa")  # the FASTA IDs are the gene names
promoters.index = promoters.index.str.split("::").str[0]  # Remove the coordinates that
# might come with the fasta file.

# (a) k-mer counts: the default, always possible
# this is also the most general case, allowing for `de novo` motif discovery.
X = mc.KmerRepresentation(k=6, canonical=True, min_similarity=0.8).fit_transform(promoters)

# (b) PWM activation, from the motifs in a MEME file. Sequence you mask with N has activation 0.
# X = mc.PWMRepresentation(
#     "data/jaspar_athaliana.meme", pooling="max", both_strands=True, n_jobs=20
# ).fit_transform(promoters)  # pooling="max" scores only the best window of each promoter

# (c) your own representation (DAP-seq, ChIP-seq, embeddings, ...): a CSV, genes x features
# X = pd.read_csv("my_features.csv", index_col=0)  # row names = gene names

# Keep the genes present in both tables, in the same order; warns about what was dropped.
X, Y = mc.match_genes(X, Y)
print(X.shape, Y.shape)  # genes x features, genes x samples

# ----------------------------------------------------------------------- 3. Fit
# Tuned: Optuna searches these ranges by cross-validation, then refits on all genes.
model_cv = mc.SparseRDA_CV(
    alpha=(1e-3, 1.0),  # penalty strength, searched on a log scale
    n_components=(2, 10),
    l1_ratio=(0.1, 0.9),  # 0 = ridge only, 1 = lasso only
    n_trials=20,
    n_splits=3,
    random_state=1,
    max_iter=100,
    storage_dir="results/search",  # optional: saves the search, so it can be continued
)
model_cv.fit(X, Y)

# Fixed settings instead (fast, no search):
# column center X and Y
# model = mc.SparseRDA(n_components=2, alpha=0.01, l1_ratio=0.5).fit(X, Y)

# ------------------------------------------------------------------- 4. Visualize

fig, axes = triplot = mc.triplot(
    model_cv.best_estimator_.A_,
    model_cv.best_estimator_.B_,
    meta,
    model_cv.best_estimator_.variance_explained_,
    color="treatment",
    shape="time", 
    Y = Y,
    tfs = 10)

plt.show()