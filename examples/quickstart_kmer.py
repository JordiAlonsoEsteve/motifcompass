import subprocess

import matplotlib.pyplot as plt
import pandas as pd

import motifcompass as mc

# ---------------------------------------------------------------- 1. Expression
Y = pd.read_csv("data/tpm_counts.csv", index_col=0)  # row names = gene names
Y.columns = Y.columns.str.replace("Hormone_", "", regex=False)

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
X = mc.KmerRepresentation(k=6, canonical=True, min_similarity=None).fit_transform(promoters)
X, Y = mc.match_genes(X, Y)

# ----------------------------------------------------------------------- 3. Fit
# Tuned: Optuna searches these ranges by cross-validation, then refits on all genes.
model_cv = mc.SparseRDA_CV(
    alpha=(0.01, 10),  # penalty strength, searched on a log scale
    n_components=(2, 10),
    l1_ratio=(0.1, 0.9),  # 0 = ridge only, 1 = lasso only
    n_trials=10,
    tol=1e-4,
    n_splits=3,
    random_state=1,
    max_iter=10,
    storage_dir="results/search",  # optional: saves the search, so it can be continued
    study_name="kmers",
)
model_cv.fit(X, Y)


# For k-mers, let's generate a .meme file for each signed component
pwms = mc.generate_PWMs_from_A(
    model_cv.best_estimator_.A_, ic_threshold=10, threshold_increase=0.75, signed=True
)
mc.write_meme(pwms, "results/motifs_kmers.meme")  # saves the motifs in MEME format
cmd = [
    "tomtom",
    "-oc",
    "results",
    "-thresh",
    "0.05",
    "results/motifs_kmers.meme",
    "data/jaspar_athaliana.meme",
    "-verbosity",
    "2",
]
subprocess.run(
    cmd, check=True
)  # Run TOMTOM to check the motifs against known motifs in the JASPAR database.

# ------------------------------------------------------------------- 4. Visualize
fig, axes = triplot = mc.triplot(
    model_cv.best_estimator_.A_,
    model_cv.best_estimator_.B_,
    meta,
    model_cv.best_estimator_.variance_explained_,
    color="treatment",
    size="time",
    Y=Y,
    tfs=None,
    motifs=pwms,
    components=((1, 2),),
)
plt.savefig("results/triplot_kmer.pdf", bbox_inches="tight")


# ------------------------------------------------------------------- 5. Removing factors
# only the treatment effect
Y_treatment, resid_treatment = mc.select_terms(Y, meta, "treatment")

# refit with the hyperparameters found above, now on the treatment-only Y
model_treatment = mc.SparseRDA(
    n_components=model_cv.best_estimator_.n_components,
    alpha=model_cv.best_estimator_.alpha,
    l1_ratio=model_cv.best_estimator_.l1_ratio,
)
model_treatment.fit(X, Y_treatment, tol=1e-5, max_iter=100)

# plot: the model sees only the treatment effect, the plot gets the residuals added back

fig, axes = triplot = mc.triplot(
    model_treatment.A_,
    model_treatment.B_,
    meta,
    model_treatment.variance_explained_,
    color="treatment",
    Y=Y_treatment,
    tfs=None,
    motifs=pwms,
    residuals=resid_treatment,
    X=X,
    components=((1, 2),),
)
plt.savefig("results/triplot_kmer_treatment_only.pdf", bbox_inches="tight")
