import matplotlib.pyplot as plt
import pandas as pd

import motifcompass as mc

# ---------------------------------------------------------------- 0. metadata
TF_list = pd.read_table("data/Ath_TF_list.txt")["Gene_ID"].values.tolist()
aliases = pd.read_table("data/gene_aliases_20140101")
# keep only unique locus_name, symbol pairs
aliases = aliases.drop_duplicates(subset=["symbol"])
# make a dict from locus_name to the symbol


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

X = mc.PWMRepresentation(
    "data/jaspar_athaliana_cleaned.meme", pooling="max", both_strands=True, n_jobs=20
).fit_transform(promoters)

aliases_dict = {
    loc: sym for loc, sym in zip(aliases["locus_name"], aliases["symbol"]) if sym in X.columns
}  # this deals with the fact of repeated entries and makes sure that we use all the ones that
# we can actually find. The issue is that locus_name to symbol is one to many but
# the PWM in JASPAR will use A particular name.

Y.index = Y.index.map(lambda x: aliases_dict.get(x, x))  # if not found, keep the original name
X.index = X.index.map(lambda x: aliases_dict.get(x, x))  # if not found, keep the original name
# make them unique (keep the first occurrence)
Y = Y[~Y.index.duplicated(keep="first")]
X = X[~X.index.duplicated(keep="first")]
# print(X.shape, Y.shape)  # genes x features, genes x samples
X, Y = mc.match_genes(X, Y)

# ----------------------------------------------------------------------- 3. Fit
# Tuned: Optuna searches these ranges by cross-validation, then refits on all genes.
model_cv = mc.SparseRDA_CV(
    alpha=(0.01, 10),  # penalty strength, searched on a log scale
    n_components=(2, 10),
    l1_ratio=(0.1, 0.9),  # 0 = ridge only, 1 = lasso only
    n_trials=20,
    tol=1e-4,
    n_splits=3,
    random_state=1,
    max_iter=10,
    standardize_x=False,
    storage_dir="results/search",  # optional: saves the search, so it can be continued
    study_name="tfb",  # optional: name of the study, so it can be continued
)
model_cv.fit(X, Y)

# ------------------------------------------------------------------- 4. Visualize

fig, axes = triplot = mc.triplot(
    model_cv.best_estimator_.A_,
    model_cv.best_estimator_.B_,
    meta,
    model_cv.best_estimator_.variance_explained_,
    color="treatment",
    size="time",
    Y=Y,
    tfs=True,
    components=((1, 2),),
)
plt.savefig("results/triplot_tfb.pdf", bbox_inches="tight")
plt.show()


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
    tfs=True,
    residuals=resid_treatment,
    X=X,
    components=((1, 2),),
)
plt.savefig("results/triplot_tfb_treatment_only.pdf", bbox_inches="tight")
