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

X = mc.KmerRepresentation(k=6, canonical=True, min_similarity=None).fit_transform(promoters)
X, Y = mc.match_genes(X, Y)

# ---------------------------------------------------- 3. Train the model
model = mc.SparseRDA(n_components=2, alpha=0).fit(X, Y)

pwms = mc.generate_PWMs_from_A(model.A_, ic_threshold=10, threshold_increase=0.75, signed=True)

fig, axes = triplot = mc.triplot(
    model.A_,
    model.B_,
    meta,
    model.variance_explained_,
    color="treatment",
    size="time",
    Y=Y,
    tfs=None,
    motifs=pwms,
    components=((1, 2),),
)
plt.savefig("results/minimal_triplot_kmer.pdf", bbox_inches="tight")


# ------------------------------------------------------------------- 4. Selecting factors
# only the treatment effect
Y_treatment, resid_treatment = mc.select_terms(Y, meta, "treatment")


model.fit(X, Y_treatment, tol=1e-5, max_iter=100)


fig, axes = triplot = mc.triplot(
    model.A_,
    model.B_,
    meta,
    model.variance_explained_,
    color="treatment",
    Y=Y_treatment,
    tfs=None,
    motifs=pwms,
    residuals=resid_treatment,
    X=X,
    components=((1, 2),),
)
plt.savefig("results/minimal_triplot_kmer_treatment_only.pdf", bbox_inches="tight")
