# MotifCompass
<p align="center">
  <img src="images/MotifCompass.png" width="400" alt="MotifCompass">
</p>

Visualize the relationship between promoter features and gene expression samples in a PCA-way through bi/tri-plots. 

## Installation

Requires python >= 3.11
```bash
pip install -e ".[dev]"
```

> [!NOTE]
> In addition, `cd-hit` and `meme` are necessary command-line tools that should be available.

## Try it

```python
import matplotlib.pyplot as plt

import motifcompass as mc
from motifcompass.datasets import make_demo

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
# Optuna tunes the penalties and components by cross-validation, then refits on all genes.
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

``` 
## Using your own data: An example
### *Pattern Triggered Immunity*:

Download the raw data, DNA, annotation and generate $\log(TPM + 1)$ and then z-scores. Note that a lot
of care must be taken in how the data is pre-processed, since the interpretation can vary dramatically.
```bash
mkdir data
wget -O data/TAIR10_chr_all.fas.gz https://www.arabidopsis.org/api/download-files/download?filePath=Genes/TAIR10_genome_release/TAIR10_chromosome_files/TAIR10_chr_all.fas.gz 
gunzip data/TAIR10_chr_all.fas.gz
cp data/TAIR10_chr_all.fas data/raw/dna_araport11/
wget -O data/TAIR10_GFF3_genes.gff https://www.arabidopsis.org/api/download-files/download?filePath=Maps/gbrowse_data/TAIR10/TAIR10_GFF3_genes.gff
mkdir -p data
wget -O data/PRJEB25079_UncorrectedCounts.csv https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/694/E-MTAB-9694/Files/PRJEB25079_UncorrectedCounts.csv
python examples/PTI_example/gene_lengths.py
python examples/PTI_example/process_PTI.py
```


Note that the column names of the samples have been structured as PTI_\<treatment>\_\<time>\_\<replicate>.

Now generate some promoter .fasta file:
```bash
python examples/PTI_example/generate_promoters.py data/TAIR10_chr_all.fas data/TAIR10_GFF3_genes.gff -o data/promoters.fa --upstream 1000 --downstream 200
```

Now runnig (bear in mind this does hyperparameter tuning so it might take a bit of time):
```bash
python examples/PTI_example/quickstart_kmer.py
```
we get:
<p align="center">
  <img src="results/triplot_kmer.png" width="48%" alt="Triplot, k-mer representation">
  <img src="results/triplot_kmer_time_only.png" width="48%" alt="Triplot, k-mer treatmentrepresentation">
</p>

It happens that the treatment effect is kind of the same across all of the PDAMPs (see: https://pmc.ncbi.nlm.nih.gov/articles/PMC7610817/), so there is not a lot of interesting things happening there. However, the time has a dramatic effect. The isolated time effect
across treatments can be observed on the right.

We can also use some PFM to generate a different promoter representation. For instance,
we can use JASPAR's *Arabidopsis thaliana*, or any other collection of position probability matrices.

```bash
curl -L -o data/jaspar_athaliana.meme \
  "https://jaspar.elixir.no/api/v1/matrix/?tax_id=3702&collection=CORE&version=latest&format=meme&page_size=1000"
```
The names should be coherent between transcription factors in the PPM and the transcripts in our data
to get the most out of the visualization.

We need to get the gene name first in the .meme file:
```bash
printf 'MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\nBackground letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n' > data/jaspar_athaliana_cleaned.meme
sed -n '/^MOTIF/,$p' data/jaspar_athaliana.meme \
  | sed -E 's/^MOTIF[[:space:]]+([^[:space:]]+)[[:space:]]+([^[:space:]]+)/MOTIF \2 \1/' \
  >> data/jaspar_athaliana_cleaned.meme
```

And we also need to download the aliases for *Arabidopsis thaliana* in and save it as "data/gene_aliases_20250930.txt":

```bash
wget -O data/gene_aliases_20250930.txt.gz https://www.arabidopsis.org/api/download-files/download?filePath=Public_Data_Releases/TAIR_Data_20250930/gene_aliases_20250930.txt.gz
gunzip data/gene_aliases_20250930.txt.gz
```

Then run (the generation of the representation might take some time):

```bash
python examples/PTI_example/quickstart_tfb.py
```
we get:
<p align="center">
  <img src="results/triplot_tfb.png" width="48%" alt="Triplot, k-mer representation">
  <img src="results/triplot_tfb_time_only.png" width="48%" alt="Triplot, k-mer treatmentrepresentation">
</p>

Beyond this, it is also possible to use, for example, DAP-seq data or any other way of representing 
the promoter. You can always provide your own gene x features matrix. Bear in mind, however, that to 
display the feature arrows and their transcript counterparts (in the case of TF binding ideas for 
constructing the promoter representation) the naming has to be coherent between the gene x samples and 
gene x feature matrices. This is, the feature names should be in the index of the gene x samples matrix.
