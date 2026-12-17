import numpy as np
import pandas as pd


def to_TPM_zscore(counts: pd.DataFrame, gene_length: pd.DataFrame) -> pd.DataFrame:
    # Divide counts by gene length in kilobases
    gene_length_kb = gene_length / 1000
    rpk = counts.div(gene_length_kb["Union_Exon_Length_bp"], axis=0)
    # Sum of RPK values for each sample
    rpk_sum = rpk.sum(axis=0)
    # Calculate TPM
    tpm_counts = rpk.div(rpk_sum, axis=1) * 1e6
    # Drop missing values if any
    tpm_counts = tpm_counts.dropna()
    # Drop genes with zero TPM across all samples
    tpm_counts = tpm_counts.loc[~(tpm_counts == 0).all(axis=1)]
    # Drop NaN values if any
    tpm_counts = tpm_counts.dropna()
    # Apply log1p transformation
    tpm_counts = np.log1p(tpm_counts)
    # standardize the data (z-score normalization per gene)
    tpm_values = tpm_counts.values
    tpm_values = (tpm_values - tpm_values.mean(axis=1, keepdims=True)) / tpm_values.std(axis=1, keepdims=True)
    tpm_counts = pd.DataFrame(tpm_values, index=tpm_counts.index, columns=tpm_counts.columns)

    # remove any rows with NaN values after standardization
    tpm_counts = tpm_counts.dropna()
    return tpm_counts

def handle_PTI(file_path):
    X = pd.read_csv(file_path, index_col=0)
    datasets = []

    # Handle mutants: No Col_... so merge and add Col
    columns = X.columns
    columns = [ col for col in columns if "Col" == col.split("_")[0] ]
    X = X[columns]
    treatments = list({col.split("_")[1] for col in columns})
    treatments.sort()
    X.columns = columns
    for i, s in enumerate(treatments):
        index = [s == col.split("_")[1] for col in X.columns]
        tmpX = X.loc[:, index]
        # For some reason the number of the replicate is the last one
        # remove the col info
        tmpX.columns = tmpX.columns.str.extract(r"_(.*)")[0]
        # only if the last number after the last _ has 4 digits it is indicating the replicate, otherwise is the time
        time = tmpX.columns.str.extract(rf"{s}_(.*)")[0]
        # remove the last digit if the number has more than 3 digits
        replicate = time.str.extract(r"(\d{4})")[0]
        time = time.str.extract(r"(\d{3})")[0]
        # get the last digit in each number
        replicate = replicate.str[-1]
        replicate = replicate.fillna(
            "0"
        )  # this is because the first replicate does not have a number.
        # Now generate new colnames using time and replicate
        if s == "mock":
            tmpX.columns = "PTI_" + "control" + "_" + time + "_" + replicate
        else:
            tmpX.columns = "PTI_" + s + "_" + time + "_" + replicate
        # print(tmpX)
        datasets.append(tmpX)

    X = pd.concat(datasets, axis=1)
    X.loc[:, X.columns.str.contains("mock")]

    return X


if __name__ == "__main__":
    counts = handle_PTI("data/PRJEB25079_UncorrectedCounts.csv")
    tpm_counts = to_TPM_zscore(
        counts=counts.copy(),
        gene_length=pd.read_table(
            "data/gene_exon_lengths.txt", index_col=0
        ),
    )
    tpm_counts.to_csv("data/PTI_TPM_zscore.csv")
