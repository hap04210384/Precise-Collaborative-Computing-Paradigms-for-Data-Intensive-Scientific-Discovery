# Datasets

The ten benchmarks (Chess, Connect, Mushroom, T10I4D100K, Retail, Accidents, Pumsb_Star, Pumsb, T40I10D100K,
Kosarak) are the standard FIMI repository datasets
(<http://fimi.uantwerpen.be/data/>). We do not redistribute them; download from the repository and place each
`*.txt` transaction file in a `TransactionSets/` folder next to the case executables (or pass the path as
`argv[1]`).

All ten datasets are public, de-identified benchmark data; no ethical or privacy concerns apply.

The TCGA-BRCA transcriptomics dataset used in Section 5.6 is available from the NCI Genomic Data Commons
(<https://portal.gdc.cancer.gov/>); the transaction-format conversion script and the converted file are
described in the paper's Data Availability statement.
