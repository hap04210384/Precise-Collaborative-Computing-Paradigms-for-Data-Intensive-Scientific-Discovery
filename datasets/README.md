# Datasets

This project is evaluated on the ten standard benchmark datasets from the
[FIMI repository](https://fimi.uantwerpen.be/data/):

| Dataset | File | Support threshold used in the paper |
|---|---|---|
| Chess | chess.txt | 0.95 |
| Connect | connect.txt | 0.965 |
| Mushroom | mushroom.txt | 0.52 |
| T10I4D100K | T10I4D100K.txt | 0.0225 |
| Retail | retail.txt | 0.00125 |
| Accidents | accidents.txt | 0.50 |
| Pumsb_star | pumsb_star.txt | 0.275 |
| Pumsb | pumsb.txt | 0.80 |
| T40I10D100K | T40I10D100K.txt | 0.025 |
| Kosarak | kosarak.txt | 0.0024 |

The FIMI datasets are publicly available; please download them yourself and
rename the `.dat` files to `.txt`. Each line is one transaction with
space-separated integer item IDs.

The C/CUDA cases expect the datasets in a folder named `TransactionSets`
located one level above the working directory used at runtime (see the
per-case notes in the main README); Case 1 (Python) and Case 2 (MATLAB)
expect them in the working directory. `ItemIndex.txt` (item-id to name
mapping) is shipped inside each case folder.
