# Dataset

`concrete_data.csv` is the **Concrete Compressive Strength** dataset from the
UCI Machine Learning Repository, converted from the original `Concrete_Data.xls`
file. The only change is that the long column names were replaced with short
ones; the values are unchanged.

| Column               | Meaning                          | Unit  |
|----------------------|----------------------------------|-------|
| `cement`             | Cement                           | kg/m³ |
| `blast_furnace_slag` | Blast furnace slag               | kg/m³ |
| `fly_ash`            | Fly ash                          | kg/m³ |
| `water`              | Water                            | kg/m³ |
| `superplasticizer`   | Superplasticizer                 | kg/m³ |
| `coarse_aggregate`   | Coarse aggregate (gravel)        | kg/m³ |
| `fine_aggregate`     | Fine aggregate (sand)            | kg/m³ |
| `age`                | Curing age                       | days  |
| `strength`           | Compressive strength (the target)| MPa   |

- 1,030 rows, no missing values (25 rows are exact duplicates and are removed during training).
- Source: https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- Original donor: Prof. I-Cheng Yeh. Reference: I-C. Yeh, "Modeling of strength of
  high-performance concrete using artificial neural networks", *Cement and Concrete
  Research*, 28(12), 1797–1808 (1998).
- Licence: Creative Commons Attribution 4.0 (CC BY 4.0).

## If this file is missing

1. Download the dataset from the link above and unzip it.
2. Put `Concrete_Data.xls` in this `data/` folder.
3. Run `pip install xlrd` (needed to read `.xls` files).
4. Run `python train_model.py`. It converts the file to `concrete_data.csv` automatically.

`predictions.db` (created when the app runs) holds your prediction history.
Delete it to start with an empty history.
