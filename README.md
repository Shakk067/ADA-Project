# How low-dimensional is equity momentum?

Semester project, Advanced Data Analytics, HEC Lausanne, autumn 2026.

The project measures how many stocks are required to replicate the equity momentum factor (Fama-French UMD) out of
sample, and how stable the selection is over time. The universe is the 500 largest U.S. stocks. All models are estimated
on rolling windows and re-estimated monthly, with hyperparameters chosen inside each window by validation ordered in
time. Design choices use a validation period (1980–1994); results are reported on a test period (1995–2024).

A model estimated on individual stocks gives each stock one weight for the whole window, whereas momentum changes stocks
every few months. The project therefore has two parts:

1. **Main analysis (notebook 06).** The Lasso combines 24 portfolios of stocks, each sorted on the return of a single
   past month. The replica is then limited to 100, 50, 25, 10 and 5 stocks, and its quality and stability are compared
   with a momentum rule of the same size (24 and 4 stocks for the limits of 25 and 5).
2. **Second analysis (notebooks 03 to 05).** Principal component regression, clusters of stocks, the Lasso, the Elastic
   Net and Ridge regression receive the returns of the stocks only, without any sorting. The Lasso is compared with a
   naive benchmark (the 25 + 25 stocks with the highest and lowest past returns).

## Repository layout

```
README.md
requirements.txt
Final report.pdf                  research paper
recording.mp4                     presentation of the project
code/
  01_data_preparation.ipynb       factor, CRSP panel, liquid universe, excess returns
  02_design.ipynb                 window length and re-estimation frequency (validation period)
  03_pca.ipynb                    explained variance, components carrying the factor, PCR, cluster replicas
  04_lasso.ipynb                  Lasso, Elastic Net, Ridge, sparsity-performance frontier, comparison
  05_stability.ipynb              stability of the selections, Lasso vs naive benchmark by market period,
                                  characteristics of the selected stocks
  06_characteristic_space.ipynb   main analysis: Lasso on 24 lag portfolios, selected lags, stability,
                                  limit on the number of stocks
  07_paper_tables.ipynb           LaTeX tables of the paper, from the tables written by notebooks 05 and 06
  helpers.py                      functions used by several notebooks
data/
  raw/                            input data (see data/README.md)
  processed/                      intermediate data written by the notebooks
figures/                          figures written by the notebooks
tables/                           tables written by the notebooks
paper/                            LaTeX source of the paper (main.tex)
```

## Running the code

The results were produced with Python 3.11.9 and the package versions pinned in `requirements.txt`. Other versions
of scikit-learn change the Lasso and Elastic Net results slightly.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
cd code
jupyter lab
```

Run the notebooks in numerical order, each from top to bottom in a fresh kernel. Each notebook ends with the files
needed by the next one; the verification cells stop the execution if a check fails.

**Running time:** a little over 30 minutes for notebooks 01 to 06 (notebook 04: about 13 minutes; notebook 06: about
5 minutes) and a few seconds for notebook 07, on the computer used for the results. No GPU is needed.

The paper is compiled from `paper/main.tex` with pdfLaTeX, after notebook 07. It uses the SIAM class
`siamart171218.cls` when the file is in `paper/`, and the standard article class otherwise.

## Data

The raw data are in `data/raw/`: the monthly CRSP panel of U.S. stocks and the factors of the Kenneth R. French Data
Library. The files and variables are described in `data/README.md`.

## Declaration of tools

The use of generative AI (Claude, Anthropic) is declared in the appendix of the paper.
