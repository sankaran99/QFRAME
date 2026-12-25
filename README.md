# Q-FRAME

Interval type-2 fuzzy selection with certified minimax regret for post-quantum blockchain migration review.

## Run in Colab
Open QFRAME.ipynb with File → Upload notebook in [Google Colab](https://colab.research.google.com/). Use a fresh CPU runtime and Run all. The notebook fetches the original [BLTE feature file](https://github.com/salam-ammari/Labeled-Transactions-based-Dataset-of-Ethereum-Network) and checks its digest. It includes the archived numeric sender summaries and generates QFRAME_results.zip. No API key is required. A network connection is needed for the BLTE download. For offline use, supply the exact original CSV as blte.csv in the runtime working directory.

## Local reproduction
From the repository root in an isolated Python 3.12 environment run

    python -m pip install -r requirements.txt
    python all.py
    python validate.py

The two numeric sender tables in the root are required by the local scripts. Generated CSVs and fig/ are written to the current working directory. The frozen comparison is in results/. To replay the notebook cells from a command line, run python testnb.py in the repository root. This also restores the sender summaries. Use a clean directory for replay.

## What is measured
The objective is worst-case regret on a policy-defined review task. It does not measure actual migration outcomes, scam classification or cryptographic strength. QAOA is a classical state-vector simulation with an enumerated cost vector. No hardware advantage is claimed.

- adaptive.csv contains the primary decisions. Folds 0–4 are the seed-42 primary analysis. Fold 9 is the 71-batch transfer study. Other folds encode 10 times the seed plus the fold number. pair is a zero-based row of numpy.triu_indices(32,1). risk is the full regret, four and eight are the restricted criteria and loss is forgone midpoint utility. bound, cuts and ms are repeated batch-level fields from the adaptive solver.
- membership.csv maps primary batch positions in file order to zero-based first-occurrence unique BLTE profiles. check.csv contains the separate distance-matrix verification. gains.csv records paired savings. The 5,000 resamples describe conditional batch variation.
- decisions.csv, repeat.csv, transfer.csv and intervals.csv refer to the grouped ablations. Their regret and stress columns refer to four and eight groups. screen.csv and timings.csv cover candidate screening. circuit.csv contains the simulation, while example.csv supplies the corner heatmap.
- fig/ contains 16 PNG and 16 vector PDF figures. The first two shapes in Fig. 3 are illustrative functions. Neither diagram nor functions are measured outcomes.

## Provenance and review
BLTE was published by Al-E’mari et al. (2021), doi:10.1007/978-981-33-6835-4_5. The raw source file is excluded from this package. Sender summaries contain no address strings. provenance/ holds the archived hashes and timestamps. For optional public RPC retrieval, run fetch.py in a clean working copy without the two senders CSVs, then run all.py. The extractor groups transactions by sender, computes eight statistics and discards the sender key. Do not commit raw transaction downloads. Timing is machine-dependent.

The supplied notebook code cells were run in order in local Python with the hash-checked BLTE file already available. Hosted Colab, a fresh network download and GitHub Actions were not tested. The archived summaries were generated locally from the supplied mainnet extracts. An independent retrieval of the original ledger and inspection of upstream terms are advisable before public release.

## Publishing
Extract the ZIP and upload its contents to a new GitHub repository. Add actual author metadata, citation details and a licence you are authorised to grant. The package does not assert ownership of third-party data. The manuscript and any declarations should be reviewed before publication. No publication or external upload has been made.
