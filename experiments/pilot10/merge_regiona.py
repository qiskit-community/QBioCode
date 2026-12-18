#!/usr/bin/env python3
"""Merge the Region A quantum-tuning runs into one table, keyed so the notebook can pair them.

    ./merge_regiona.py --collated-root $B --out $B/ModelResults_regionA.csv
    ./merge_regiona.py ... --baseline $B/ModelResults_merged.csv   also check the pairing
    ./merge_regiona.py --campaign d24 --collated-root $B --out $B/ModelResults_regionA_d24.csv \
        --baseline $B/ModelResults_merged.csv          the 24-qubit aer_mps re-run

Reads <collated-root>/collated_<run>/ModelResults.csv for each run of the campaign
(full1-qt-rdm1 ... tcga1-qt-rdm2; collate_results.py writes them) and adds three columns:

    run           full1-qt-rdm2nn, ...
    corpus        tabular / tcga -- the labels load_merged gives the baseline
    measurement   rdm1 / rdm2_nn / rdm2

The model column gets the measurement as a suffix, ``pqk_opt@rdm2`` and
``qpl_opt_catboost@rdm2``: the same arm at three measurements is three arms, and a bare
``pqk_opt`` would also collide with the baseline's ``pqk_opt`` in the notebook.

Incomplete runs are fine: whatever has landed is merged, and the notebook restricts each
comparison to the cells every arm in it has. Four checks fail loudly instead:

  * a run with no collated file -- a merge that silently lacks a run reads as a result;
  * selected_measurement disagreeing with the run's measurement -- the measurement was
    meant to be fixed, and was not (the trial-0 bug this campaign already had once);
  * a duplicate (run, Dataset, embeddings, iteration, model) key;
  * with --baseline: a cell whose manifest_sha256, dataset_sha256 or n_test differs from
    the baseline's -- then the new rows are not on the baseline's split, and "improvement"
    would compare different test rows.

Campaigns (--campaign):

  qt    full1-qt-* / tcga1-qt-*: pqk and qpl at 8 qubits, the benchmark's embeddings.
        Paired on the whole cell (Dataset, embeddings, iteration).
  d24   full1-d24-* / tcga1-d24-*: the same splits at --n-components 24 on aer_mps, with
        catboost and tabpfn re-run on the 24-dimensional embedding (in the rdm1 runs).
        Its embeddings are NOT the baseline's -- 24 components rather than 8, and the
        14-23-feature datasets run unembedded where the baseline embedded them -- so it is
        paired on the SPLIT, (Dataset, iteration): same manifest, data and test rows. The
        classical rows carry no measurement and are labelled ``<model>@d24``.
  methqt  tcgameth1-qt-*: the qt re-run on the methylation Region A cohorts, same splits and
        embeddings as tcgameth1; classical rows (if run) labelled ``<model>@methqt``. Paired
        on the whole cell; use ``--baseline ModelResults_merged_meth.csv``.
  d48   full1-d48-* / tcga1-d48-*: the same at --n-components 48, for the d24 candidates.
        Datasets narrower than 48 (pc3, backache) run unembedded at full width. Paired and
        labelled as d24 (``<model>@d48``).
  qtb   full1-qtb-rdm1 / full1-qtb-rdm2nn: qt's qpl re-run on the 8 imbalanced tabular
        Region A datasets with the TabPFN head SEARCHING balance_probabilities, as the
        standalone TabPFN arm always did. Paired on the cell, as qt. Labelled
        ``<model>@<measurement>+bal`` so it sits beside qt's arm, not on top of it.
  fourier  full1-fourier-rdm1 / full1-fourier-rdm2nn: the CLASSICAL control --
        projection_backend 'fourier', the same angles/widths/heads with no circuit, on the
        46 tabular Region A datasets. Paired on the cell. Relabelled so it can never be
        read as a quantum arm: ``qpl_opt_<head>`` -> ``fourier_qpl_<head>@<measurement>``,
        ``pqk_opt`` -> ``fourier_pqk@<measurement>``; its measurement column stays set,
        because it decides the projection's width.
"""
import argparse
import os
import sys

import pandas as pd

#: Campaigns that ran on the tabular corpus only, and the measurements they ran.
TABULAR_ONLY = {"qtb": ("rdm1", "rdm2nn"), "fourier": ("rdm1", "rdm2nn")}
_TAGS = {"rdm1": "rdm1", "rdm2nn": "rdm2_nn", "rdm2": "rdm2"}


def campaign_runs(campaign):
    """{run id: (corpus, measurement)} of one campaign."""
    if campaign in TABULAR_ONLY:
        return {f"full1-{campaign}-{tag}": ("tabular", _TAGS[tag])
                for tag in TABULAR_ONLY[campaign]}
    corpora = ((("tcgameth1", "tcgameth"),) if campaign == "methqt"
               else (("full1", "tabular"), ("tcga1", "tcga")))
    tag = "qt" if campaign == "methqt" else campaign
    return {f"{corpus_run}-{tag}-{m_tag}": (corpus, measurement)
            for corpus_run, corpus in corpora
            for m_tag, measurement in _TAGS.items()}


def campaign_label(campaign, model, measurement):
    """The model label a row of ``campaign`` gets in the merged table."""
    if campaign == "fourier":
        base = (model.replace("qpl_opt_", "fourier_qpl_", 1) if model.startswith("qpl_opt_")
                else model.replace("pqk_opt", "fourier_pqk", 1))
        return f"{base}@{measurement}"
    if campaign == "qtb":
        return f"{model}@{measurement}+bal"
    return f"{model}@{measurement}"


CAMPAIGNS = ("qt", "d24", "d48", "methqt", "qtb", "fourier")
#: Campaigns that re-use their baseline's embeddings, so they pair on the whole cell.
CELL_PAIRED = ("qt", "methqt", "qtb", "fourier")
RUNS = campaign_runs("qt")
QUANTUM_PREFIXES = ("pqk", "qpl")
CELL = ["Dataset", "embeddings", "iteration"]
PAIRING = ["manifest_sha256", "dataset_sha256", "n_test"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--collated-root", required=True,
                    help="directory holding collated_<run>/ for every run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", help="ModelResults_merged.csv, to check the pairing")
    ap.add_argument("--campaign", choices=CAMPAIGNS, default="qt")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="a subset of the campaign's runs (default: all of them)")
    args = ap.parse_args()
    runs = campaign_runs(args.campaign)
    if args.runs is None:
        args.runs = list(runs)
    unknown = sorted(set(args.runs) - set(runs))
    if unknown:
        ap.error(f"not runs of campaign {args.campaign!r}: {unknown}; it has {list(runs)}")
    pair_on = CELL if args.campaign in CELL_PAIRED else ["Dataset", "iteration"]

    frames, problems = [], []
    for run in args.runs:
        path = os.path.join(args.collated_root, f"collated_{run}", "ModelResults.csv")
        if not os.path.exists(path):
            problems.append(f"{run}: no {path} -- run collate_results.py for it first")
            continue
        corpus, measurement = runs[run]
        df = pd.read_csv(path, low_memory=False)
        quantum = df["model"].str.startswith(QUANTUM_PREFIXES)
        if "selected_measurement" in df.columns:
            got = set(df.loc[quantum, "selected_measurement"].dropna().unique())
            if got - {measurement}:
                problems.append(f"{run}: selected_measurement {sorted(got)}, expected only "
                                f"{measurement!r} -- the measurement was not held fixed")
        # A classical arm measures nothing: it is labelled by campaign, not measurement.
        meas = pd.Series(measurement, index=df.index).where(quantum, "")
        df = pd.concat([pd.DataFrame({"run": run, "corpus": corpus, "measurement": meas},
                                     index=df.index), df], axis=1)
        quantum_label = [campaign_label(args.campaign, m, measurement)
                         for m in df["model"]]
        df["model"] = pd.Series(quantum_label, index=df.index).where(
            quantum, df["model"] + "@" + args.campaign)
        frames.append(df)
        print(f"{run:18s} {len(df):6d} rows  {df.Dataset.nunique():3d} datasets  "
              f"{dict(df.model.str.split('@').str[0].value_counts())}")
    if not frames:
        sys.exit("\n".join(problems) or "nothing to merge")

    res = pd.concat(frames, ignore_index=True)
    dup = res.duplicated(["run"] + CELL + ["model"], keep=False)
    if dup.any():
        problems.append(f"{int(dup.sum())} rows share a (run, cell, model) key")

    if args.baseline:
        base = pd.read_csv(args.baseline, low_memory=False, usecols=CELL + PAIRING)
        base = base.drop_duplicates(pair_on).set_index(pair_on)
        new = res.drop_duplicates(pair_on).set_index(pair_on)[PAIRING]
        missing = new.index.difference(base.index)
        if len(missing):
            problems.append(f"{len(missing)} new {'/'.join(pair_on)} keys have no baseline "
                            f"counterpart, e.g. {list(missing[:3])}")
        both = new.index.intersection(base.index)
        for col in PAIRING:
            bad = (new.loc[both, col].astype(str) != base.loc[both, col].astype(str)).sum()
            if bad:
                problems.append(f"{bad} cells differ from the baseline in {col}: not the "
                                f"same split, so not a paired comparison")
        if not problems:
            print(f"pairing: all {len(both)} ({', '.join(pair_on)}) keys match the "
                  f"baseline's split and data")

    if problems:
        sys.exit("!! " + "\n!! ".join(problems) + "\nnot writing " + args.out)

    tmp = args.out + ".tmp"
    res.to_csv(tmp, index=False)
    back = pd.read_csv(tmp, low_memory=False, usecols=["run", "model"])
    if len(back) != len(res) or back["model"].isna().any():
        sys.exit(f"!! read-back of {tmp} has {len(back)} rows, wrote {len(res)}; not replacing")
    os.replace(tmp, args.out)
    print(f"wrote {len(res)} rows, {res.Dataset.nunique()} datasets, to {args.out}")


if __name__ == "__main__":
    main()
