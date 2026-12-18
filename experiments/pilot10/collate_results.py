#!/usr/bin/env python3
"""Merge the split-layout runs into one ModelResults.csv, and check they belong together.

    ./collate_results.py                   everything that has landed, incomplete arms flagged
    ./collate_results.py --complete-only   only configs with every iteration
    ./analyze_pilot.py --results-root collated --kernels-root runs

One (dataset, embedding, model) job writes one ModelResults.csv under
runs/<dataset>/results/<config>/<backend>_<timestamp>/. A config resubmitted after a kill
has several such directories. Exactly one run is taken per config -- the latest complete
one, else the one with the most rows -- because a resubmit restarts at iteration 1, so
taking every directory would count those iterations twice. (That is what
qc_winner_finder.collect_model_results would do on runs/: it concatenates every
ModelResults.csv it finds, with no dedupe.)

Output goes to collated/, NOT under runs/, for the same reason: collect_model_results globs
**/ModelResults.csv, so a merged file inside runs/ would be read alongside the files it was
merged from.

    collated/ModelResults.csv       the per-job files, same columns, one row per
                                    (Dataset, embeddings, iteration, model)
    collated/RawDataEvaluation.csv  one row per dataset
    collated/results.pkl            the chosen runs' results.pkl lists, concatenated: one
                                    summary per (config, pass) instead of per pass
    collated/collate_manifest.csv   config -> run_dir, rows, expected, complete
    collated/oof.csv                split_mode: manifest runs only -- the chosen runs'
    collated/trials.csv             oof/, trials/ and val_predictions/ sidecars (one file
    collated/val_predictions.csv    per pass each), concatenated, with a config column

A manifest-mode job written before ModelResults carried the validation tie-break columns
(qbiocode.evaluation.protocol.TIEBREAK_COLUMNS: val_auc, val_log_loss) gets them here, from
its own trials/ and val_predictions/ sidecars, so fair_selection can break validation ties
on every run.

A manifest-mode run (generate_pilot_configs.py --split-mode manifest) is collated the same
way, from its own tree: ./collate_results.py --runs-dir runs_cv/ID --out-dir collated_ID.
Its jobs are one (dataset, split, embedding, group) each, so the key's iteration is the
manifest's global split number and a (dataset, embedding, iteration) pass spans a group's
jobs; the feature check below compares them exactly as it compares split-layout jobs.

Three checks fail loudly, because each would otherwise produce a table that looks fine:

  * a duplicate (Dataset, embeddings, iteration, model) key -- two configs claiming the
    same observation;
  * RawDataEvaluation disagreeing between the jobs of one dataset -- they did not read the
    same file;
  * a duplicate sidecar key -- (data_key, model, row_id) in oof, (data_key, model, trial)
    in trials, (data_key, model, trial, row_id) in val_predictions;
  * the dataset-characteristic columns disagreeing between models of one (dataset,
    embedding, iteration). qprofiler computes them on the EMBEDDED training split, so a
    disagreement means the jobs trained on different features, and their scores are not a
    paired comparison. This is the production check of the seeded-UMAP fix: before it,
    this failed for every umap pass after the first.

    Only the STABLE columns decide it. A few characteristics differ between CPU models on
    byte-identical input -- the graph-spectral task.* features and their permutation
    z-scores (an eigendecomposition and tie-broken k-NN graphs), pyMFE's graph and
    neighbourhood measures (hubs, density, cls_coef, n3, n4), its tree landmarkers, the
    condition number of a near-singular matrix and the Isomap error. In the full1 + tcga1
    benchmark 1541 of the 1543 cells where any column disagreed spanned two CPU models,
    and these columns were the only ones that ever did; the other 120 never disagreed
    once. They are reported, with how far apart they are, but a mismatch there is not
    evidence that the jobs saw different features, while a mismatch in any other column
    is. --strict-characteristics restores the old all-columns rule.
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from status import best_run, find_configs, read_config  # noqa: E402  (one definition of "the run that counts")

KEY = ["Dataset", "embeddings", "iteration", "model"]
TIEBREAK_COLUMNS = ("val_auc", "val_log_loss")   # qbiocode.evaluation.protocol.TIEBREAK_COLUMNS


def attach_tiebreak(frame, job_sidecars, config):
    """One job's ModelResults with the validation tie-break columns, from its sidecars.

    A job is one (dataset, split, embedding, group) pass, so its trials/ and
    val_predictions/ hold one data_key and the scores join on ``model`` alone. A job with
    no sidecars, or with more than one data_key, is returned with NaN columns.
    """
    from qbiocode.evaluation.protocol import tiebreak_from_sidecars

    out = frame.copy()
    for col in TIEBREAK_COLUMNS:
        out[col] = np.nan
    if not job_sidecars["trials"] or not job_sidecars["val_predictions"]:
        return out
    tb = tiebreak_from_sidecars(pd.concat(job_sidecars["trials"], ignore_index=True),
                                pd.concat(job_sidecars["val_predictions"], ignore_index=True))
    if tb["data_key"].nunique() != 1:
        print(f"  {config}: {tb['data_key'].nunique()} data_keys in one job's sidecars; "
              f"tie-break columns left NaN")
        return out
    scores = tb.set_index("model")
    for col in TIEBREAK_COLUMNS:
        out[col] = out["model"].map(scores[col])
    return out
#: Relative tolerance for "the same number". The measured cross-run noise on these columns
#: is ~1e-15 (a kernel-density sum in a different order); a real feature mismatch moves them
#: at the first or second significant figure.
RTOL, ATOL = 1e-6, 1e-9
#: Characteristic columns that are not reproducible across CPU models on identical input
#: (see the module docstring). Prefixes, matched with str.startswith.
CPU_SENSITIVE = ("task.", "mfe.hubs.", "mfe.density", "mfe.cls_coef", "mfe.n3.", "mfe.n4.",
                 "mfe.best_node.", "mfe.worst_node.", "Condition number",
                 "Isomap Reconstruction Error")
#: The per-pass sidecars a split_mode: manifest run writes under its run directory
#: (qbiocode.evaluation.protocol OOF_DIR, TRIALS_DIR, VAL_PREDICTIONS_DIR), each with the
#: columns that identify one row in it.
SIDECARS = {"oof": ["data_key", "model", "row_id"],
            "trials": ["data_key", "model", "trial"],
            "val_predictions": ["data_key", "model", "trial", "row_id"]}
#: LOCAL PATCH (tcgameth1): --dataset-eval fs5k. The per-split 5K evaluation files each run
#: dir carries, and their bookkeeping (non-measure) columns.
FS5K_KINDS = ("scaled", "unscaled")
FS5K_META = ("Dataset", "iteration", "repeat", "fold", "side", "scaling", "n_rows",
             "n_features", "selection_matches_job")


def _disagreement(frame, cols):
    """Per column, the largest relative spread among ``frame``'s rows (inf: not even the
    same kind of value).

    Non-finite values are compared by kind before anything is subtracted: some
    characteristics are legitimately inf or nan ('Coefficient of Variation %' of a
    zero-mean column is inf), and inf - inf is nan, which compares False against any
    tolerance -- so an inf in one job and a number in another would read as agreement.
    """
    worst = {}
    for col in cols:
        raw = frame[col]
        v = pd.to_numeric(raw, errors="coerce").astype(float)
        if v.isna().sum() > raw.isna().sum():       # not a number column: compare as text
            if raw.astype(str).nunique() > 1:
                worst[col] = float("inf")
            continue
        kind = set(np.select([np.isnan(v), np.isposinf(v), np.isneginf(v)], [1, 2, 3], 0))
        if len(kind) > 1:
            worst[col] = float("inf")
            continue
        if kind != {0} or len(v) < 2:
            continue
        spread = v.max() - v.min()
        scale = max(abs(v.max()), abs(v.min()), 1.0)
        if spread > ATOL + RTOL * scale:
            worst[col] = spread / scale
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-dir", default=os.path.join(HERE, "runs"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "collated"))
    ap.add_argument("--complete-only", action="store_true",
                    help="drop configs that have not landed every iteration")
    ap.add_argument("--allow-mismatch", action="store_true",
                    help="write the output even if the consistency checks fail")
    ap.add_argument("--strict-characteristics", action="store_true",
                    help="fail on a disagreement in ANY characteristic column, including "
                         "the CPU-sensitive ones (CPU_SENSITIVE)")
    # LOCAL PATCH (tcgameth1, 2026-11-27): the dataset-level evaluation to collate.
    # 'raw' (default) is the original behaviour: RawDataEvaluation.csv, one row per dataset.
    # 'fs5k' is for runs whose jobs skipped the raw evaluation (QBC_SKIP_RAW_EVAL=1) and
    # carry FS5kEvaluation_{scaled,unscaled}.csv instead: evaluate() on each split's top-5K
    # training fold, one row per (Dataset, iteration). The same checks apply, keyed by
    # (Dataset, iteration) instead of Dataset, and their columns drive the feature check.
    ap.add_argument("--dataset-eval", choices=["raw", "fs5k"], default="raw",
                    help="dataset-level evaluation to collate (default raw)")
    args = ap.parse_args()

    if os.path.abspath(args.out_dir).startswith(os.path.abspath(args.runs_dir) + os.sep):
        sys.exit("--out-dir must not be inside --runs-dir (see the module docstring)")
    paths = find_configs(args.runs_dir)
    if not paths:
        sys.exit(f"no configs under {args.runs_dir}")

    manifest, frames, raws, pkls, problems = [], [], [], [], []
    fs5k = {kind: [] for kind in FS5K_KINDS}
    sidecars = {name: [] for name in SIDECARS}
    for p in paths:
        cfg = read_config(p)
        run_dir, rows = best_run(cfg)
        complete = bool(cfg["expected"]) and rows >= cfg["expected"]
        manifest.append({"config": cfg["config"], "dataset": cfg["dataset"], "rows": rows,
                         "expected": cfg["expected"], "complete": complete,
                         "n_runs": len(glob.glob(os.path.join(os.path.dirname(p), "results",
                                                              cfg["config"], "*"))),
                         "run_dir": run_dir or ""})
        if run_dir is None or rows == 0 or (args.complete_only and not complete):
            continue
        frame = pd.read_csv(os.path.join(run_dir, "ModelResults.csv"))
        job_sidecars = {name: [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(run_dir, name, "*.csv")))]
                        for name in SIDECARS}
        if "split_mode" in frame.columns and not set(TIEBREAK_COLUMNS) <= set(frame.columns):
            frame = attach_tiebreak(frame, job_sidecars, cfg["config"])
        # LOCAL PATCH (tcgameth1): name the job config on every row, first column, as the
        # sidecars below already carry it -- so a collated row traces straight to its job's
        # config and run directory (collate_manifest.csv) without inferring it.
        if "config" not in frame.columns:
            frame = pd.concat([pd.Series(cfg["config"], index=frame.index, name="config"),
                               frame], axis=1)
        frames.append(frame)
        raw = os.path.join(run_dir, "RawDataEvaluation.csv")
        if os.path.exists(raw):
            r = pd.read_csv(raw)
            # Joined, not assigned: a per-job RawDataEvaluation is wide enough that adding
            # a column in place makes pandas warn "highly fragmented" once per job, and
            # thousands of those buried the collation summary on the cluster.
            r = pd.concat([r, pd.Series(cfg["config"], index=r.index, name="__config")],
                          axis=1)
            raws.append(r)
        if args.dataset_eval == "fs5k":
            for kind in FS5K_KINDS:
                f = os.path.join(run_dir, f"FS5kEvaluation_{kind}.csv")
                if not os.path.exists(f):
                    problems.append(f"{cfg['config']}: no FS5kEvaluation_{kind}.csv in {run_dir}")
                    continue
                r = pd.read_csv(f, keep_default_na=True)
                fs5k[kind].append(pd.concat(
                    [r, pd.Series(cfg["config"], index=r.index, name="__config")], axis=1))
        pk = os.path.join(run_dir, "results.pkl")
        if os.path.exists(pk):
            with open(pk, "rb") as fh:
                # LOCAL PATCH (tcgameth1): tag each pass summary with its job config.
                for entry in pickle.load(fh):
                    if isinstance(entry, dict):
                        entry.setdefault("config", cfg["config"])
                    pkls.append(entry)
        for name in SIDECARS:
            for side in job_sidecars[name]:
                sidecars[name].append(pd.concat(
                    [pd.Series(cfg["config"], index=side.index, name="config"), side],
                    axis=1))

    man = pd.DataFrame(manifest)
    missing = man[man["rows"] == 0]
    short = man[(man["rows"] > 0) & ~man["complete"]]
    print(f"{len(man)} configs: {int(man['complete'].sum())} complete, {len(short)} partial, "
          f"{len(missing)} with no results")
    for _, r in short.iterrows():
        print(f"  partial  {r['config']}  {r['rows']}/{r['expected']}"
              + ("  (dropped: --complete-only)" if args.complete_only else ""))
    if len(missing) and len(missing) <= 40:
        print("  no results: " + ", ".join(missing["config"]))
    if not frames:
        sys.exit("nothing to collate yet")

    # Column order: the first file's, then anything later files add (a tuned model reports
    # BestParams_Tuned, an untuned one Model_Parameters).
    cols = list(dict.fromkeys(c for f in frames for c in f.columns))
    res = pd.concat(frames, ignore_index=True)[cols]
    res = res.sort_values(KEY, kind="stable").reset_index(drop=True)

    dup = res[res.duplicated(KEY, keep=False)]
    if len(dup):
        problems.append(f"{len(dup)} rows share a (Dataset, embeddings, iteration, model) key:\n"
                        + dup[KEY].drop_duplicates().head(20).to_string(index=False))

    sides = {}
    for name, parts in sidecars.items():
        if not parts:
            continue
        side = pd.concat(parts, ignore_index=True)
        key = [c for c in SIDECARS[name] if c in side.columns]
        side = side.sort_values(key, kind="stable").reset_index(drop=True)
        dup = side[side.duplicated(key, keep=False)]
        if len(dup):
            problems.append(f"{len(dup)} {name} rows share a ({', '.join(key)}) key:\n"
                            + dup[["config"] + key].drop_duplicates().head(20)
                            .to_string(index=False))
        sides[name] = side

    raw_cols = []
    soft = {}            # CPU-sensitive column -> (cells disagreeing, worst relative spread)

    def gate(cols):
        return cols if args.strict_characteristics else [
            c for c in cols if not c.startswith(CPU_SENSITIVE)]

    def note_soft(bad):
        for col, v in bad.items():
            n, worst = soft.get(col, (0, 0.0))
            soft[col] = (n + 1, max(worst, v))

    if raws:
        rawdf = pd.concat(raws, ignore_index=True)
        raw_cols = [c for c in rawdf.columns if c not in ("Dataset", "__config")]
        for ds, g in rawdf.groupby("Dataset"):
            bad = _disagreement(g, gate(raw_cols))
            if bad:
                problems.append(f"RawDataEvaluation of {ds} differs between its jobs: "
                                + ", ".join(f"{k} ({v:.2g})" for k, v in list(bad.items())[:6]))
        rawdf = rawdf.drop_duplicates("Dataset").drop(columns="__config")

    # LOCAL PATCH (tcgameth1): the per-split 5K evaluations, checked as RawDataEvaluation is
    # (identical in every job that carries them), but per (Dataset, iteration); and every
    # (Dataset, iteration) in ModelResults must have one.
    fs5kdf = {}
    if args.dataset_eval == "fs5k":
        passes = set(map(tuple, res[["Dataset", "iteration"]].drop_duplicates().values))
        for kind, parts in fs5k.items():
            if not parts:
                problems.append(f"no FS5kEvaluation_{kind}.csv in any run dir")
                continue
            df = pd.concat(parts, ignore_index=True)
            cols = [c for c in df.columns if c not in FS5K_META and c != "__config"]
            for (ds, it), g in df.groupby(["Dataset", "iteration"]):
                bad = _disagreement(g, gate(cols))
                if bad:
                    problems.append(f"FS5kEvaluation_{kind} of {ds} split {it} differs between "
                                    f"its jobs: " + ", ".join(f"{k} ({v:.2g})"
                                                              for k, v in list(bad.items())[:6]))
            if not df["selection_matches_job"].astype(bool).all():
                problems.append(f"FS5kEvaluation_{kind}: a 5K selection did not match its job")
            df = df.drop_duplicates(["Dataset", "iteration"]).drop(columns="__config")
            df = df.sort_values(["Dataset", "iteration"]).reset_index(drop=True)
            have = set(map(tuple, df[["Dataset", "iteration"]].values))
            if have != passes:
                problems.append(f"FS5kEvaluation_{kind}: (Dataset, iteration) pairs differ from "
                                f"ModelResults: missing {sorted(passes - have)[:5]}, "
                                f"extra {sorted(have - passes)[:5]}")
            print(f"FS5kEvaluation_{kind}: {len(parts)} job files -> {len(df)} "
                  f"(Dataset, iteration) rows, {len(cols)} measures, identical across jobs")
            fs5kdf[kind] = df
            if not raw_cols:
                raw_cols = cols      # the evaluate() columns: drive the feature check below

    # The dataset-characteristic columns of every model row of one (Dataset, embedding,
    # iteration) were computed on that pass's embedded training split, by a different job
    # per model. They must agree.
    char_cols = [c for c in raw_cols if c in res.columns]
    hard_cols = gate(char_cols)
    soft_cols = [c for c in char_cols if c not in hard_cols]
    n_groups, bad_groups = 0, []
    for key, g in res.groupby(["Dataset", "embeddings", "iteration"]):
        if len(g) < 2:
            continue
        n_groups += 1
        bad = _disagreement(g, hard_cols)
        if bad:
            bad_groups.append((key, bad))
        note_soft(_disagreement(g, soft_cols))
    if bad_groups:
        lines = [f"  {k[0]} {k[1]} iter {k[2]}: "
                 + ", ".join(f"{c} ({v:.2g})" for c, v in list(b.items())[:4])
                 for k, b in bad_groups[:15]]
        problems.append(f"{len(bad_groups)} of {n_groups} (dataset, embedding, iteration) "
                        f"passes saw DIFFERENT training features in different jobs:\n"
                        + "\n".join(lines))
    else:
        print(f"feature consistency: {n_groups} (dataset, embedding, iteration) passes "
              f"checked across jobs, {len(hard_cols)} columns each, all agree")
    if soft:
        print(f"  not gated (CPU-sensitive, {len(soft_cols)} columns; see CPU_SENSITIVE): "
              f"{len(soft)} differ somewhere, e.g. "
              + ", ".join(f"{c} in {n} passes (up to {w:.2g})"
                          for c, (n, w) in sorted(soft.items(), key=lambda kv: -kv[1][0])[:4]))

    if problems:
        print("\n!! " + "\n!! ".join(problems), file=sys.stderr)
        if not args.allow_mismatch:
            sys.exit("not writing collated output (--allow-mismatch to write anyway)")

    os.makedirs(args.out_dir, exist_ok=True)
    res.to_csv(os.path.join(args.out_dir, "ModelResults.csv"), index=False)
    if raws:
        rawdf.to_csv(os.path.join(args.out_dir, "RawDataEvaluation.csv"), index=False)
    for kind, df in fs5kdf.items():
        df.to_csv(os.path.join(args.out_dir, f"FS5kEvaluation_{kind}.csv"), index=False)
        print(f"wrote {len(df)} rows to {args.out_dir}/FS5kEvaluation_{kind}.csv")
    tmp =os.path.join(args.out_dir, "results.pkl.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(pkls, fh)
    os.replace(tmp, os.path.join(args.out_dir, "results.pkl"))
    man.to_csv(os.path.join(args.out_dir, "collate_manifest.csv"), index=False)
    for name, side in sides.items():
        side.to_csv(os.path.join(args.out_dir, f"{name}.csv"), index=False)
        print(f"wrote {len(side)} rows to {args.out_dir}/{name}.csv")
    print(f"wrote {len(res)} rows ({res['Dataset'].nunique()} datasets, "
          f"{res['model'].nunique()} models) to {args.out_dir}/ModelResults.csv")
    def short(p):
        try:
            rel = os.path.relpath(p)
        except ValueError:  # Windows paths on different drives have no relative form.
            return os.path.abspath(p)
        return rel if not rel.startswith("..") else os.path.abspath(p)
    print(f"next: ./analyze_pilot.py --results-root {short(args.out_dir)} "
          f"--kernels-root {short(args.runs_dir)}")


if __name__ == "__main__":
    main()
