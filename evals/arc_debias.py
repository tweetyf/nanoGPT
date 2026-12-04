"""
Paired comparison of two ARC-Easy result sets produced by evals/eval_arc_easy.py,
with and without answer-label de-biasing.

Why: a ~100M base model scored by likelihood has a strong answer-LABEL prior (it
predicts "(A)" on roughly half the questions), which both depresses raw accuracy and
moves whenever the training mix changes. Comparing two checkpoints on raw accuracy
then mostly measures that prior, not knowledge. De-biasing subtracts each label's
dataset-mean log-prob before the argmax:

    pred = argmax_L  [ logp(L | question) - mean_over_questions_containing_L logp(L) ]

which balances the predicted-label histogram (see the printed hist) and leaves the
content signal. This is a cheap stand-in for harness-style "calibration by choice".

Also reports McNemar's exact sign test on the paired per-question correctness, which
is the right significance test here: the two checkpoints saw identical prompts, so
only the weights differ.

Usage
-----
  /home/pi/venv_m6000/bin/python evals/arc_debias.py \
      --dir-a evals/arc_easy_results --dir-b evals/arc_easy_results_run_c \
      --label-a "Run B (iter 134000)" --label-b "Run C (iter 182000)" \
      --out evals/arc_easy_results_run_c/comparison.json
"""

import argparse
import ast
import json
import math
import os
import statistics as st

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_preds(d, split, mode, shots):
    path = os.path.join(d, f"{split}_{mode}_shots{shots}_predictions.jsonl")
    rows = [json.loads(l) for l in open(path)]
    for r in rows:  # older runs serialised the logp dict via repr()
        if isinstance(r["choice_logp"], str):
            r["choice_logp"] = ast.literal_eval(r["choice_logp"])
    return rows


def debiased_correct(rows):
    labels = sorted({lab for r in rows for lab in r["choice_logp"]})
    means = {lab: st.mean([r["choice_logp"][lab] for r in rows if lab in r["choice_logp"]])
             for lab in labels}
    correct, hist = [], {}
    for r in rows:
        pred = max(r["choice_logp"], key=lambda lab: r["choice_logp"][lab] - means[lab])
        hist[pred] = hist.get(pred, 0) + 1
        correct.append(pred == r["gold"])
    return correct, hist, means


def mcnemar_exact(b_only, c_only):
    """Two-sided exact binomial sign test on the discordant pairs."""
    n = b_only + c_only
    if n == 0:
        return 1.0
    k = min(b_only, c_only)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def acc(flags):
    return 100.0 * sum(flags) / len(flags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir-a", required=True, help="baseline results dir")
    ap.add_argument("--dir-b", required=True, help="comparison results dir")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--splits", default="test,validation")
    ap.add_argument("--modes", default="text,letter")
    ap.add_argument("--shots", default="5,0")
    ap.add_argument("--out", default="", help="optional JSON summary path")
    args = ap.parse_args()

    header = (f"{'split/mode/shots':<22}{'raw ' + args.label_a:>13}{'raw ' + args.label_b:>13}"
              f"{'d_raw':>8}{'deb ' + args.label_a:>14}{'deb ' + args.label_b:>14}{'d_deb':>8}"
              f"{'McN p raw':>11}{'McN p deb':>11}")
    print(header)
    out = []
    for split in args.splits.split(","):
        for mode in args.modes.split(","):
            for shots in (int(s) for s in args.shots.split(",")):
                ra = load_preds(args.dir_a, split, mode, shots)
                rb = load_preds(args.dir_b, split, mode, shots)
                assert [r["id"] for r in ra] == [r["id"] for r in rb], "question order differs"
                n = len(ra)
                raw_a, raw_b = [r["correct"] for r in ra], [r["correct"] for r in rb]
                deb_a, hist_a, _ = debiased_correct(ra)
                deb_b, hist_b, means = debiased_correct(rb)
                row = {
                    "split": split, "mode": mode, "shots": shots, "n": n,
                    "raw_a": round(acc(raw_a), 2), "raw_b": round(acc(raw_b), 2),
                    "deb_a": round(acc(deb_a), 2), "deb_b": round(acc(deb_b), 2),
                    "mcnemar_p_raw": round(mcnemar_exact(
                        sum(1 for x, y in zip(raw_a, raw_b) if x and not y),
                        sum(1 for x, y in zip(raw_a, raw_b) if y and not x)), 4),
                    "mcnemar_p_deb": round(mcnemar_exact(
                        sum(1 for x, y in zip(deb_a, deb_b) if x and not y),
                        sum(1 for x, y in zip(deb_a, deb_b) if y and not x)), 4),
                    "pred_hist_b": hist_b,
                    "label_mean_logp_b": {k: round(v, 3) for k, v in means.items()},
                }
                out.append(row)
                print(f"{split + '/' + mode + '/' + str(shots):<22}"
                      f"{row['raw_a']:12.2f}%{row['raw_b']:12.2f}%{row['raw_b'] - row['raw_a']:+7.2f}"
                      f"{row['deb_a']:13.2f}%{row['deb_b']:13.2f}%{row['deb_b'] - row['deb_a']:+7.2f}"
                      f"{row['mcnemar_p_raw']:11.3g}{row['mcnemar_p_deb']:11.3g}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"label_a": args.label_a, "label_b": args.label_b, "rows": out}, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
