import argparse
import json
import os
import sys
from collections import Counter

from . import metrics, mine, models, run


def main():
    p = argparse.ArgumentParser(prog="python -m belief_eval")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("mine", help="find low->high visibility sequences in nuScenes")
    m.add_argument("--dataroot", required=True)
    m.add_argument("--version", default="v1.0-mini")
    m.add_argument("--category", default="human.pedestrian")
    m.add_argument("--object-name", default="pedestrian")
    m.add_argument("--length", type=int, default=6)
    m.add_argument("--min-px", type=int, default=40, help="min target height in px on the evidence frame")
    m.add_argument("--only-downloaded", action="store_true", help="skip frames whose image is missing")
    m.add_argument("--out", default="sequences.jsonl")

    c = sub.add_parser("mine-controls", help="find pedestrian-free control sequences in nuScenes")
    c.add_argument("--dataroot", required=True)
    c.add_argument("--version", default="v1.0-trainval")
    c.add_argument("--positives", default="sequences_trainval.jsonl",
                   help="positive sequences: their scenes are used first and their evidence indices copied")
    c.add_argument("--n", type=int, default=75)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--only-downloaded", action="store_true", help="skip frames whose image is missing")
    c.add_argument("--out", default="sequences_control.jsonl")
    c.add_argument("--images-out", default="needed_images_control.txt",
                   help="list of the images the controls use, for tar -T")

    r = sub.add_parser("run", help="run a VLM over mined sequences")
    r.add_argument("--dataroot", required=True)
    r.add_argument("--sequences", default="sequences.jsonl")
    r.add_argument("--model", default="mock", help="'mock' or a Hugging Face model id")
    r.add_argument("--modes", nargs="+", default=list(run.MODES), choices=run.MODES)
    r.add_argument("--4bit", dest="load_4bit", action="store_true")
    r.add_argument("--max-side", type=int, default=1024, help="longest image side fed to the model; 40 px targets need ~1024")
    r.add_argument("--limit", type=int)
    r.add_argument("--out", default="results.jsonl")

    s = sub.add_parser("score", help="compute metrics from results")
    s.add_argument("results", nargs="+")
    s.add_argument("--n-boot", type=int, default=1000)

    g = sub.add_parser("figures", help="render report figures from results")
    g.add_argument("results", nargs="+")
    g.add_argument("--sequences", default="sequences_trainval.jsonl")
    g.add_argument("--dataroot", help="nuScenes root; if given, also draws example frame strips")
    g.add_argument("--out", default="figures")
    for sp in (s, g):
        sp.add_argument("--exclude", default="excluded_controls.txt",
                        help="sequence ids to leave out (e.g. controls found to show a person), "
                             "relative to the current directory; warns and leaves nothing out "
                             "if the file does not exist")

    a = p.parse_args()
    if a.cmd == "mine":
        seqs = mine.mine(a.dataroot, a.version, a.category, a.object_name, a.length,
                         a.min_px, a.only_downloaded)
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x) + "\n" for x in seqs)
        print(f"{len(seqs)} sequences -> {a.out}")
    elif a.cmd == "mine-controls":
        with open(a.positives, encoding="utf-8") as f:
            positives = [json.loads(line) for line in f]
        seqs = mine.mine_controls(a.dataroot, positives, a.version, a.n, seed=a.seed,
                                  only_downloaded=a.only_downloaded)
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x) + "\n" for x in seqs)
        images = sorted({fr["image"] for x in seqs for fr in x["frames"]})
        with open(a.images_out, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(i + "\n" for i in images)
        in_pos = len({x["scene"] for x in seqs} & {p["scene"] for p in positives})
        conds = dict(sorted(Counter(x["condition"] for x in seqs).items()))
        print(f"{len(seqs)} control sequences ({in_pos} from scenes with positives; {conds}) -> {a.out}; "
              f"{len(images)} images -> {a.images_out}")
    elif a.cmd == "run":
        with open(a.sequences, encoding="utf-8") as f:
            seqs = [json.loads(line) for line in f][:a.limit]
        model = models.load_model(a.model, a.load_4bit, a.max_side)
        run.run(model, a.model, seqs, a.modes, a.dataroot, a.out)
        print(f"results -> {a.out}")
    else:
        results = []
        for path in a.results:
            with open(path, encoding="utf-8") as f:
                results += [json.loads(line) for line in f]
        if os.path.isfile(a.exclude):
            drop = metrics.load_excluded(a.exclude)
            hit = {r["id"] for r in results} & drop
            results = [r for r in results if r["id"] not in drop]
            print(f"left out {len(hit)} sequences listed in {a.exclude}", file=sys.stderr)
        else:
            print(f"WARNING: exclude file {a.exclude!r} not found (cwd: {os.getcwd()}); "
                  "no sequences are left out", file=sys.stderr)
        if a.cmd == "score":
            print(json.dumps(metrics.summarize(results, a.n_boot), indent=2))
        else:
            from . import figures
            with open(a.sequences, encoding="utf-8") as f:
                seqs = {s["id"]: s for s in map(json.loads, f)}
            print("figures ->", a.out, figures.make_all(results, seqs, a.out, a.dataroot))


if __name__ == "__main__":
    main()
