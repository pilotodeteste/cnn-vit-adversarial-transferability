"""Repository audit: code integrity, data integrity and reproducibility of the numbers cited in the reports.

Usage (from the repository root, CPU only; needs numpy, pandas, scipy, matplotlib):
    python audit/audit.py                 # full audit, writes audit/AUDIT_REPORT.md
    python audit/audit.py --skip-clone    # skip the check that re-applies the patch to a fresh clone of the base repo

Checks
  1. secrets      no tokens/keys committed (GitHub, Hugging Face, OpenAI, AWS, private keys)
  2. notebooks    every `%%writefile` cell embedded in the notebooks is identical to the file in colab/src/
  3. patch        colab/src/patch_oficial.py applies cleanly to the base repository at the pinned commit
  4. data         expected row counts, unique keys and value ranges of every results file in data/results/
  5. models       every trained model has DONE.json, a final checkpoint and a complete per-epoch log; data/ mirror is
                 byte-identical to Drive (data/MANIFEST.sha256, written by notebook 17)
  6. numbers      key numbers cited in the reports (drafts 1-5) are recomputed from data/ and found in the LaTeX sources;
                 the reports are kept out of the public repository, so without report/ the numbers are only recomputed
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "colab", "src")
DATA = os.path.join(ROOT, "data")
os.environ["TAS_ROOT"] = DATA
sys.path.insert(0, SRC)
import tas_colab as T  # noqa: E402

KEY = ["surrogate", "eps", "mode", "target"]
RESULTS = []


def check(section, name, ok, detail=""):
    """ok=None records a skipped check (prerequisite missing); it does not fail the audit."""
    RESULTS.append((section, name, ok if ok is None else bool(ok), detail))
    status = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
    print(f"[{status}] {section}: {name}" + (f" -- {detail}" if detail else ""))


# ----------------------------------------------------------------------------- 1. secrets
SECRET_PATTERNS = {
    "GitHub token": r"\b(gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}",
    "OpenAI/Anthropic key": r"\b(sk-[A-Za-z0-9]{32,}|sk-ant-[A-Za-z0-9-]{20,})",
    "AWS key": r"\bAKIA[0-9A-Z]{16}\b",
    "private key": r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----",
}


def audit_secrets():
    hits = []
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        for f in files:
            if f.endswith((".pdf", ".png", ".docx", ".npz", ".pkl", ".pt")):
                continue
            p = os.path.join(base, f)
            try:
                txt = open(p, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            for label, pat in SECRET_PATTERNS.items():
                if re.search(pat, txt):
                    hits.append(f"{label} in {os.path.relpath(p, ROOT)}")
    check("secrets", "no credentials in the repository", not hits, "; ".join(hits))


# ----------------------------------------------------------------------------- 2. notebooks
def audit_notebooks():
    bad, n = [], 0
    for f in sorted(os.listdir(os.path.join(ROOT, "colab"))):
        if not f.endswith(".ipynb"):
            continue
        nb = json.load(open(os.path.join(ROOT, "colab", f), encoding="utf-8"))
        for c in nb["cells"]:
            src = "".join(c["source"])
            m = re.match(r"%%writefile /content/tas_src/(\S+)\n", src)
            if not m:
                continue
            n += 1
            body = src[m.end():]
            ref = open(os.path.join(SRC, m.group(1)), encoding="utf-8").read().strip("\n")
            if body.strip("\n") != ref:
                bad.append(f"{f}:{m.group(1)}")
    check("notebooks", f"{n} embedded source cells match colab/src/", not bad,
          ("stale: " + ", ".join(bad) + " -> run `python colab/build_notebooks.py`") if bad else "")


# ----------------------------------------------------------------------------- 3. patch
def audit_patch():
    import patch_oficial
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "base")
        r = subprocess.run(["git", "clone", "-q", T.REPO_URL, repo], capture_output=True, text=True)
        if r.returncode != 0:
            check("patch", "clone base repository", False, r.stderr.strip()[:200])
            return
        subprocess.run(["git", "-C", repo, "checkout", "-q", T.PINNED_COMMIT], check=True)
        try:
            patch_oficial.apply(repo, verbose=False)
            stamp = open(os.path.join(repo, ".tas_patch_version")).read().strip()
            check("patch", f"applies to {T.PINNED_COMMIT[:7]} and compiles", stamp == patch_oficial.PATCH_VERSION, stamp)
        except Exception as e:  # noqa: BLE001
            check("patch", f"applies to {T.PINNED_COMMIT[:7]}", False, f"{type(e).__name__}: {e}")


# ----------------------------------------------------------------------------- 4. data
def _read(name):
    return pd.read_csv(os.path.join(DATA, "results", name))


def audit_data():
    subs24 = [d["name"] for d in T.done_runs("surrogate")]
    f2 = [d["name"] for d in T.done_runs("surrogate", "cifar10_f2")]
    d3 = [d["name"] for d in T.done_runs("surrogate", "cifar10_d3")]
    check("data", "surrogate counts (24 CNN, 10 Phase 2, 12 Draft 3)", (len(subs24), len(f2), len(d3)) == (24, 10, 12),
          f"{len(subs24)}, {len(f2)}, {len(d3)}")
    tag = T.asr_tag()
    nt = {"main": 4, "tf": 5, "f2": 9, "d3alvos": 3, "d3": 12}
    expected = {f"asr_{tag}.csv": (subs24, nt["main"], 2), f"asr_{tag}_tf.csv": (subs24, nt["tf"], 2),
                f"asr_{tag}_f2.csv": (f2, nt["f2"], 2), f"asr_{tag}_d3alvos.csv": (subs24, nt["d3alvos"], 2),
                f"asr_{tag}_d3.csv": (d3, nt["d3"], 2),
                "asr_cifar10_test_mifgsm.csv": (subs24 + f2, 9, 1), "asr_cifar10_test_difgsm.csv": (subs24 + f2, 9, 1)}
    for f, (subs, n_t, n_modes) in expected.items():
        df = _read(f)
        df = df[df.surrogate.isin(subs)]
        key = KEY + (["attack"] if "attack" in df.columns else [])
        want = len(subs) * 3 * n_modes * (n_t + 1)          # +1 = white-box row
        dup = df.duplicated(key).sum()
        rng = df[["asr_paper", "asr_cond"]].stack()
        nan = df[df.target != "WHITE-BOX"][["asr_paper", "asr_cond"]].isna().sum().sum()
        check("data", f"{f}: {want} rows, unique keys, ASR in [0, 100], no NaN",
              len(df.drop_duplicates(key)) == want and rng.between(0, 100).all() and nan == 0,
              f"{len(df.drop_duplicates(key))} unique rows ({dup} duplicates superseded), {nan} NaN")
    ms = _read("ms_cifar10_test.csv").drop_duplicates("surrogate", keep="last")
    need = set(subs24 + f2 + d3)
    check("data", "smoothness (MS) for every surrogate", need <= set(ms.surrogate) and (ms.ms_mean > 0).all(),
          f"missing: {sorted(need - set(ms.surrogate))}")
    gs = _read("gs_cifar10_test.csv").drop_duplicates(["surrogate", "target"], keep="last")
    pairs = set(map(tuple, gs[["surrogate", "target"]].values))
    all_t = [*T.ALL_TARGETS, *T.D3_TARGETS]
    want = {(s, t) for s in subs24 for t in all_t} | {(s, t) for s in f2 for t in T.ALL_TARGETS} | \
           {(s, t) for s in d3 for t in all_t}
    check("data", f"gradient similarity (GS) for all {len(want)} surrogate-target pairs", want <= pairs,
          f"missing {len(want - pairs)}")
    sp = _read("espectros_pert.csv").drop_duplicates(["surrogate", "eps"])
    check("data", "perturbation spectra for every surrogate and eps", len(sp[sp.surrogate.isin(need)]) == 3 * len(need),
          f"{len(sp[sp.surrogate.isin(need)])} of {3 * len(need)}")
    gb = _read("gs_bandas_cifar10_test.csv").drop_duplicates(["surrogate", "target", "banda"])
    check("data", "band-limited GS (Draft 2)", len(gb[gb.surrogate.isin(subs24 + f2)]) == (len(subs24) + len(f2)) * 9 * 5,
          f"{len(gb[gb.surrogate.isin(subs24 + f2)])} rows")
    # Draft 4: ImageNet-scale validation (pre-trained models)
    import imagenet_scale as IN
    S, Tg = set(IN.SURROGATES), set(IN.TARGETS)
    a = _read("in_asr.csv")
    nan = a[a.target != "WHITE-BOX"][["asr_paper", "asr_cond"]].isna().sum().sum()
    check("data", f"in_asr.csv: {len(S) * 3 * (len(Tg) + 1)} rows (17 surrogates x 3 eps x 12 targets + white-box), "
          "unique keys, ASR in [0, 100], no NaN",
          len(a.drop_duplicates(KEY)) == len(S) * 3 * (len(Tg) + 1) == len(a) and set(a.surrogate) == S and nan == 0
          and a[["asr_paper", "asr_cond"]].stack().between(0, 100).all(), f"{len(a)} rows, {nan} NaN")
    ms, gs, sp, cl = _read("in_ms.csv"), _read("in_gs.csv"), _read("in_spectra.csv"), _read("in_clean.csv")
    check("data", "ImageNet smoothness, GS (17 x 12) and spectra (17 x 3) complete",
          set(ms.surrogate) == S and (ms.ms_mean > 0).all() and len(gs.drop_duplicates(["surrogate", "target"])) == 204
          and len(sp.drop_duplicates(["surrogate", "eps"])) == 51, f"{len(ms)}, {len(gs)}, {len(sp)} rows")
    check("data", "29 pre-trained models load correctly (top-1 within 5 p.p. of the published value)",
          set(cl.model) == S | Tg and (cl.top1 >= cl.top1_published - IN.CLEAN_TOL).all(),
          f"largest shortfall {(cl.top1_published - cl.top1).max():.2f} p.p.")


# ----------------------------------------------------------------------------- 5. models
def audit_models():
    listing = json.load(open(os.path.join(DATA, "runs_file_listing.json")))
    no_ckpt = [n for n, fs in listing.items() if "DONE.json" in fs and "model-fin-model.pkl" not in fs]
    not_done = [n for n, fs in listing.items() if "DONE.json" not in fs]
    stale = [n for n, fs in listing.items() if "DONE.json" in fs and any(f.startswith("ckpt") for f in fs)]
    check("models", f"{len(listing)} trained models, all finished with a final checkpoint", not (no_ckpt or not_done),
          f"no checkpoint: {no_ckpt}; unfinished: {not_done}")
    check("models", "no leftover resume checkpoints in finished runs", not stale, ", ".join(stale))
    # per-epoch log: metrics.csv (written every epoch) and times.json (epoch timings and test accuracy). The first
    # target (vgg16) predates metrics.csv; the log is complete if either file covers every epoch.
    bad, notes = [], []
    for n in listing:
        run = os.path.join(DATA, "runs", n)
        done = json.load(open(os.path.join(run, "DONE.json")))
        ep = json.load(open(os.path.join(run, "times.json")))["epochs"]
        logs = {"times.json": (len(ep), float(ep[-1]["test_acc"]))}
        if os.path.exists(os.path.join(run, "metrics.csv")):
            m = pd.read_csv(os.path.join(run, "metrics.csv"))
            logs["metrics.csv"] = (len(m), float(m.test_acc.iloc[-1]))
        else:
            notes.append(f"{n}: no metrics.csv")
        full = {k: v for k, v in logs.items() if v[0] == done["epochs"] and abs(v[1] - done["final_test_acc"]) < 1e-4}
        if not full:
            bad.append(f"{n}: {logs} vs DONE {done['epochs']} epochs / {done['final_test_acc']}")
        notes += [f"{n}: {k} has {v[0]} of {done['epochs']} epochs" for k, v in logs.items() if v[0] != done["epochs"]]
    check("models", "per-epoch log covers every epoch and ends at the reported accuracy", not bad,
          "; ".join(bad + notes))
    man = os.path.join(DATA, "MANIFEST.sha256")
    if not os.path.exists(man):
        check("models", "data/ mirror matches the Drive manifest", None, "data/MANIFEST.sha256 missing: run notebook 17")
    else:
        import hashlib
        entries = dict(reversed(l.split("  ", 1)) for l in open(man).read().splitlines() if l)
        local = [os.path.relpath(os.path.join(b, f), DATA) for sub in ("runs", "results")
                 for b, _, fs in os.walk(os.path.join(DATA, sub)) for f in fs]
        diff = [f for f in local if entries.get(f) != hashlib.sha256(open(os.path.join(DATA, f), "rb").read()).hexdigest()]
        n_ckpt = sum(f.endswith("model-fin-model.pkl") for f in entries)
        check("models", f"data/ mirror ({len(local)} files) matches the Drive manifest; {n_ckpt} checkpoints hashed",
              not diff and n_ckpt == len(listing), ", ".join(diff[:10]))
    accs = []
    for d in T.done_runs("surrogate"):
        ref = T.PAPER_CLEAN_ACC.get(T.recipe_of(d["name"]))
        accs.append(abs(100 * d["final_test_acc"] - ref))
    check("models", "clean accuracy of the 24 surrogates within 1.5 p.p. of the paper", max(accs) <= 1.5,
          f"max deviation {max(accs):.2f} p.p.")


# ----------------------------------------------------------------------------- 6. numbers in the reports
def _pt(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def audit_numbers():
    import draft2_analises as D
    import draft3_analises as D3
    import figuras_draft as F
    rep = os.path.join(ROOT, "report")
    tex = {k: open(os.path.join(rep, f"{k}.tex"), encoding="utf-8").read()
           for k in ("draft1", "draft2", "draft3", "draft4", "draft5") if os.path.exists(os.path.join(rep, f"{k}.tex"))}
    d = F.load()
    cmp = F._cmp(d)
    reg = F._regs(d)
    h1 = reg[reg.alvo.isin(T.H1_ALVOS)]
    subs24 = d["subs"]
    tag = T.asr_tag()
    ler = lambda f: _read(f).drop_duplicates(KEY, keep="last")
    asr_all = pd.concat([ler(f"asr_{tag}.csv"), ler(f"asr_{tag}_tf.csv"), ler(f"asr_{tag}_f2.csv"),
                         ler(f"asr_{tag}_d3alvos.csv"), ler(f"asr_{tag}_d3.csv")]).drop_duplicates(KEY, keep="last")
    ms = _read("ms_cifar10_test.csv").drop_duplicates("surrogate", keep="last")
    gs = _read("gs_cifar10_test.csv").drop_duplicates(["surrogate", "target"], keep="last")
    mg = ms.merge(gs.pivot(index="surrogate", columns="target", values="gs_mean").add_prefix("gs_").reset_index(),
                  on="surrogate", how="left")
    f2 = [x["name"] for x in T.done_runs("surrogate", "cifar10_f2")]
    vit = [n for n in f2 if n.startswith("f2-vit")]
    d3 = [x["name"] for x in T.done_runs("surrogate", "cifar10_d3")]
    a4 = asr_all[(asr_all["mode"] == "untargeted") & (asr_all.eps == 4) & asr_all.surrogate.isin(subs24)]
    cond4 = a4.groupby("target").asr_cond.mean()
    _, hconj = D.h1_conjunta(asr_all, mg, subs24 + vit)
    _, r1 = D3.r1_report(asr_all, mg, subs24)
    esp = _read("espectros_pert.csv").drop_duplicates(["surrogate", "eps"], keep="last")
    _, r2 = D3.r2_report(asr_all, esp, mg, subs24, d3)
    t3, cmp3 = D3.replicacao_novas(asr_all[asr_all.surrogate.isin(d3)])
    vitms = ms.set_index("surrogate").ms_mean
    cases = [
        ("draft1", "replication MAE (p.p.)", _pt(cmp.delta.abs().mean(), 2)),
        ("draft1", "replication MAE without ResNet-50", _pt(cmp[cmp.target != "resnet50"].delta.abs().mean(), 2)),
        ("draft1", "H1 median R2_1", _pt(h1.R2_1.median(), 3)),
        ("draft1", "H1 minimum R2_1", _pt(h1.R2_1.min(), 3)),
        ("draft2", "control: ResNet-50 conditional ASR eps 4", _pt(cond4["resnet50"], 1)),
        ("draft2", "control: ResNet-50+tf conditional ASR eps 4", _pt(cond4["resnet50_tf"], 1)),
        ("draft2", "control: ViT+tf conditional ASR eps 4", _pt(cond4["vit_s4_tf"], 1)),
        ("draft2", "joint H1 median R2_1 (33 surrogates)", _pt(hconj.R2_1.median(), 3)),
        ("draft2", "joint H1 minimum R2_1", _pt(hconj.R2_1.min(), 3)),
        ("draft2", "ViT ST smoothness (mean MS)", f"{vitms.reindex([n for n in vit if 'vit-ST' in n]).mean():.0f}"),
        ("draft2", "ViT SAM smoothness (mean MS)", f"{vitms.reindex([n for n in vit if 'vit-SAM' in n]).mean():.0f}"),
        ("draft3", "factorial: MixUp GS on ResNet-50+MixUp", _pt(r1.set_index("alvo").loc["resnet50_mu", "GS_MixUp"], 3)),
        ("draft3", "factorial: AdamW-only conditional ASR eps 4", _pt(r1.set_index("alvo").loc["resnet50_adamw", "ASR_cond_eps4"], 1)),
        ("draft3", "factorial: +MixUp conditional ASR eps 4", _pt(r1.set_index("alvo").loc["resnet50_mu", "ASR_cond_eps4"], 1)),
        ("draft3", "factorial: +RandAugment conditional ASR eps 4", _pt(r1.set_index("alvo").loc["resnet50_ra", "ASR_cond_eps4"], 1)),
        ("draft3", "R2: median out-of-sample R2 of LFR", _pt(r2.R2oos_lfr4.median(), 2)),
        ("draft3", "replication of the new recipes (p.p.)", _pt(cmp3.delta.abs().mean(), 1)),
    ]
    import imagenet_scale as IN
    din = IN.load_results(os.path.join(DATA, "results"))
    _, i1 = IN.i1_report(din)
    _, i2 = IN.i2_report(din)
    _, i3 = IN.i3_report(din)
    _, i4 = IN.i4_report(din)
    i2 = i2.set_index("target")
    cases += [
        ("draft4", "I1: median R2_1 over 15 cells", _pt(i1.R2_1.median(), 3)),
        ("draft4", "I1: minimum R2_1", _pt(i1.R2_1.min(), 3)),
        ("draft4", "I2: GS of plain ResNet-50 on R101-tv", _pt(i2.loc["r101-tv", "GS_plain"], 3)),
        ("draft4", "I2: GS of MixUp ResNet-50 on R101-tv", _pt(i2.loc["r101-tv", "GS_mix"], 3)),
        ("draft4", "I3: median Spearman of LFR", _pt(i3.spearman_lfr.median(), 2)),
        ("draft4", "I3: median Spearman of smoothness", _pt(i3.spearman_smooth.median(), 2)),
        ("draft4", "I4: standard ResNet-50 mean ASR eps 8", _pt(i4.loc[8, "r50-madry0"], 1)),
        ("draft4", "I4: AT eps 0.5 mean ASR eps 8", _pt(i4.loc[8, "r50-at0.5"], 1)),
        ("draft4", "I4: AT eps 3 mean ASR eps 8", _pt(i4.loc[8, "r50-at3"], 1)),
    ]
    import posthoc_draft4 as PH
    lf = PH.lfr_dentro_dos_grupos(din)
    _, p_perm, _, _ = PH.permutacao_i2(din)
    cases += [
        ("draft4", "post hoc: LFR Spearman within groups (median)", _pt(lf["intra (centrado)"].median(), 2)),
        ("draft4", "post hoc: I2 permutation p-value", "p=" + _pt(p_perm, 3)),
    ]
    # the final report (Draft 5) reuses the central numbers: they must match the same recomputed values
    d5 = {"replication MAE (p.p.)", "replication MAE without ResNet-50", "H1 median R2_1",
          "control: ResNet-50 conditional ASR eps 4", "control: ResNet-50+tf conditional ASR eps 4",
          "control: ViT+tf conditional ASR eps 4", "joint H1 median R2_1 (33 surrogates)",
          "R2: median out-of-sample R2 of LFR", "I1: median R2_1 over 15 cells", "I2: GS of plain ResNet-50 on R101-tv",
          "I2: GS of MixUp ResNet-50 on R101-tv", "I3: median Spearman of LFR", "I4: standard ResNet-50 mean ASR eps 8",
          "I4: AT eps 0.5 mean ASR eps 8", "I4: AT eps 3 mean ASR eps 8",
          "post hoc: LFR Spearman within groups (median)", "post hoc: I2 permutation p-value"}
    cases += [("draft5", label, val) for doc, label, val in list(cases) if label in d5]
    # notebook 20 (R3, R4): the Draft 5 factorial paragraph uses the 3-seed means and the ViT corners
    import factorial_checks as FC
    dfc = FC.load(os.path.join(DATA, "results"))
    vit = {c: FC.corner_stats(dfc, FC.target_id("vit", c, T.TARGET_SEED)) for c in FC.CORNERS}
    _, r4tab, _ = FC.r4_report(dfc)
    r4 = r4tab.groupby("corner")[["GS_MixUp", "r(GS,ASR)_eps8", "ASR_cond_eps4"]].mean()
    gpu_h = sum(json.load(open(f))["gpu_hours"] for f in glob.glob(os.path.join(DATA, "runs", "*", "DONE.json")))
    cases += [
        ("draft5", "R3: r(GS, ASR) on the ViT without MixUp", _pt(vit["none"]["r(GS,ASR)_eps8"], 2)),
        ("draft5", "R3: r(GS, ASR) on the ViT with MixUp only", _pt(vit["mixup"]["r(GS,ASR)_eps8"], 2)),
        ("draft5", "R3: MixUp GS on the ViT with MixUp only", _pt(vit["mixup"]["GS_MixUp"], 3)),
        ("draft5", "R3: ViT with MixUp only conditional ASR eps 4", _pt(vit["mixup"]["ASR_cond_eps4"], 1)),
        ("draft5", "R4: MixUp GS on ResNet-50+MixUp (3-seed mean)", _pt(r4.loc["mixup", "GS_MixUp"], 3)),
        ("draft5", "R4: r(GS, ASR) on ResNet-50+MixUp (3-seed mean)", _pt(r4.loc["mixup", "r(GS,ASR)_eps8"], 2)),
        ("draft5", "R4: AdamW-only conditional ASR eps 4 (3-seed mean)", _pt(r4.loc["none", "ASR_cond_eps4"], 1)),
        ("draft5", "R4: +MixUp conditional ASR eps 4 (3-seed mean)", _pt(r4.loc["mixup", "ASR_cond_eps4"], 1)),
        ("draft5", "R4: +RandAugment conditional ASR eps 4 (3-seed mean)", _pt(r4.loc["randaug", "ASR_cond_eps4"], 1)),
        ("draft5", "R4: both conditional ASR eps 4 (3-seed mean)", _pt(r4.loc["both", "ASR_cond_eps4"], 1)),
        ("draft5", "training cost of the 69 models (GPU-h)", _pt(gpu_h, 1)),
    ]
    tex = {k: v.replace("{,}", ",").replace("$", "").replace("−", "-") for k, v in tex.items()}
    for doc, label, val in cases:
        if doc not in tex:
            check("numbers", f"{doc}: {label} = {val}", None, f"{doc}.tex not in this copy (recomputed only)")
            continue
        # the number must appear as a whole number: "64,2" must not match inside "164,2" or "64,25"
        found = re.search(r"(?<![\d,])" + re.escape(val) + r"(?![\d])", tex[doc]) is not None
        check("numbers", f"{doc}: {label} = {val}", found, "" if found else f"not found in {doc}.tex")


def write_report(path):
    ok = sum(r[2] is True for r in RESULTS)
    skip = sum(r[2] is None for r in RESULTS)
    lines = ["# Audit report", "", f"Generated by `audit/audit.py`: **{ok}/{len(RESULTS) - skip} checks passed**"
             + (f", {skip} skipped" if skip else "") + ".", "",
             "| Section | Check | Result | Detail |", "|---|---|---|---|"]
    for sec, name, passed, det in RESULTS:
        res = "SKIP" if passed is None else ("PASS" if passed else "**FAIL**")
        lines.append(f"| {sec} | {name} | {res} | {det.replace('|', '/')} |")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-clone", action="store_true")
    args = ap.parse_args()
    audit_secrets()
    audit_notebooks()
    if not args.skip_clone:
        audit_patch()
    audit_data()
    audit_models()
    audit_numbers()
    write_report(os.path.join(ROOT, "audit", "AUDIT_REPORT.md"))
    sys.exit(0 if all(r[2] is not False for r in RESULTS) else 1)
