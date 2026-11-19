"""Analises do Draft 2 (notebook 13). Tudo idempotente e gravado em results/ no Drive.

GPU (minutos a ~1,5 h):
  run_attacks_extra  MI-FGSM e DI-FGSM (sem alvo) nos substitutos ja treinados: o achado vale alem do PGD?
  run_gs_bandas      GS com os gradientes filtrados por banda de frequencia (candidata a contribuicao metodologica:
                     uma similaridade que funcione entre familias; ver docs/problems_and_decisions.md, secao 11)
  dados_qualitativos mapas de saliencia e perturbacoes das mesmas imagens em varios modelos (figura qualitativa)
CPU:
  run_espectros      espectro radial das perturbacoes PGD ja salvas (quanto da energia esta em baixa frequencia)
  h2_report, h1_conjunta, controle_report: regras fixadas antes de rodar (tas_colab, bloco "Regras do Draft 2")
"""
import json
import os
import time

import numpy as np
import pandas as pd

import tas_colab as T

KEY = ["surrogate", "eps", "mode", "target"]
BANDAS = (2, 4, 8, 16, None)        # raio maximo no espectro centrado (32x32: canto em ~22,6); None = gradiente inteiro


# ----------------------------------------------------------------------------- ataques alem do PGD
def _diversidade(x, gen, rmin=28, p=0.5):
    """Input diversity (Xie et al., CVPR 2019) em 32x32: com prob. p, reduz para rnd x rnd (rnd em [rmin, 32)) e
    preenche com zeros numa posicao aleatoria (como o DIFGSM do torchattacks com resize_rate 0,9)."""
    import torch
    import torch.nn.functional as Fn
    if torch.rand(1, generator=gen).item() >= p:
        return x
    rnd = int(torch.randint(rmin, 32, (1,), generator=gen))
    xr = Fn.interpolate(x, size=(rnd, rnd), mode="nearest")
    pad = 32 - rnd
    top = int(torch.randint(0, pad + 1, (1,), generator=gen))
    left = int(torch.randint(0, pad + 1, (1,), generator=gen))
    return Fn.pad(xr, (left, pad - left, top, pad - top), value=0.0)


def fgsm_iterativo(model, x_uint8, y, eps, kind, steps=20, step=2, mu=1.0, bs=250, device="cuda", seed=0):
    """MI-FGSM (Dong et al., CVPR 2018; momento mu = 1 sobre o gradiente normalizado em L1) ou DI-FGSM (Xie et al.,
    CVPR 2019; sem momento). L-inf, sem alvo, mesmo orcamento do PGD (20 passos de 2/255), saida uint8."""
    import torch
    assert kind in ("mifgsm", "difgsm"), kind
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = np.empty_like(x_uint8)
    e, a = eps / 255.0, step / 255.0
    for i in range(0, len(x_uint8), bs):
        x0 = T.to_tensor(x_uint8[i:i + bs], device)
        yb = torch.from_numpy(y[i:i + bs]).to(device)
        xa, g = x0.clone(), torch.zeros_like(x0)
        for _ in range(steps):
            xa.requires_grad_(True)
            inp = _diversidade(xa, gen) if kind == "difgsm" else xa
            loss = torch.nn.functional.cross_entropy(model(inp), yb)
            grad = torch.autograd.grad(loss, xa)[0]
            if kind == "mifgsm":
                g = mu * g + grad / grad.abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
                upd = g
            else:
                upd = grad
            xa = xa.detach() + a * upd.sign()
            xa = torch.min(torch.max(xa, x0 - e), x0 + e).clamp(0, 1)
        out[i:i + bs] = (xa * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    assert np.abs(out.astype(np.int16) - x_uint8.astype(np.int16)).max() <= eps
    return out


def run_attacks_extra(subs, targets, kind, eps_list=(4, 8, 16), device="cuda"):
    """ASR de MI-FGSM/DI-FGSM (sem alvo) em asr_cifar10_test_<kind>.csv, mesmo formato do PGD. Os exemplos NAO sao
    salvos (todos os alvos ja estao treinados; economiza ~3 GB no Drive). Idempotente por (substituto, eps, alvo)."""
    res = T.dfile("results", f"asr_cifar10_test_{kind}.csv")
    x, y = T.cifar_test()
    done = set()
    if os.path.exists(res):
        done = set(map(tuple, pd.read_csv(res)[KEY].astype(str).values))
    want = ["WHITE-BOX", *targets]
    jobs = [(n, e) for n in subs for e in eps_list if any((n, str(e), "untargeted", t) not in done for t in want)]
    print(f"{kind}: {len(jobs)} combinacoes (substituto, eps) pendentes", flush=True)
    if not jobs:
        return pd.read_csv(res).drop_duplicates(KEY, keep="last")
    alvos = {a: T.load_model(a, T.target_name(a), device, "cifar10") for a in targets}
    limpo = {a: T.predict(m, x, device=device) for a, m in alvos.items()}
    cur = sur = p_sur = None
    for k, (name, eps) in enumerate(jobs, 1):
        if name != cur:
            cur, sur = name, T.load_model(T.arch_of(name), name, device, "cifar10")
            p_sur = T.predict(sur, x, device=device)
        t0 = time.time()
        adv = fgsm_iterativo(sur, x, y, eps, kind, device=device, seed=eps)
        p_adv = T.predict(sur, adv, device=device)
        rows = [{"surrogate": name, "eps": eps, "mode": "untargeted", "target": "WHITE-BOX", "attack": kind,
                 **T.asr_metrics(p_adv, p_sur, y, False)}]
        rows += [{"surrogate": name, "eps": eps, "mode": "untargeted", "target": a, "attack": kind,
                  **T.asr_metrics(T.predict(m, adv, device=device), limpo[a], y, False, sur_adv=p_adv, sur_clean=p_sur)}
                 for a, m in alvos.items()]
        T._append_csv(res, rows, KEY)
        print(f"[{k}/{len(jobs)}] {kind} {name} eps={eps}: " + " ".join(f"{r['target']} {r['asr_paper']:.1f}%" for r in rows)
              + f" | {time.time() - t0:.0f}s", flush=True)
    return pd.read_csv(res).drop_duplicates(KEY, keep="last")


# ----------------------------------------------------------------------------- frequencia
def _mascara(r, n=32, device="cpu"):
    import torch
    f = torch.fft.fftfreq(n, d=1.0 / n).to(device)          # 0, 1, ..., 15, -16, ..., -1
    rr = (f.view(-1, 1) ** 2 + f.view(1, -1) ** 2).sqrt()
    return (rr <= r).float()


def passa_baixa(g, r):
    """Mantem so as frequencias espaciais com raio <= r (por canal). g: [B, C, 32, 32]."""
    import torch
    if r is None:
        return g
    G = torch.fft.fft2(g)
    return torch.fft.ifft2(G * _mascara(r, g.shape[-1], g.device)).real


def run_gs_bandas(subs, targets, n=1000, bandas=BANDAS, device="cuda", bs=250):
    """GS por banda: cosseno entre os gradientes de entrada do substituto e do alvo depois de um filtro passa-baixa de
    raio r. r = None reproduz a GS do artigo (conferencia contra gs_cifar10_test.csv). Mesmas 1000 imagens do MS/GS.
    Grava results/gs_bandas_cifar10_test.csv (surrogate, target, banda, gs)."""
    import torch
    f = T.dfile("results", "gs_bandas_cifar10_test.csv")
    x, y = T.cifar_test()
    idx = np.random.default_rng(0).choice(len(x), min(n, len(x)), replace=False)   # = run_ms_gs
    xs, ys = x[idx], y[idx]
    done = set(map(tuple, pd.read_csv(f)[["surrogate", "target"]].values)) if os.path.exists(f) else set()
    alvos, grads_alvo = {}, {}
    for k, name in enumerate(subs, 1):
        need = [a for a in targets if (name, a) not in done]
        if not need:
            continue
        sur = T.load_model(T.arch_of(name), name, device, "cifar10")
        rows = []
        for a in need:
            if a not in alvos:
                alvos[a] = T.load_model(a, T.target_name(a), device, "cifar10")
            acc = {b: [] for b in bandas}
            for i in range(0, len(xs), bs):
                xb = T.to_tensor(xs[i:i + bs], device)
                yb = torch.from_numpy(ys[i:i + bs]).to(device)
                gs_ = T.input_grads(sur, xb, yb).view(xb.shape)
                ga = T.input_grads(alvos[a], xb, yb).view(xb.shape)
                for b in bandas:
                    acc[b].append(torch.nn.functional.cosine_similarity(
                        passa_baixa(gs_, b).flatten(1), passa_baixa(ga, b).flatten(1)).cpu().numpy())
            rows += [{"surrogate": name, "target": a, "banda": "todas" if b is None else str(b),
                      "gs": float(np.concatenate(acc[b]).mean())} for b in bandas]
        T._append_csv(f, rows, ["surrogate", "target", "banda"]) if os.path.exists(f) else pd.DataFrame(rows).to_csv(f, index=False)
        print(f"[{k}/{len(subs)}] {name}: " + " ".join(f"{r['target']}@{r['banda']} {r['gs']:.3f}" for r in rows
                                                     if r["banda"] in ("4", "todas")), flush=True)
    return pd.read_csv(f).drop_duplicates(["surrogate", "target", "banda"], keep="last")


def espectro_radial(delta):
    """delta: [N, 32, 32, 3] float. Potencia media por raio inteiro (0..22) do espectro centrado, media nos canais."""
    P = np.abs(np.fft.fft2(delta, axes=(1, 2))) ** 2
    P = P.mean(axis=(0, 3))
    f = np.fft.fftfreq(32, d=1 / 32)
    rr = np.rint(np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)).astype(int)
    return np.bincount(rr.ravel(), weights=P.ravel()) / np.bincount(rr.ravel())


def run_espectros(subs, eps_list=(4, 8, 16), n=2000, tag=None):
    """Espectro radial das perturbacoes PGD ja salvas (sem alvo), por substituto e eps, e a fracao de energia em baixa
    frequencia (raio <= 4: LFR4; <= 8: LFR8). So CPU e leitura do Drive. Grava espectros_pert.csv (perfil em colunas
    p0..p22) para a figura e para correlacionar LFR com a ASR."""
    tag = tag or T.asr_tag("cifar10", "test")
    f = T.dfile("results", "espectros_pert.csv")
    old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=["surrogate", "eps"])
    done = set(zip(old.surrogate, old.eps.astype(int)))
    x, _ = T.cifar_test()
    x = x[:n].astype(np.float32) / 255
    rows = []
    for name in subs:
        for e in eps_list:
            p = T.dfile("advs", tag, name, f"eps{e}_untargeted.npz")
            if (name, e) in done or not os.path.exists(p):
                continue
            d = np.load(p)["x"][:n].astype(np.float32) / 255 - x
            prof = espectro_radial(d)
            # energia por raio = potencia media x numero de pontos naquele raio
            f_ = np.fft.fftfreq(32, d=1 / 32)
            cnt = np.bincount(np.rint(np.sqrt(f_[:, None] ** 2 + f_[None, :] ** 2)).astype(int).ravel())
            en = prof * cnt
            rows.append({"surrogate": name, "eps": e, "lfr4": en[:5].sum() / en.sum(), "lfr8": en[:9].sum() / en.sum(),
                         **{f"p{i}": v for i, v in enumerate(prof)}})
    if rows:
        out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if len(old) else pd.DataFrame(rows)
        out.to_csv(f, index=False)
        print(f"espectros: {len(rows)} novos")
    return pd.read_csv(f)


# ----------------------------------------------------------------------------- analise qualitativa
def dados_qualitativos(modelos, perturbacoes, alvos_pred, n_img=6, eps=8, device="cuda", seed=0):
    """Escolhe n_img imagens do teste (classes distintas) que TODOS os modelos acertam e guarda, para a figura:
    - saliencia |grad_x CE| (soma nos canais) de cada modelo em `modelos` [(rotulo, arch, nome)];
    - perturbacao PGD (eps, sem alvo, ja salva) de cada substituto em `perturbacoes` [(rotulo, nome)] e a predicao de
      cada alvo em `alvos_pred` [(rotulo, arch)] sobre ela.
    Grava results/qualitativo.npz + qualitativo.json (rotulos). GPU por poucos minutos."""
    import torch
    x, y = T.cifar_test()
    carregados = [(lab, T.load_model(arch, nome, device, "cifar10")) for lab, arch, nome in modelos]
    pool = np.random.default_rng(seed).permutation(len(x))[:2000]
    ok = np.ones(len(pool), bool)
    for _, m in carregados:
        ok &= T.predict(m, x[pool], device=device) == y[pool]
    escolha, classes = [], set()
    for i in pool[ok]:
        if y[i] not in classes:
            escolha.append(int(i)); classes.add(int(y[i]))
        if len(escolha) == n_img:
            break
    escolha = np.array(escolha)
    xs, ys = x[escolha], y[escolha]
    sal = []
    for _, m in carregados:
        g = T.input_grads(m, T.to_tensor(xs, device), torch.from_numpy(ys).to(device)).view(len(xs), 3, 32, 32)
        sal.append(g.cpu().numpy())
    alvos = [(lab, T.load_model(a, T.target_name(a), device, "cifar10")) for lab, a in alvos_pred]
    pert, pred = [], []
    for lab, nome in perturbacoes:
        p = T.dfile("advs", T.asr_tag("cifar10", "test"), nome, f"eps{eps}_untargeted.npz")
        adv = np.load(p)["x"][escolha]
        pert.append(adv.astype(np.int16) - xs.astype(np.int16))
        pred.append([T.predict(m, adv, device=device) for _, m in alvos])
    np.savez_compressed(T.dfile("results", "qualitativo.npz"), idx=escolha, x=xs, y=ys, grad=np.array(sal),
                        pert=np.array(pert), pred=np.array(pred))
    json.dump({"modelos": [m[0] for m in modelos], "perturbacoes": [p[0] for p in perturbacoes],
               "alvos": [a[0] for a in alvos_pred], "eps": eps}, open(T.dfile("results", "qualitativo.json"), "w"))
    print("imagens escolhidas:", escolha.tolist(), "classes:", ys.tolist())
    return escolha


# ----------------------------------------------------------------------------- relatorios (regras pre-registradas)
def _ols(X, y):
    A = np.column_stack([np.ones(len(y)), *X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return A, beta


def _r2(X, y):
    A, beta = _ols(X, y)
    return 1 - ((y - A @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def _q2(X, y, grupos):
    pred = np.empty_like(y, dtype=float)
    for g in np.unique(grupos):
        te = grupos == g
        A, beta = _ols([v[~te] for v in X], y[~te])
        pred[te] = np.column_stack([np.ones(te.sum()), *[v[te] for v in X]]) @ beta
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def _cnn_mean(asr, subs, eps):
    a = asr[(asr["mode"] == "untargeted") & (asr.eps == eps) & asr.target.isin(T.TARGETS) & asr.surrogate.isin(subs)]
    return a.groupby("surrogate").asr_paper.mean()


def h2_report(asr_f2, mg_f2):
    """Regra H2 (tas_colab, 'Regras do Draft 2'). asr_f2: ASR dos substitutos f2 (sem e com alvo); mg_f2: ms_mean e
    gs_<alvo> dos substitutos f2."""
    rec = lambda r: [n for n in mg_f2.surrogate if T.recipe_of(n) == r]
    st, sam, mu = rec("vit-ST"), rec("vit-SAM"), rec("vit-MU_p0.9")
    if not (st and sam and mu):
        return "H2: SEM DADOS (faltam substitutos ViT)", {}
    ms = mg_f2.set_index("surrogate").ms_mean
    gs = mg_f2.set_index("surrogate")[[f"gs_{t}" for t in T.TARGETS]].mean(axis=1)
    linhas, conta = [], {"a": 0, "a_op": 0, "b": 0, "b_op": 0}
    for e in (4, 8, 16):
        m = _cnn_mean(asr_f2, st + sam + mu, e)
        A = {k: m.reindex(v).dropna() for k, v in (("ST", st), ("SAM", sam), ("MU", mu))}
        ruido = lambda a, b: max(T.H2_RUIDO_MIN, 2 * np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
        d_sam, r_sam = A["SAM"].mean() - A["ST"].mean(), ruido(A["SAM"], A["ST"])
        d_mu, r_mu = A["ST"].mean() - A["MU"].mean(), ruido(A["ST"], A["MU"])
        conta["a"] += d_sam > r_sam; conta["a_op"] += d_sam < -r_sam
        conta["b"] += d_mu > r_mu; conta["b_op"] += d_mu < -r_mu
        linhas.append(f"eps {e:2d}: ASR media nos alvos CNN  ST {A['ST'].mean():5.1f} | SAM {A['SAM'].mean():5.1f} "
                      f"(dif {d_sam:+.1f}, ruido {r_sam:.1f}) | MixUp {A['MU'].mean():5.1f} (ST-MU {d_mu:+.1f}, ruido {r_mu:.1f})")
    ms_ok = ms.reindex(sam).mean() < ms.reindex(st).mean()
    gs_ok = gs.reindex(mu).mean() < gs.reindex(st).mean()
    h2a = ms_ok and conta["a"] >= 2
    h2b = gs_ok and conta["b"] >= 2
    oposto = conta["a_op"] >= 2 or conta["b_op"] >= 2
    v = "APOIADA" if (h2a and h2b) else ("REFUTADA" if (not h2a and not h2b and oposto) else "PARCIAL")
    linhas.insert(0, f"MS medio: ST {ms.reindex(st).mean():.4g} | SAM {ms.reindex(sam).mean():.4g} | MixUp "
                     f"{ms.reindex(mu).mean():.4g}  -> SAM mais suave: {ms_ok}")
    linhas.insert(1, f"GS media (alvos CNN): ST {gs.reindex(st).mean():.4f} | SAM {gs.reindex(sam).mean():.4f} | "
                     f"MixUp {gs.reindex(mu).mean():.4f}  -> MixUp menos alinhado: {gs_ok}")
    linhas.append(f"H2a (SAM): {h2a} | H2b (MixUp): {h2b} | sinal oposto acima do ruido: {oposto}")
    return f"H2: {v}\n" + "\n".join("  " + l for l in linhas), {"H2": v, "H2a": h2a, "H2b": h2b}


def h1_conjunta(asr_all, mg_all, subs):
    """Regressao conjunta (24 CNN + 9 ViT) por alvo CNN e eps, sem alvo: R2_1, R2 com a familia do substituto, Q2
    deixando uma receita de fora. Veredito pela regra da H1 ViT->CNN."""
    rows = []
    a = asr_all[(asr_all["mode"] == "untargeted") & asr_all.surrogate.isin(subs)]
    for (t, e), g in a.groupby(["target", "eps"]):
        if t not in T.TARGETS or f"gs_{t}" not in mg_all.columns:
            continue
        d = g.merge(mg_all[["surrogate", "ms_mean", f"gs_{t}"]], on="surrogate").dropna()
        sm, gs, yv = -np.log(d.ms_mean.values), d[f"gs_{t}"].values, d.asr_paper.values
        fam = d.surrogate.str.startswith("f2-vit").astype(float).values
        grupos = d.surrogate.map(T.recipe_of).values
        r2 = _r2([sm, gs], yv)
        rows.append({"alvo": t, "eps": e, "n": len(d), "R2_1": r2, "R2_familia": _r2([sm, gs, fam], yv),
                     "ganho_familia": _r2([sm, gs, fam], yv) - r2, "Q2": _q2([sm, gs], yv, grupos),
                     "R2_so_suav": _r2([sm], yv), "R2_so_GS": _r2([gs], yv)})
    r = pd.DataFrame(rows)
    if r.empty:
        return "H1 (ViT->CNN, conjunta): SEM DADOS", r
    med, mn = r.R2_1.median(), r.R2_1.min()
    v = "APOIADA" if (med >= 0.75 and mn >= 0.60) else ("REFUTADA" if med < 0.50 else "INCONCLUSIVA")
    txt = (f"H1 ViT->CNN (regressao conjunta, {int(r.n.median())} substitutos): {v} | mediana R2_1 {med:.3f}, minimo "
           f"{mn:.3f} | ganho mediano ao incluir a familia {r.ganho_familia.median():+.3f} | Q2 mediano {r.Q2.median():.3f}")
    return txt, r


def controle_report(asr_tf, subs=None):
    """Regra do controle arquitetura x receita: ResNet-50 (ST) x ResNet-50+tf x ViT+tf, 24 substitutos CNN, ASR
    condicional sem alvo em eps 4. subs: restringe aos substitutos da regra (os 24 CNN); None = todos os do DataFrame."""
    a = asr_tf[(asr_tf["mode"] == "untargeted") & (asr_tf.eps == 4)]
    if subs is not None:
        a = a[a.surrogate.isin(subs)]
    a = a.groupby("target").asr_cond.mean()
    if not {"resnet50", "resnet50_tf", "vit_s4_tf"} <= set(a.index):
        return "Controle: SEM DADOS (falta algum dos tres alvos)", None
    r50, r50tf, vit = a["resnet50"], a["resnet50_tf"], a["vit_s4_tf"]
    lac = abs(r50 - vit)
    v = ("ARQUITETURA domina" if abs(r50tf - r50) < lac / 3 else
         "RECEITA domina" if abs(r50tf - vit) < lac / 3 else "MISTO")
    return (f"Controle (ASR condicional, eps 4, sem alvo): ResNet-50 {r50:.1f}% | ResNet-50+tf {r50tf:.1f}% | ViT+tf "
            f"{vit:.1f}% -> {v}"), v
