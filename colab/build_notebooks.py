"""Gera os notebooks do Colab embutindo src/*.py (fonte unica: a pasta src/).

Uso: python build_notebooks.py   (regrava 00_...ipynb a 04_...ipynb nesta pasta)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def writefile(name):
    body = open(os.path.join(SRC, name), encoding="utf-8").read()
    return code(f"%%writefile /content/tas_src/{name}\n{body}")


def bootstrap(pathmnist=False):
    return [
        md("""
## Configuração (rode sempre, em toda sessão)
`TAS_ROOT` é a pasta no Drive onde ficam checkpoints, exemplos adversariais e resultados.
Para dividir o trabalho entre contas, uma pessoa cria a pasta e a compartilha; as outras usam
"Adicionar atalho ao Drive" e apontam `TAS_ROOT` para o atalho. `QUEM` identifica a pessoa nos
arquivos de trava (`LOCK.json`), para duas sessões não treinarem o mesmo modelo."""),
        code("""
TAS_ROOT = "/content/drive/MyDrive/CIn-DL/adv-transfer"   # pasta compartilhada da equipe
QUEM = "egsj2"                                            # identifica quem treina (LOCK.json)
"""),
        code("""
from google.colab import drive
drive.mount("/content/drive")
import os, sys
os.environ["TAS_ROOT"] = TAS_ROOT
os.makedirs("/content/tas_src", exist_ok=True)
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"""),
        md("Código de apoio (gerado de `colab/src/`; não edite aqui, edite lá e rode `build_notebooks.py`)."),
        writefile("patch_oficial.py"),
        writefile("tas_transformers.py"),
        writefile("tas_colab.py"),
        writefile("paper_cifar10_asr.csv"),
        code("""
# --no-deps: o torchattacks 3.5.1 exige requests~=2.25.1 e rebaixaria requests/urllib3/idna do Colab
# (quebra o google-colab). Tudo de que ele e o pretrainedmodels precisam (torch, scipy, tqdm, numpy) ja vem no Colab.
!pip -q install --no-deps torchattacks==3.5.1 pretrainedmodels "git+https://github.com/facebookresearch/jacobian_regularizer"
!pip -q install six munch timm wandb medmnist
sys.path.insert(0, "/content/tas_src")
import importlib, tas_colab as T
importlib.reload(T)
T.setup_repo()      # clona no commit fixado e aplica as correcoes (falha alto se algo nao casar)
T.setup_cifar()     # CIFAR-10 em /content/data, com cache do .tar.gz no Drive
T.registrar_ambiente()  # versoes de torch/timm/CUDA desta sessao -> results/ambiente.jsonl
""" + ("T.setup_pathmnist() # PathMNIST 28->32 px em /content/data/pathmnist32.npz\n" if pathmnist else "") + """print("GPU:", T.gpu_name(), "| resultados em", T.ROOT)
"""),
    ]


# notebooks que so leem resultados: abrem num ambiente de CPU (os demais pedem GPU)
CPU_NOTEBOOKS = {"07_painel_acompanhamento.ipynb", "08_resumo_final_texto.ipynb", "11_figuras_draft1.ipynb",
                 "12_draft1_notebook_completo.ipynb", "14_draft2_figuras_e_numeros.ipynb", "16_draft3_figuras.ipynb",
                 "17_artifacts_manifest_and_hf_upload.ipynb", "19_draft4_figuras.ipynb", "21_final_figures.ipynb"}


def nb(cells, gpu=True):
    meta = {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"}}
    if gpu:
        meta = {"accelerator": "GPU", **meta}
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}


NOTEBOOKS = {}

# =====================================================================================================
NOTEBOOKS["00_setup_smoke_test_e_orcamento.ipynb"] = [
    md("""
# 00 · Setup, smoke test e orçamento de GPU
Reprodução de **Why Does Little Robustness Help?** (Zhang et al., IEEE S&P 2024), CIFAR-10.

Este notebook **não treina nada de verdade**. Ele:
1. confirma que o `train.py` oficial corrigido roda em todas as receitas (o original nem compila; ver `docs/problems_and_decisions.md`);
2. testa o que o patch acrescentou: agenda de LR, checkpoint e retomada;
3. mede ms por iteração nesta GPU e projeta as GPU-horas de cada modelo.

Use **GPU** (*Ambiente de execução → Alterar tipo → T4 ou melhor*). Leva cerca de 15–25 min."""),
    *bootstrap(),
    md("## 1. Smoke test + medição de tempo (50 iterações por receita, 1 época)"),
    code("""
import json, shutil, subprocess, time
BENCH = "/content/bench"; shutil.rmtree(BENCH, ignore_errors=True)
N_IT = 50
ENV = dict(os.environ, WANDB_MODE="disabled", TAS_NUM_WORKERS=str(max(2, os.cpu_count() or 2)))
def bench(arch, recipe_args, tag, dataset="cifar10", n_train=50000):
    ck = f"{BENCH}/{tag}"
    cmd = ["python", "train.py", "--arch", arch, "--dataset", dataset, *T.COMMON, *recipe_args, "--seed", "0",
           "--epoch", "1", "--max-iters", str(N_IT), "--data-dir", T.DATA, "--save-dir", ck, "--ckpt-dir", ck]
    r = subprocess.run(cmd, cwd=T.CIFAR_TRAIN, env=ENV, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:]); raise RuntimeError(f"{tag} falhou")
    t = json.load(open(f"{ck}/times.json"))["epochs"][0]
    s_it = t["train_s"] / N_IT
    eval_s = t["total_s"] - t["train_s"]
    hours = (s_it * (n_train // 128) + eval_s) * 200 / 3600
    print(f"{tag:16s} {s_it*1000:7.0f} ms/it  -> ~{hours:5.1f} GPU-h para 200 epocas")
    return {"tag": tag, "arch": arch, "ms_per_it": 1000 * s_it, "proj_hours": hours}

rows = []
for rec, args in T.RECIPES.items():
    rows.append(bench(T.SURROGATE_ARCH, args, rec))
for arch in T.TARGETS:
    rows.append(bench(arch, [], "alvo-" + arch))
json.dump({"gpu": T.gpu_name(), "rows": rows}, open(T.dfile("bench", "bench.json"), "w"), indent=1)
"""),
    md("""
A primeira época tem LR = 0, porque o warm-up do código calcula `LR(0) = 0/10`. Isso não afeta a medição.
No AT, o custo do PGD no treino está incluído; a avaliação robusta por época foi desligada (`--no-robust-eval`)."""),
    md("## 2. A agenda de LR funciona? (bug B4: o `scheduler.step()` tinha sido removido)"),
    code("""
ck = f"{BENCH}/lr"
cmd = ["python", "train.py", "--arch", "resnet18", "--dataset", "cifar10", *T.COMMON, "--warm-up-epoch", "1",
       "--seed", "0", "--epoch", "3", "--max-iters", "5", "--data-dir", T.DATA, "--save-dir", ck, "--ckpt-dir", ck]
subprocess.run(cmd, cwd=T.CIFAR_TRAIN, env=ENV, check=True, capture_output=True)
lrs = [round(e["lr"], 4) for e in json.load(open(f"{ck}/times.json"))["epochs"]]
print("LR por epoca:", lrs)
assert lrs == [0.0, 0.1, 0.05], "agenda de LR inesperada"   # --warm-up-epoch 1 sobrescreve o 10 do COMMON
print("OK: warm-up + cosseno")
"""),
    md("## 3. Retomada após queda de sessão"),
    code("""
ck = f"{BENCH}/resume"
base = ["python", "train.py", "--arch", "resnet18", "--dataset", "cifar10", *T.COMMON, "--seed", "0",
        "--max-iters", "5", "--ckpt-every", "1", "--data-dir", T.DATA, "--save-dir", ck, "--ckpt-dir", ck]
subprocess.run(base + ["--epoch", "2"], cwd=T.CIFAR_TRAIN, env=ENV, check=True, capture_output=True)
r = subprocess.run(base + ["--epoch", "3"], cwd=T.CIFAR_TRAIN, env=ENV, check=True, capture_output=True, text=True)
assert "retomando da epoca 2" in r.stdout, r.stdout[-2000:]
assert [e["epoch"] for e in json.load(open(f"{ck}/times.json"))["epochs"]] == [0, 1, 2]
print("OK: retomou na epoca 2 com otimizador, scheduler e RNG restaurados")
"""),
    md("## 4. Orçamento projetado"),
    code("""
import pandas as pd
b = {r["tag"]: r["proj_hours"] for r in rows}
plan = [("01 reproducao minima", r, 1) for r in ["alvo-vgg16", "ST", "SAM", "MU_p0.9"]]
plan += [("02 alvos (restantes)", "alvo-" + a, 1) for a in T.TARGETS if a != "vgg16"]
for tier, runs in T.TIERS.items():
    for rec, seed in runs:
        if not (tier == 1 and seed == 0):          # seed 0 do nivel 1 ja vem do notebook 01
            plan.append((f"03 nivel {tier}", rec, 1))
df = pd.DataFrame(plan, columns=["grupo", "receita", "n"])
df["GPU-h"] = df["receita"].map(b)
print(df.groupby("grupo")["GPU-h"].agg(["count", "sum"]).round(1))
print("\\nTOTAL (GPU-h nesta GPU):", round(df["GPU-h"].sum(), 1), "| por pessoa (3 contas):", round(df["GPU-h"].sum() / 3, 1))
"""),
    md("""
**Como decidir:** o notebook **01** (reprodução mínima) responde sozinho à afirmação central, SAM > ST > MixUp, contra 1 alvo.
Os notebooks 02 e 03 completam a tabela do artigo: 4 alvos, 3 seeds e as demais receitas. Se o total não couber,
feche os níveis 1–2 e registre na reprodução que as receitas restantes têm 1 seed."""),
]

# =====================================================================================================
NOTEBOOKS["01_reproducao_minima_baseline.ipynb"] = [
    md("""
# 01 · Reprodução mínima do baseline (uma sessão)
Objetivo: **ver o resultado central do artigo reproduzido** com o menor custo possível, antes de investir na tabela completa.

- **Alvo (caixa-preta):** VGG16 (o alvo mais rápido de treinar).
- **Substitutos (ResNet-18, seed 0):** ST (treino padrão), SAM e MixUp (p = 0,9).
- **Ataque:** PGD L∞ do código oficial, ε ∈ {4, 8, 16}/255, com e sem alvo, no teste inteiro do CIFAR-10.
- **O que o artigo prevê (Tab. CIFAR-10, coluna VGG16, sem alvo, ε = 4/255):** ST 42,3% · SAM 64,3% · MixUp 15,5%.

**Modos:**
- `"fiel"`: 200 épocas, como no artigo. É o modo que vale para a reprodução. Leva cerca de 5–7 GPU-h numa T4 (estimativa; o notebook 00 mede).
  Se a sessão cair, rode de novo: o treino retoma do último checkpoint.
- `"previa"`: 30 épocas, cerca de 1 GPU-h. Serve só para conferir o pipeline e a **ordem** SAM > ST > MixUp; os números absolutos não são comparáveis.
  Os resultados vão para uma subpasta separada e não se misturam com os do modo fiel.

Os modelos do modo fiel são **reaproveitados** pelos notebooks 02–05 (mesmos nomes de execução)."""),
    *bootstrap(),
    code("""
MODO = "fiel"          # "fiel" (200 epocas, vale para a reproducao) ou "previa" (30 epocas, so pipeline)
EPOCAS, EXTRA = (200, []) if MODO == "fiel" else (30, ["--warm-up-epoch", "3"])
if MODO == "previa":
    T.ROOT = os.path.join(T.ROOT, "previa_e30")   # nao mistura com os resultados fieis
SUBS = ["ST", "SAM", "MU_p0.9"]
runs = [("vgg16", T.target_name("vgg16"))] + [(T.SURROGATE_ARCH, T.run_name(r, 0)) for r in SUBS]
T.queue_status(runs);
"""),
    md("## 1. Treino (alvo primeiro; o SAM, mais caro, por último)"),
    code("""
T.train_run("vgg16", [], T.target_name("vgg16"), T.TARGET_SEED, who=QUEM, epochs=EPOCAS, extra=EXTRA)
for rec in ["ST", "MU_p0.9", "SAM"]:
    T.train_run(T.SURROGATE_ARCH, T.RECIPES[rec], T.run_name(rec, 0), 0, who=QUEM, epochs=EPOCAS, extra=EXTRA)
T.queue_status(runs);
"""),
    md("## 2. Ataques e taxa de sucesso no VGG16"),
    code("""
import pandas as pd
subs = [T.run_name(r, 0) for r in SUBS]
df = T.run_attacks(subs, ["vgg16"], dataset="cifar10", split="test")
cmp = T.compare_with_paper(df[df.surrogate.isin(subs)], "/content/tas_src/paper_cifar10_asr.csv")
tab = cmp.pivot_table(index=["mode", "eps"], columns="recipe", values=["mean", "asr_mean"]).round(1)
tab.columns = [f"{'nosso' if a == 'mean' else 'artigo'} {b}" for a, b in tab.columns]
display(tab)
"""),
    md("""
**Como ler:**
- "artigo" é a média de 3 seeds, com desvio de 0,2 a 2,1 p.p. nessa coluna; aqui temos 1 seed.
- No modo fiel, diferenças de até ~5 p.p. são compatíveis com a variação entre seeds e GPUs.
- **O que precisa se manter é a ordem.**"""),
    code("""
piv = cmp.pivot_table(index=["mode", "eps"], columns="recipe", values="mean")
ordem = (piv["SAM"] > piv["ST"]) & (piv["ST"] > piv["MU_p0.9"])
display(ordem.rename("SAM > ST > MixUp"))
print("Afirmacao central reproduzida em todos os eps/modos:", bool(ordem.all()))
acc = pd.DataFrame([{"substituto": d["name"], "acc_nossa_%": 100 * d["final_test_acc"],
                     "acc_artigo_%": T.PAPER_CLEAN_ACC.get(T.recipe_of(d["name"])), "GPU-h": d["gpu_hours"]}
                    for d in T.done_runs("surrogate") if d["name"] in subs])
print("\\nAcuracia limpa dos substitutos vs apendice do artigo:"); display(acc.round(2))
wb = df[(df.target == "WHITE-BOX") & df.surrogate.isin(subs)].pivot_table(index=["mode", "eps"], columns="surrogate", values="asr_paper")
print("\\nSanidade, ASR no proprio substituto (white-box; deve ficar perto de 100% sem alvo):"); display(wb.round(1))
"""),
    md("## 3. (Opcional, ~10 min) Suavidade e similaridade de gradientes desses 3 substitutos"),
    code("""
mg, _ = T.run_ms_gs(subs, ["vgg16"], dataset="cifar10", split="test", n=500)
display(mg.round(4))
print("Esperado pelo artigo: SAM com MS menor (mais suave) e GS maior que o ST; MixUp com GS menor.")
"""),
]

# =====================================================================================================
NOTEBOOKS["02_treino_alvos.ipynb"] = [
    md("""
# 02 · Treino dos 4 modelos-alvo (caixa-preta)
ResNet-50, VGG16, InceptionV3 e DenseNet121 no CIFAR-10, com treino padrão (ST) e seed 40 (o `forge_attack.py`
oficial carrega `{arch}-seed-40`). O artigo **não publica checkpoints**, então os alvos também são treinados aqui.
O VGG16 já sai pronto do notebook 01 e é pulado.

Retoma sozinho: checkpoint no Drive a cada 5 épocas. Se a sessão cair, rode de novo."""),
    *bootstrap(),
    code("""
ORDEM = ["vgg16", "resnet50", "densenet121", "inceptionv3"]   # do mais rapido ao mais lento
runs = [(a, T.target_name(a)) for a in ORDEM]
T.queue_status(runs);
"""),
    code("""
for arch, name in runs:
    T.train_run(arch, [], name, T.TARGET_SEED, who=QUEM)
T.queue_status(runs);
"""),
]

# =====================================================================================================
NOTEBOOKS["03_treino_substitutos.ipynb"] = [
    md("""
# 03 · Treino dos modelos substitutos (ResNet-18)
Receitas da Tab. CIFAR-10 do artigo, na ordem de prioridade de `tas_colab.TIERS`:
- **nível 1:** ST, SAM e MixUp (p = 0,9), com 3 seeds. A seed 0 já vem do notebook 01;
- **nível 2:** 1 seed de SAM&JR, IR, JR, SAM&IR e AT;
- **nível 3:** as seeds restantes.

Várias contas podem rodar ao mesmo tempo na mesma pasta compartilhada: quem pega um modelo grava `LOCK.json`
e os outros pulam para o próximo. Uma trava sem atualização por 3 h é considerada abandonada."""),
    *bootstrap(),
    code("""
NIVEIS = [1, 2, 3]
fila = [(rec, s) for n in NIVEIS for rec, s in T.TIERS[n]]
T.queue_status([(T.SURROGATE_ARCH, T.run_name(r, s)) for r, s in fila]);
"""),
    code("""
for rec, seed in fila:
    T.train_run(T.SURROGATE_ARCH, T.RECIPES[rec], T.run_name(rec, seed), seed, who=QUEM)
"""),
    md("## Acurácia limpa vs. apêndice do artigo (checagem da calibração de λ, decisão D3)"),
    code("""
import pandas as pd
rows = [{"receita": T.recipe_of(d["name"]), "seed": d["seed"], "acc_nossa": 100 * d["final_test_acc"],
         "acc_artigo": T.PAPER_CLEAN_ACC.get(T.recipe_of(d["name"])), "GPU-h": d["gpu_hours"], "gpu": d["gpu"]}
        for d in T.done_runs("surrogate")]
df = pd.DataFrame(rows).sort_values(["receita", "seed"])
display(df.round(2)); display(df.groupby("receita")[["acc_nossa", "acc_artigo", "GPU-h"]].mean().round(2))
"""),
    md("""
Se IR ou SAM&IR ficarem perto de 94% (o artigo relata cerca de 92,7%), o λ do IR provavelmente está fraco demais.
O artigo e o README usam valores diferentes (0,5 vs 0,1). Ver D3 em `docs/problems_and_decisions.md`."""),
]

# =====================================================================================================
NOTEBOOKS["04_ataques_e_asr.ipynb"] = [
    md("""
# 04 · Exemplos adversariais (PGD) e taxa de sucesso (ASR) nos 4 alvos
Protocolo do `new_attack.sh` oficial: PGD L∞ com 20 passos de 2/255 (D4), sem início aleatório, sobre o **teste inteiro**
(10 mil imagens), com e sem alvo (o alvo é `y+1 mod 10`), ε ∈ {4, 8, 16}/255. É incremental: pode parar e retomar.

Duas ASRs são reportadas:
- `asr_paper`: definição do código oficial (sobre todo o teste);
- `asr_cond`: só nas imagens que o alvo acerta sem ataque;
- `asr_def3`: Def. 3 do artigo (substituto e alvo acertam o limpo e os dois erram o adversarial)."""),
    *bootstrap(),
    code("""
import pandas as pd
T.require_targets("cifar10")
subs = [d["name"] for d in T.done_runs("surrogate", "cifar10")]
print(len(subs), "substitutos prontos:", subs)
df = T.run_attacks(subs, T.TARGETS, dataset="cifar10", split="test")
"""),
    md("## Comparação com a Tabela CIFAR-10 do artigo"),
    code("""
cmp = T.compare_with_paper(df, "/content/tas_src/paper_cifar10_asr.csv")
pd.set_option("display.max_rows", 200)
display(cmp.round(1).pivot_table(index=["mode", "eps", "recipe"], columns="target", values=["mean", "asr_mean", "delta"]).round(1))
"""),
    md("""
### Critérios de sucesso (fixados **antes** de ver os resultados)
- **C1 (ordenação):** para cada (modo, ε, alvo), a correlação de Spearman entre a ordem das receitas nossa e a do artigo é ≥ 0,8.
- **C2 (magnitude):** em ε = 4/255, sem alvo, |Δ| ≤ 5 p.p. para ST, SAM e MixUp (valores com 3 seeds).
- **C3 (afirmações qualitativas):** SAM > ST > MixUp em todos os alvos e ε; SAM&JR ≥ SAM.

Um C1/C3 que falha com C2 dentro da margem vira achado a reportar, não motivo para ajustar hiperparâmetros depois de ver o resultado."""),
    code("""
from scipy.stats import spearmanr
c1 = [{"mode": m, "eps": e, "target": t, "n": len(g), "spearman": spearmanr(g["mean"], g["asr_mean"]).correlation}
      for (m, e, t), g in cmp.dropna(subset=["asr_mean"]).groupby(["mode", "eps", "target"]) if len(g) >= 3]
c1 = pd.DataFrame(c1); display(c1.round(2)); print("C1 ok:", bool((c1.spearman >= 0.8).all()) if len(c1) else "sem dados")
c2 = cmp[(cmp["mode"] == "untargeted") & (cmp.eps == 4) & cmp.recipe.isin(["ST", "SAM", "MU_p0.9"])]
display(c2[["recipe", "target", "mean", "std", "count", "asr_mean", "asr_std", "delta"]].round(1))
print("C2 ok:", bool((c2.delta.abs() <= 5).all()) if len(c2) else "sem dados")
piv = cmp.pivot_table(index=["mode", "eps", "target"], columns="recipe", values="mean")
if {"ST", "SAM", "MU_p0.9"} <= set(piv.columns):
    print("C3a SAM > ST > MU:", bool(((piv.SAM > piv.ST) & (piv.ST > piv["MU_p0.9"])).all()))
if {"SAM", "SAM_JR"} <= set(piv.columns):
    print("C3b SAM_JR >= SAM:", bool((piv.SAM_JR >= piv.SAM).all()))
"""),
]

# =====================================================================================================
NOTEBOOKS["05_suavidade_similaridade_regressao.ipynb"] = [
    md("""
# 05 · Suavidade (MS), similaridade de gradientes (GS) e regressão ASR ~ MS + GS
- **MS:** autovalor dominante da Hessiana da CE em relação à entrada, por amostra, com média em N imagens do **teste**, como no notebook oficial de suavidade (D14). Menor = mais suave.
- **GS:** cosseno entre os gradientes de entrada do substituto e do alvo, nas mesmas imagens.

Compara com a Tab. VI do artigo: r(Acc), r(FP), r(MS), r(GS), R²₁ (MS + GS, entre 0,77 e 0,92 no CIFAR-10) e R²₂ (os 4 fatores).
Sinal: no artigo, *r(MS, ASR)* é positivo, embora o MS cru cresça para modelos menos suaves; a transformação não é dita
(decisão D6). Usamos `-log(MS)` e reportamos também Spearman."""),
    *bootstrap(),
    code("""
import numpy as np, pandas as pd
T.require_targets("cifar10")
subs = [d["name"] for d in T.done_runs("surrogate", "cifar10")]
mg, (xs, ys) = T.run_ms_gs(subs, T.TARGETS, dataset="cifar10", split="test", n=1000)
display(mg.round(4))
"""),
    md("### Checagem: nossa iteração de potência vs. o Lanczos oficial (`hessian.py`, batch 1)"),
    code("""
ours, theirs = T.lanczos_check(T.load_model(T.SURROGATE_ARCH, subs[0]), xs, ys, n=5)
print("potencia:", ours.round(4)); print("lanczos :", theirs.round(4))
print("erro relativo max:", float(np.max(np.abs(ours - theirs) / (theirs + 1e-12))))
"""),
    code("""
asr = pd.read_csv(T.asr_file("cifar10", "test"))
res = T.regression(asr, mg, paper_stats=T.PAPER_STATS)
display(res.round(3))
if len(res) and res.n_subst.min() < 15:
    print("ATENCAO: com poucos substitutos o R2 fica inflado e instavel; use o R2 ajustado (D10).")
"""),
]

# =====================================================================================================
NOTEBOOKS["06_extensao_pathmnist.ipynb"] = [
    md("""
# 06 · Extensão médica: o mesmo protocolo no PathMNIST
**PathMNIST** (MedMNIST v2, *Scientific Data* 2023, CC BY 4.0) traz patches de histologia colorretal em 9 classes:
- 89.996 imagens de treino e 10.004 de validação, do mesmo centro;
- **7.180 de teste, de outro centro clínico.**

Usamos a versão 28×28 reamostrada para 32×32. Assim **as arquiteturas, receitas e o código oficial são exatamente os do CIFAR-10**,
e só o domínio muda. No benchmark do MedMNIST v2, a ResNet-18 tem praticamente a mesma acurácia a 28 e a 224 px (0,907 vs 0,909),
então a baixa resolução não sacrifica desempenho.

Hipóteses motivadas pela literatura médica (PubMed):
- **Bortsova et al., MedIA 2021:** fatores do substituto mudam a transferibilidade em imagens médicas. Testamos se o trade-off suavidade × similaridade explica isso.
- **Ghaffari Laleh et al., Nat. Commun. 2022:** ViTs seriam muito mais robustos em patologia, mas sem ataque por transferência. Fica para a extensão ViT.
- **Domínio:** a ordem SAM > ST > MixUp se mantém fora de imagens naturais? E no teste de outro centro (*domain shift*)?

O custo por época é cerca de 1,8× o do CIFAR (90 mil vs 50 mil imagens de treino)."""),
    *bootstrap(pathmnist=True),
    code("""
DS = "pathmnist"
ALVOS = ["vgg16", "resnet50", "densenet121", "inceptionv3"]     # corte para ["vgg16"] se o orcamento apertar
RECEITAS = ["ST", "SAM", "MU_p0.9", "SAM_JR", "AT_l2_0.03"]
SEEDS = [0]                                                      # acrescente 1, 2 se sobrar orcamento
runs = [(a, T.target_name(a, DS)) for a in ALVOS] + [(T.SURROGATE_ARCH, T.run_name(r, s, DS)) for s in SEEDS for r in RECEITAS]
T.queue_status(runs);
"""),
    md("## 1. Treino (alvos e substitutos; retoma sozinho)"),
    code("""
for arch in ALVOS:
    T.train_run(arch, [], T.target_name(arch, DS), T.TARGET_SEED, who=QUEM, dataset=DS)
for s in SEEDS:
    for rec in RECEITAS:
        T.train_run(T.SURROGATE_ARCH, T.RECIPES[rec], T.run_name(rec, s, DS), s, who=QUEM, dataset=DS)
"""),
    code("""
import pandas as pd
acc = pd.DataFrame([{"modelo": d["name"], "acc_teste_outro_centro": 100 * d["final_test_acc"], "GPU-h": d["gpu_hours"]}
                    for d in T.done_runs("all", DS)])
display(acc.round(2))
print("Referencia (MedMNIST v2, ResNet-18 28px, protocolo deles: Adam 100 epocas): ACC teste 90,7%")
"""),
    md("## 2. Ataques: teste de outro centro (`test`) e mesmo centro (`val`)"),
    code("""
subs = [d["name"] for d in T.done_runs("surrogate", DS)]
T.require_targets(DS, ALVOS)
df_test = T.run_attacks(subs, ALVOS, dataset=DS, split="test")
df_val = T.run_attacks(subs, ALVOS, dataset=DS, split="val")
"""),
    code("""
def resumo(df, nome):
    d = df[(df.target != "WHITE-BOX") & (df["mode"] == "untargeted")]
    return d.groupby(["eps", "recipe"]).asr_paper.mean().rename(nome)
partes = [resumo(df_test, "PathMNIST teste (outro centro)"), resumo(df_val, "PathMNIST val (mesmo centro)")]
f_cifar = T.asr_file("cifar10", "test")
if os.path.exists(f_cifar):
    c = pd.read_csv(f_cifar); c["recipe"] = c.surrogate.map(T.recipe_of)
    partes.insert(0, resumo(c[c.target.isin(ALVOS)], "CIFAR-10"))
comp = pd.concat(partes, axis=1).round(1)
display(comp)
for col in comp.columns:
    p = comp[col].unstack("recipe")
    if {"SAM", "ST", "MU_p0.9"} <= set(p.columns):
        print(f"{col}: SAM > ST > MixUp em todos os eps ->", bool(((p.SAM > p.ST) & (p.ST > p["MU_p0.9"])).all()))
"""),
    md("## 3. Suavidade, similaridade e regressão no domínio médico"),
    code("""
mg, _ = T.run_ms_gs(subs, ALVOS, dataset=DS, split="test", n=1000)
display(mg.round(4))
res = T.regression(df_test, mg, dataset=DS)
display(res.round(3))
print("Com poucos substitutos (1 seed x 5 receitas) a regressao e so exploratoria; veja R2_aj.")
"""),
]


# =====================================================================================================
NOTEBOOKS["REPRODUCAO_TUDO_EM_UM.ipynb"] = [
    md("""
# Reprodução completa em um notebook só
Reprodução de **Why Does Little Robustness Help?** (Zhang et al., IEEE S&P 2024), com extensão opcional no PathMNIST.

**Como usar:**
1. Escolha *Ambiente de execução → Alterar tipo → GPU*.
2. Ajuste `QUEM` e as `ETAPAS` abaixo.
3. Rode *Executar tudo*.

**Se a sessão cair,** rode *Executar tudo* de novo. Cada treino retoma do último checkpoint no Drive, e cada ataque ou métrica
já calculado é pulado. Não há trabalho perdido além de, no máximo, 5 épocas.

**Ordem:** checagens rápidas → reprodução mínima (VGG16 + ST/SAM/MixUp) → resultado parcial → demais alvos e
substitutos → tabela completa vs. artigo → suavidade/similaridade → PathMNIST (opcional).

O tempo de GPU é o mesmo dos notebooks separados (00–06); este só junta tudo. Para dividir entre contas, cada pessoa roda
este mesmo notebook apontando para a pasta compartilhada: as travas (`LOCK.json`) evitam treino duplicado."""),
    *bootstrap(),
    md("## 0. Painel: o que já está pronto no Drive (rode a qualquer momento)"),
    code("""
T.painel();
"""),
    code("""
ETAPAS = {
    "checagens": True,          # ~2 min: agenda de LR e retomada do checkpoint (bugs B1-B8 corrigidos)
    "minima": True,             # VGG16 + ST/SAM/MixUp seed 0 -> ja mostra o resultado central (~5-7 GPU-h numa T4)
    "alvos_restantes": True,    # ResNet-50, DenseNet121, InceptionV3
    "substitutos": [1, 2],      # niveis de T.TIERS a treinar ([] para pular); volte a [1, 2, 3] para o nivel 3
    "ataques_cifar": True,      # PGD + ASR nos alvos prontos, comparacao com o artigo
    "metricas_cifar": True,     # suavidade, similaridade, regressao
    "ablacao_passo": True,      # ~2 min: passo do PGD fixo em 2/255 vs eps/4 em eps=4 e 16 (ambiguidade D4)
    "pathmnist": False,         # extensao medica (ligue quando o CIFAR estiver encaminhado)
}
EPOCAS = 200                    # 200 = fiel ao artigo; nao mude entre retomadas
"""),
    md("## 1. Checagens rápidas do código corrigido"),
    code("""
import json, shutil, subprocess
import numpy as np, pandas as pd
ENV = dict(os.environ, WANDB_MODE="disabled", TAS_NUM_WORKERS=str(max(2, os.cpu_count() or 2)))
if ETAPAS["checagens"]:
    ck = "/content/bench/lr"; shutil.rmtree(ck, ignore_errors=True)
    base = ["python", "train.py", "--arch", "resnet18", "--dataset", "cifar10", *T.COMMON, "--warm-up-epoch", "1",
            "--seed", "0", "--max-iters", "5", "--ckpt-every", "1", "--data-dir", T.DATA, "--save-dir", ck, "--ckpt-dir", ck]
    subprocess.run(base + ["--epoch", "2"], cwd=T.CIFAR_TRAIN, env=ENV, check=True, capture_output=True)
    r = subprocess.run(base + ["--epoch", "3"], cwd=T.CIFAR_TRAIN, env=ENV, check=True, capture_output=True, text=True)
    assert "retomando da epoca 2" in r.stdout, r.stdout[-2000:]
    shutil.rmtree(ck); subprocess.run(base + ["--epoch", "3"], cwd=T.CIFAR_TRAIN, env=ENV, check=True, capture_output=True)
    lrs = [round(e["lr"], 4) for e in json.load(open(f"{ck}/times.json"))["epochs"]]
    assert lrs == [0.0, 0.1, 0.05], lrs
    print("OK: treino roda, agenda de LR", lrs, "e retomada funcionam")
"""),
    md("## 2. Reprodução mínima: VGG16 (alvo) + substitutos ST, SAM e MixUp (seed 0)"),
    code("""
MIN_SUBS = [T.run_name(r, 0) for r in ["ST", "MU_p0.9", "SAM"]]
if ETAPAS["minima"]:
    T.train_run("vgg16", [], T.target_name("vgg16"), T.TARGET_SEED, who=QUEM, epochs=EPOCAS)
    for rec in ["ST", "MU_p0.9", "SAM"]:
        T.train_run(T.SURROGATE_ARCH, T.RECIPES[rec], T.run_name(rec, 0), 0, who=QUEM, epochs=EPOCAS)
    df = T.run_attacks(MIN_SUBS, ["vgg16"], dataset="cifar10", split="test")
    cmp = T.compare_with_paper(df[df.surrogate.isin(MIN_SUBS) & (df.target == "vgg16")], "/content/tas_src/paper_cifar10_asr.csv")
    tab = cmp.pivot_table(index=["mode", "eps"], columns="recipe", values=["mean", "asr_mean"]).round(1)
    tab.columns = [f"{'nosso' if a == 'mean' else 'artigo'} {b}" for a, b in tab.columns]
    display(tab)
    piv = cmp.pivot_table(index=["mode", "eps"], columns="recipe", values="mean")
    print("Afirmacao central (SAM > ST > MixUp) no VGG16:", bool(((piv.SAM > piv.ST) & (piv.ST > piv["MU_p0.9"])).all()))
    acc = pd.DataFrame([{"substituto": d["name"], "acc_nossa_%": 100 * d["final_test_acc"],
                         "acc_artigo_%": T.PAPER_CLEAN_ACC.get(T.recipe_of(d["name"])), "GPU-h": d["gpu_hours"]}
                        for d in T.done_runs("surrogate") if d["name"] in MIN_SUBS])
    print("\\nAcuracia limpa dos substitutos vs apendice do artigo:"); display(acc.round(2))
"""),
    md("""
Artigo: 3 seeds; aqui, 1 seed. No modo fiel, diferenças de até ~5 p.p. são compatíveis com a variação entre seeds e GPUs.
O que precisa se manter é a **ordem** entre as receitas."""),
    md("""
## 2b. Ablação do passo do PGD (decisão D4)
O `new_attack.sh` oficial só tem o comando de ε = 8 (20 passos de 2/255). Comparamos o **passo ε/4** com o **passo fixo de 2/255**
em ε = 4 e 16; em ε = 8 as duas regras coincidem. Resultado (01/10/2026): 2/255 ficou mais perto do artigo
(erro médio 2,26 contra 3,55 p.p.). A 1ª rodada completa (03/10/2026) usou ε/4 e fica relatada como está; o padrão agora é 2/255
(`T.PGD_STEP = 2`), e a etapa 4 compara as duas regras na tabela completa."""),
    code("""
if ETAPAS["ablacao_passo"] and ETAPAS["minima"]:
    base = T.compare_with_paper(T.run_attacks(MIN_SUBS, ["vgg16"], eps_list=(4, 16), step="eps/4").query("target == 'vgg16'"),
                                "/content/tas_src/paper_cifar10_asr.csv")
    alt = T.compare_with_paper(T.run_attacks(MIN_SUBS, ["vgg16"], eps_list=(4, 16), step=2)
                               .query("target == 'vgg16'"), "/content/tas_src/paper_cifar10_asr.csv")
    m = base.merge(alt[["mode", "recipe", "eps", "mean"]], on=["mode", "recipe", "eps"], suffixes=("_eps4", "_passo2"))
    m = m.rename(columns={"mean_eps4": "passo eps/4", "mean_passo2": "passo 2/255", "asr_mean": "artigo"})
    display(m[["mode", "eps", "recipe", "passo eps/4", "passo 2/255", "artigo"]].sort_values(["mode", "eps", "recipe"]).round(1))
    for col in ["passo eps/4", "passo 2/255"]:
        print(f"{col}: erro absoluto medio vs artigo = {(m[col] - m['artigo']).abs().mean():.2f} p.p.")
"""),
    md("## 3. Demais alvos e substitutos"),
    code("""
if ETAPAS["alvos_restantes"]:
    for arch in ["resnet50", "densenet121", "inceptionv3"]:
        T.train_run(arch, [], T.target_name(arch), T.TARGET_SEED, who=QUEM, epochs=EPOCAS)
for nivel in ETAPAS["substitutos"]:
    for rec, seed in T.TIERS[nivel]:
        T.train_run(T.SURROGATE_ARCH, T.RECIPES[rec], T.run_name(rec, seed), seed, who=QUEM, epochs=EPOCAS)
T.queue_status([(a, T.target_name(a)) for a in T.TARGETS] +
               [(T.SURROGATE_ARCH, T.run_name(r, s)) for n in T.TIERS for r, s in T.TIERS[n]]);
"""),
    md("## 4. Tabela completa vs. artigo (critérios C1–C3 fixados antes)"),
    code("""
from scipy.stats import spearmanr
alvos_ok = [a for a in T.TARGETS if a in {d["arch"] for d in T.done_runs("target")}]
subs = [d["name"] for d in T.done_runs("surrogate")]
if ETAPAS["ataques_cifar"] and alvos_ok and subs:
    print("alvos prontos:", alvos_ok, "| substitutos prontos:", len(subs))
    df = T.run_attacks(subs, alvos_ok, dataset="cifar10", split="test")
    cmp = T.compare_with_paper(df[df.target.isin(alvos_ok)], "/content/tas_src/paper_cifar10_asr.csv")
    pd.set_option("display.max_rows", 200)
    display(cmp.round(1).pivot_table(index=["mode", "eps", "recipe"], columns="target", values=["mean", "asr_mean", "delta"]).round(1))
    c1 = pd.DataFrame([{"mode": m, "eps": e, "target": t, "spearman": spearmanr(g["mean"], g["asr_mean"]).correlation}
                       for (m, e, t), g in cmp.dropna(subset=["asr_mean"]).groupby(["mode", "eps", "target"]) if len(g) >= 3])
    if len(c1): print("C1 (ordem das receitas, Spearman >= 0.8):", bool((c1.spearman >= 0.8).all()))
    c2 = cmp[(cmp["mode"] == "untargeted") & (cmp.eps == 4) & cmp.recipe.isin(["ST", "SAM", "MU_p0.9"])]
    if len(c2): print("C2 (|delta| <= 5 p.p., eps 4, sem alvo):", bool((c2.delta.abs() <= 5).all()))
    piv = cmp.pivot_table(index=["mode", "eps", "target"], columns="recipe", values="mean")
    if {"ST", "SAM", "MU_p0.9"} <= set(piv.columns):
        print("C3a SAM > ST > MU:", bool(((piv.SAM > piv.ST) & (piv.ST > piv["MU_p0.9"])).all()))
    if {"SAM", "SAM_JR"} <= set(piv.columns):
        print("C3b SAM_JR >= SAM:", bool((piv.SAM_JR >= piv.SAM).all()))
    if len(c1) and (c1.spearman < 0.8).any():
        print("\\nC1, combinacoes abaixo de 0.8:"); display(c1[c1.spearman < 0.8].round(2))
    if len(c2) and (c2.delta.abs() > 5).any():
        print("\\nC2, casos com |delta| > 5 p.p.:"); display(c2[c2.delta.abs() > 5][["recipe", "target", "mean", "asr_mean", "delta"]].round(1))
    # D4: mesma tabela com o passo antigo (eps/4, 1a rodada), se existir, para comparar as duas regras
    f_old = T.asr_file("cifar10", "test", step="eps/4")
    if T.PGD_STEP != "eps/4" and os.path.exists(f_old):
        old = pd.read_csv(f_old).drop_duplicates(subset=["surrogate", "eps", "mode", "target"], keep="last")
        old = old[old.surrogate.isin(subs) & old.target.isin(alvos_ok)].assign(recipe=lambda d: d.surrogate.map(T.recipe_of))
        # mesmos substitutos nas duas regras (a 1a rodada so tem os 14 dos niveis 1-2)
        cmp_same = T.compare_with_paper(df[df.target.isin(alvos_ok) & df.surrogate.isin(old.surrogate.unique())], "/content/tas_src/paper_cifar10_asr.csv")
        both = cmp_same.merge(T.compare_with_paper(old, "/content/tas_src/paper_cifar10_asr.csv")[["mode", "recipe", "eps", "target", "mean"]],
                         on=["mode", "recipe", "eps", "target"], suffixes=("", "_eps4")).dropna(subset=["asr_mean"])
        print("\\nD4, erro absoluto medio vs artigo por alvo (passo 2/255 vs passo eps/4):")
        display(pd.DataFrame({"passo 2/255": (both["mean"] - both.asr_mean).abs().groupby(both.target).mean(),
                              "passo eps/4": (both.mean_eps4 - both.asr_mean).abs().groupby(both.target).mean()}).round(2))
        print(f"geral: 2/255 = {(both['mean'] - both.asr_mean).abs().mean():.2f} p.p. | eps/4 = {(both.mean_eps4 - both.asr_mean).abs().mean():.2f} p.p.")
    if "asr_def3" in df.columns:
        print("\\nASR pela Def. 3 do artigo (media dos alvos; substituto e alvo acertam o limpo):")
        display(df[df.target.isin(alvos_ok)].pivot_table(index=["mode", "eps"], columns="recipe", values="asr_def3").round(1))
"""),
    md("""
## 5. Suavidade, similaridade e regressão (Tab. VI do artigo)
MS e GS em 1000 imagens fixas do **teste**, como no notebook oficial de suavidade (D14; no treino o MS degenera). A Tab. VI correlaciona a ASR com 4 fatores do
substituto: acurácia limpa (Acc), *fooling probability* (FP = ASR white-box), suavidade (MS) e similaridade (GS).
R²₁ usa MS + GS; R²₂ usa os 4. Com 14–24 substitutos o R² fica inflado: olhe o R² ajustado (D10)."""),
    code("""
if ETAPAS["metricas_cifar"] and alvos_ok and subs:
    mg, (xs, ys) = T.run_ms_gs(subs, alvos_ok, dataset="cifar10", split="test", n=1000)
    ours, theirs = T.lanczos_check(T.load_model(T.SURROGATE_ARCH, subs[0]), xs, ys, n=3)
    print("checagem Hessiana (potencia vs Lanczos oficial):", ours.round(4), theirs.round(4))
    print("\\nMS e GS por receita (media das seeds):")
    display(mg.assign(recipe=mg.surrogate.map(T.recipe_of)).drop(columns=["surrogate"]).groupby("recipe").mean().round(4))
    asr = pd.read_csv(T.asr_file("cifar10", "test"))
    res = T.regression(asr, mg, paper_stats=T.PAPER_STATS)
    pd.set_option("display.max_columns", 30)
    print("\\nTab. VI (asr_paper, sem alvo):"); display(res.round(3))
    if "asr_def3" in asr.columns:
        r3 = T.regression(asr, mg, metric="asr_def3")
        print("Mesma regressao com a ASR da Def. 3:"); display(r3[["alvo", "eps", "r(smooth)", "r(GS)", "R2_1", "R2_1aj"]].round(3))
"""),
    md("## 6. Extensão médica: PathMNIST (ligue `ETAPAS['pathmnist']`)"),
    code("""
if ETAPAS["pathmnist"]:
    T.setup_pathmnist()   # baixa/converte so quando a etapa esta ligada (cache no Drive)
    DS, ALVOS_P = "pathmnist", ["vgg16", "resnet50", "densenet121", "inceptionv3"]
    for arch in ALVOS_P:
        T.train_run(arch, [], T.target_name(arch, DS), T.TARGET_SEED, who=QUEM, dataset=DS, epochs=EPOCAS)
    for rec in ["ST", "SAM", "MU_p0.9", "SAM_JR", "AT_l2_0.03"]:
        T.train_run(T.SURROGATE_ARCH, T.RECIPES[rec], T.run_name(rec, 0, DS), 0, who=QUEM, dataset=DS, epochs=EPOCAS)
    subs_p = [d["name"] for d in T.done_runs("surrogate", DS)]
    for split in ["test", "val"]:   # test = outro centro clinico; val = mesmo centro
        d = T.run_attacks(subs_p, ALVOS_P, dataset=DS, split=split)
        d = d[(d.target != "WHITE-BOX") & (d["mode"] == "untargeted")]
        print(f"PathMNIST/{split}: ASR media por receita"); display(d.pivot_table(index="eps", columns="recipe", values="asr_paper").round(1))
    mg_p, _ = T.run_ms_gs(subs_p, ALVOS_P, dataset=DS, split="test")
    display(T.regression(pd.read_csv(T.asr_file("pathmnist", "test")), mg_p, dataset=DS).round(3))
"""),
]


# =====================================================================================================
NOTEBOOKS["07_painel_acompanhamento.ipynb"] = [
    md("""
# 07 · Painel de acompanhamento (não precisa de GPU)
Abra numa **outra aba do Colab, com ambiente de CPU**, enquanto o treino roda na aba com GPU.
Ele só lê os arquivos do Drive: progresso de cada treino (época, acurácia, tempo restante),
acurácia limpa vs. apêndice do artigo e os resultados de ataque já gerados. Rode as células de novo para atualizar."""),
    code("""
TAS_ROOT = "/content/drive/MyDrive/CIn-DL/adv-transfer"
from google.colab import drive
drive.mount("/content/drive")
import os, sys
os.environ["TAS_ROOT"] = TAS_ROOT
os.makedirs("/content/tas_src", exist_ok=True)
"""),
    writefile("tas_colab.py"),
    writefile("paper_cifar10_asr.csv"),
    code("""
sys.path.insert(0, "/content/tas_src")
import importlib, pandas as pd, tas_colab as T
importlib.reload(T)
p = T.painel()
"""),
    md("## Curva de uma execução (últimas épocas)"),
    code("""
EXECUCAO = "target-vgg16-s40"     # troque pelo nome de outra execucao do painel
m = pd.read_csv(os.path.join(T.ROOT, "runs", EXECUCAO, "metrics.csv"))
display(m.tail(15).round(4))
print(f"epocas registradas: {len(m)} | GPU-h ate agora: {m.total_s.sum() / 3600:.2f} | melhor acc teste: {m.test_acc.max():.4f}")
"""),
    md("## Taxa de sucesso já calculada vs. artigo (CIFAR-10)"),
    code("""
f = T.asr_file("cifar10", "test")
if os.path.exists(f):
    df = pd.read_csv(f).drop_duplicates(subset=["surrogate", "eps", "mode", "target"], keep="last")
    df["recipe"] = df.surrogate.map(T.recipe_of)
    cmp = T.compare_with_paper(df, "/content/tas_src/paper_cifar10_asr.csv")
    display(cmp.pivot_table(index=["mode", "eps", "recipe"], columns="target", values=["mean", "asr_mean"]).round(1))
else:
    print("ainda nao ha ataques calculados")
"""),
]


# =====================================================================================================
NOTEBOOKS["08_resumo_final_texto.ipynb"] = [
    md("""
# 08 · Resumo final em texto (CPU, não precisa de GPU)
Lê só os CSV/JSON do Drive e imprime **tudo em texto puro**, para copiar e colar sem perder nada:
integridade dos arquivos, critérios C1–C3, comparação com o artigo, Def. 3, suavidade/similaridade e Tab. VI.

**Como usar:** *Ambiente de execução → Alterar tipo → **CPU*** e depois *Executar tudo*. Leva ~1–2 min.
Copie a saída de **todas** as células (do "INTEGRIDADE" até o fim)."""),
    code("""
TAS_ROOT = "/content/drive/MyDrive/CIn-DL/adv-transfer"
from google.colab import drive
drive.mount("/content/drive")
import os, sys
os.environ["TAS_ROOT"] = TAS_ROOT
os.makedirs("/content/tas_src", exist_ok=True)
"""),
    writefile("tas_colab.py"),
    writefile("paper_cifar10_asr.csv"),
    code("""
sys.path.insert(0, "/content/tas_src")
import importlib, numpy as np, pandas as pd, tas_colab as T
from scipy.stats import spearmanr
importlib.reload(T)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 500)
R, P, KEY = os.path.join(T.ROOT, "results"), "/content/tas_src/paper_cifar10_asr.csv", ["surrogate", "eps", "mode", "target"]

print("===== INTEGRIDADE =====")
runs = T.done_runs("surrogate")
print("substitutos concluidos:", len(runs), "| alvos concluidos:", len(T.done_runs("target")))
for d in runs:
    ref = T.PAPER_CLEAN_ACC.get(T.recipe_of(d["name"]))
    print(f"  {d['name']:16s} acc {100 * d['final_test_acc']:.2f}  artigo {ref:.2f}  dif {100 * d['final_test_acc'] - ref:+.2f}  GPU-h {d['gpu_hours']:.2f}")

def carrega(nome):
    d = pd.read_csv(os.path.join(R, nome))
    n_def3 = int(d["asr_def3"].notna().sum()) if "asr_def3" in d else 0
    print(f"{nome}: {len(d)} linhas | duplicatas {int(d.duplicated(KEY).sum())} | substitutos {d.surrogate.nunique()} | "
          f"linhas por substituto {sorted(set(d.groupby('surrogate').size()))} (esperado 30) | asr_def3 preenchida {n_def3}")
    d = d.drop_duplicates(KEY, keep="last").copy(); d["recipe"] = d.surrogate.map(T.recipe_of); return d

asr = {"eps/4": carrega("asr_cifar10_test.csv"), "2/255": carrega("asr_cifar10_test_passo2.csv")}
for f in ["ms_cifar10_test.csv", "gs_cifar10_test.csv"]:
    d = pd.read_csv(os.path.join(R, f)); print(f"{f}: {len(d)} linhas")
"""),
    code("""
def criterios(d, rotulo):
    cmp = T.compare_with_paper(d[d.target.isin(T.TARGETS)], P).dropna(subset=["asr_mean"])
    c1 = cmp.groupby(["mode", "eps", "target"]).apply(lambda g: spearmanr(g["mean"], g["asr_mean"]).correlation)
    c2 = cmp[(cmp["mode"] == "untargeted") & (cmp.eps == 4) & cmp.recipe.isin(["ST", "SAM", "MU_p0.9"])]
    piv = cmp.pivot_table(index=["mode", "eps", "target"], columns="recipe", values="mean")
    print(f"===== {rotulo} =====")
    print("C1 (Spearman >= 0.8):", int((c1 >= 0.8).sum()), "de", len(c1), "| abaixo:", c1[c1 < 0.8].round(2).to_dict())
    print("C2 casos com |delta| > 5:", c2[c2.delta.abs() > 5][["recipe", "target", "delta"]].round(1).values.tolist())
    print("C3a SAM>ST>MU:", bool(((piv.SAM > piv.ST) & (piv.ST > piv["MU_p0.9"])).all()), "| C3b SAM_JR>=SAM:", bool((piv.SAM_JR >= piv.SAM).all()))
    print("erro medio |delta| por alvo:", cmp.delta.abs().groupby(cmp.target).mean().round(2).to_dict(), "| geral:", round(cmp.delta.abs().mean(), 2))
    print("erro medio |delta| por receita:", cmp.delta.abs().groupby(cmp.recipe).mean().round(2).to_dict())
    return cmp

cmp = criterios(asr["2/255"], "PASSO 2/255, TODOS OS SUBSTITUTOS (resultado principal)")
print()
subs14 = set(asr["eps/4"].surrogate)
criterios(asr["eps/4"], "PASSO eps/4 (1a rodada, 14 substitutos)")
print()
criterios(asr["2/255"][asr["2/255"].surrogate.isin(subs14)], "PASSO 2/255, MESMOS 14 SUBSTITUTOS (comparacao justa com eps/4)")
"""),
    code("""
print("===== NOSSO (media +- desvio entre seeds) vs ARTIGO, passo 2/255 =====")
t = cmp.assign(nosso=cmp["mean"].round(1).astype(str) + " +- " + cmp["std"].round(1).astype(str),
               artigo=cmp.asr_mean.round(1).astype(str) + " +- " + cmp.asr_std.round(1).astype(str),
               delta=cmp.delta.round(1))
for modo in ["untargeted", "targeted"]:
    print(f"--- {modo} ---")
    print(t[t["mode"] == modo].pivot_table(index=["eps", "recipe"], columns="target", values="delta").round(1).to_string())
print()
print("tabela detalhada (nosso | artigo):")
print(t[["mode", "eps", "recipe", "target", "count", "nosso", "artigo", "delta"]].sort_values(["mode", "eps", "recipe", "target"]).to_string(index=False))
d = asr["2/255"]
if "asr_def3" in d:
    print()
    print("===== ASR Def. 3 (passo 2/255, media dos 4 alvos e das seeds) =====")
    print(d[d.target.isin(T.TARGETS)].pivot_table(index=["mode", "eps"], columns="recipe", values="asr_def3").round(1).to_string())
"""),
    code("""
ms = pd.read_csv(f"{R}/ms_cifar10_test.csv").drop_duplicates("surrogate", keep="last")
gs = pd.read_csv(f"{R}/gs_cifar10_test.csv").drop_duplicates(["surrogate", "target"], keep="last")
m = ms.merge(gs.pivot(index="surrogate", columns="target", values="gs_mean").add_prefix("gs_").reset_index(), on="surrogate")
print("===== MS e GS no teste (media por receita) =====")
print(m.assign(recipe=m.surrogate.map(T.recipe_of)).drop(columns=["surrogate", "n"]).groupby("recipe").mean().round(4).to_string())
print()
cols = ["alvo", "eps", "n_subst", "r(Acc)", "artigo r(Acc)", "r(FP)", "artigo r(FP)", "r(smooth)", "artigo r(MS)",
        "rho(-MS)", "r(GS)", "artigo r(GS)", "R2_1", "R2_1aj", "artigo R2_1", "R2_2", "R2_2aj", "artigo R2_2"]
for passo in ["2/255", "eps/4"]:
    res = T.regression(asr[passo], m, paper_stats=T.PAPER_STATS)
    print(f"===== Tab. VI | MS/GS no teste | passo {passo} | asr_paper, sem alvo =====")
    print(res[[c for c in cols if c in res]].round(3).to_string(index=False))
    print()
r3 = T.regression(asr["2/255"], m, metric="asr_def3")
print("===== Tab. VI | passo 2/255 | ASR da Def. 3 =====")
print(r3[["alvo", "eps", "n_subst", "r(smooth)", "r(GS)", "R2_1", "R2_1aj"]].round(3).to_string(index=False))
"""),
]


# =====================================================================================================
NOTEBOOKS["09_teste_at_sem_inicio_aleatorio.ipynb"] = [
    md("""
# 09 · Teste: o desvio do AT vem do início aleatório do torchattacks antigo?
**Hipótese.** No `torchattacks` ≤ 3.2.6, o `PGDL2` calcula o início aleatório mas **nunca o soma** à imagem: a opção
`random_start=True` não faz nada (corrigido na v3.3.0, out/2022). Os autores não fixaram a versão. Se usaram a antiga,
o AT deles treinou **sem** início aleatório; o nosso (torchattacks 3.5.1) treinou **com**. O nosso AT transfere
+7 a +21 p.p. acima do artigo, com seeds estáveis (ver `docs/problems_and_decisions.md`, seção 8).

**Teste.** Treinar o AT ℓ2 ε = 0,03 com a **mesma seed 0** e tudo igual, só que **sem** `--pgd-random-start`
(o que reproduz exatamente o comportamento da versão antiga), e atacá-lo como os demais (PGD 20 × 2/255).

**Regra de decisão (fixada antes de rodar).** Nas 24 células (2 modos × 3 ε × 4 alvos), com A = nosso AT (média de 3 seeds),
N = AT novo e P = artigo:
- **EXPLICA** se o erro médio de N vs. P cair para no máximo metade do de A vs. P **e** o viés médio (N − P) cair para no máximo metade de (A − P);
- **DESCARTADA** se a mudança média |N − A| ficar dentro do ruído entre seeds (máx(2 p.p., 3 × mediana do desvio das nossas 3 seeds))
  **e** o erro médio de N vs. P continuar ≥ 80% do de A vs. P;
- **PARCIAL** nos demais casos.

**Isolamento.** O modelo se chama `abl-AT_l2_0.03_norand-s0` e os resultados vão para arquivos `*_abl.csv`.
O prefixo `abl-` deixa a ablação **fora** das tabelas e regressões principais (24 substitutos), que ficam intactas.

**Custo:** ~2,2 GPU-h de treino na A100 + ~2 min de ataques e métricas. Se a sessão cair, *Executar tudo* de novo retoma.
Confira `QUEM = "egsj2"` na célula de configuração."""),
    *bootstrap(),
    md("## 1. Treino do AT sem início aleatório (seed 0)"),
    code("""
NOME = T.run_name("AT_l2_0.03_norand", 0, "cifar10_abl")            # 'abl-AT_l2_0.03_norand-s0'
ARGS = [a for a in T.RECIPES["AT_l2_0.03"] if a != "--pgd-random-start"]
assert "--pgd-random-start" not in ARGS and "--robust" in ARGS
print("receita do AT original:", T.RECIPES["AT_l2_0.03"])
print("receita do teste      :", ARGS)
T.train_run(T.SURROGATE_ARCH, ARGS, NOME, 0, who=QUEM, epochs=200, dataset="cifar10")
import json
novo = json.load(open(T.dfile("runs", NOME, "DONE.json")))
orig = [d for d in T.done_runs("surrogate", "cifar10") if T.recipe_of(d["name"]) == "AT_l2_0.03"]
acc_orig = ", ".join("%.2f" % (100 * d["final_test_acc"]) for d in orig)
print(f"acuracia limpa: novo {100 * novo['final_test_acc']:.2f}% | nosso AT (3 seeds) {acc_orig} | artigo 94.30")
assert NOME not in [d["name"] for d in T.done_runs("surrogate", "cifar10")], "a ablacao vazou para as tabelas principais"
"""),
    md("## 2. Ataques (mesmo protocolo: PGD L∞, 20 × 2/255, ε ∈ {4, 8, 16}, com e sem alvo) e comparação"),
    code("""
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
P_CSV = "/content/tas_src/paper_cifar10_asr.csv"
d_new = T.run_attacks([NOME], T.TARGETS, dataset="cifar10", split="test", tag="cifar10_test_passo2_abl")
d_main = pd.read_csv(T.asr_file("cifar10", "test")).drop_duplicates(["surrogate", "eps", "mode", "target"], keep="last")
d_main["recipe"] = d_main.surrogate.map(T.recipe_of)
at = d_main[(d_main.recipe == "AT_l2_0.03") & d_main.target.isin(T.TARGETS)]
A = at.groupby(["mode", "eps", "target"]).asr_paper.agg(["mean", "std"]).rename(columns={"mean": "A_nosso_AT", "std": "A_desvio_seeds"})
N = d_new[d_new.target.isin(T.TARGETS)].set_index(["mode", "eps", "target"]).asr_paper.rename("N_sem_rand")
paper = pd.DataFrame(T.paper_asr(P_CSV)); paper = paper[paper.recipe == "AT_l2_0.03"]
paper["eps"] = paper.eps.astype(int); paper["asr_mean"] = paper.asr_mean.astype(float)
Pp = paper.set_index(["mode", "eps", "target"]).asr_mean.rename("P_artigo")
tab = A.join(N).join(Pp)
tab["N-A"], tab["A-P"], tab["N-P"] = tab.N_sem_rand - tab.A_nosso_AT, tab.A_nosso_AT - tab.P_artigo, tab.N_sem_rand - tab.P_artigo
print(tab.round(2).to_string())
wb_new = d_new[d_new.target == "WHITE-BOX"].set_index(["mode", "eps"]).asr_paper
wb_old = d_main[(d_main.recipe == "AT_l2_0.03") & (d_main.target == "WHITE-BOX")].groupby(["mode", "eps"]).asr_paper.mean()
print("\\nASR white-box no proprio substituto (FP): novo vs nosso AT")
print(pd.DataFrame({"novo": wb_new, "nosso_AT": wb_old}).round(1).to_string())
"""),
    md("## 3. Suavidade e similaridade do AT novo (mesmas 1000 imagens do teste)"),
    code("""
mg_new, _ = T.run_ms_gs([NOME], T.TARGETS, dataset="cifar10", split="test", tag="cifar10_test_abl")
ms_main = pd.read_csv(T.dfile("results", "ms_cifar10_test.csv")).drop_duplicates("surrogate", keep="last")
gs_main = pd.read_csv(T.dfile("results", "gs_cifar10_test.csv")).drop_duplicates(["surrogate", "target"], keep="last")
ms_at = ms_main[ms_main.surrogate.map(T.recipe_of) == "AT_l2_0.03"].ms_mean
gs_at = gs_main[gs_main.surrogate.map(T.recipe_of) == "AT_l2_0.03"].groupby("target").gs_mean.mean()
print(f"MS (menor = mais suave): novo {mg_new.ms_mean.iloc[0]:.1f} | nosso AT {ms_at.mean():.1f} (seeds {', '.join(f'{v:.1f}' for v in ms_at)})")
for t in T.TARGETS:
    print(f"GS -> {t:12s}: novo {mg_new[f'gs_{t}'].iloc[0]:.4f} | nosso AT {gs_at[t]:.4f}" + ("  | artigo 0.139" if t == "vgg16" else ""))
"""),
    md("## 4. Veredito (regra fixada no topo)"),
    code("""
mae_A, mae_N = tab["A-P"].abs().mean(), tab["N-P"].abs().mean()
bias_A, bias_N = tab["A-P"].mean(), tab["N-P"].mean()
shift = tab["N-A"].mean()
ruido = max(2.0, 3 * tab.A_desvio_seeds.median())
print(f"erro medio vs artigo: nosso AT {mae_A:.2f} p.p. | AT sem inicio aleatorio {mae_N:.2f} p.p.")
print(f"vies medio (nosso - artigo): nosso AT {bias_A:+.2f} | AT sem inicio aleatorio {bias_N:+.2f}")
print(f"mudanca media (novo - nosso AT): {shift:+.2f} p.p. | faixa de ruido entre seeds: +-{ruido:.2f} p.p.")
print(f"celulas em que o novo ficou mais perto do artigo: {(tab['N-P'].abs() < tab['A-P'].abs()).sum()} de {len(tab)}")
if mae_N <= 0.5 * mae_A and bias_N <= 0.5 * bias_A:
    veredito = "EXPLICA: sem inicio aleatorio o AT se aproxima do artigo; a causa provavel e a versao antiga do torchattacks"
elif abs(shift) <= ruido and mae_N >= 0.8 * mae_A:
    veredito = "DESCARTADA: tirar o inicio aleatorio nao muda o AT alem do ruido entre seeds; a causa e outra"
else:
    veredito = "PARCIAL: o inicio aleatorio explica parte do desvio, mas nao todo"
print("\\nVEREDITO:", veredito)
"""),
]


# =====================================================================================================
NOTEBOOKS["10_extensao_fase0_fase1.ipynb"] = [
    md("""
# 10 · Extensão, Fases 0 e 1: custo medido e H1 (CNN → transformer)
Plano e custos em `docs/extension_plan.md`. Este notebook roda as duas primeiras fases, em ordem, com uma trava entre elas:

- **Fase 0 (~0,3 GPU-h, ~3–5 unidades).** Treinos curtos (4 épocas × 150 iterações; a 1ª só aquece) de cada arquitetura × receita nova
  com o `train.py` oficial corrigido. Mede o tempo por iteração, projeta as GPU-h de 200 épocas e confere se a perda cai.
  O ResNet-18 ST entra como referência: o treino real dele levou 0,43 GPU-h na A100, então o benchmark é calibrado.
- **Trava.** A Fase 1 **só começa** se a projeção dos 4 alvos ficar abaixo de `LIMITE_FASE1_GPU_H` (8 GPU-h) e todos aprenderem.
- **Fase 1 (projeção da Fase 0; estimativa prévia ~4–6 GPU-h, ~50–75 unidades).** Treina 4 alvos novos (seed 40):
  ViT-S/4 com receita de transformer, ConvNeXt com receita de transformer (CNN de controle), Swin com receita de
  transformer e ViT-S/4 com a receita CNN do artigo. Depois avalia os **24 substitutos já treinados** nesses alvos com os
  exemplos adversariais **já salvos** no Drive (sem PGD novo), mede a GS e roda a Tab. VI.

**Regra da H1, fixada antes de rodar.** Nas 9 células sem alvo (ViT+tf, ViT+CNN, Swin+tf × ε ∈ {4, 8, 16}), com os 24
substitutos, R²₁ = OLS(ASR ~ suavidade + GS):
- **APOIADA** se a mediana de R²₁ ≥ 0,75 (o artigo dá 0,77–0,92 em CNN) **e** nenhuma célula < 0,60;
- **REFUTADA** se a mediana < 0,50;
- **INCONCLUSIVA** nos demais casos. O modo com alvo e o ConvNeXt são relatados, mas ficam fora da regra.

**Isolamento.** Os alvos novos vão para `runs/target-<arch>-s40` e a ASR deles para `asr_cifar10_test_passo2_tf.csv`.
As tabelas e regressões da reprodução (notebooks 04, 05 e 08) não mudam.

**Como rodar.** A100, *Executar tudo*. Se a sessão cair, *Executar tudo* de novo: a Fase 0 sai do cache (não gasta GPU)
e o treino retoma do último checkpoint. O relatório final também vai para `results/fase1_relatorio.txt` no Drive.
**Ao terminar, desconecte o ambiente** (*Ambiente de execução → Desconectar e excluir*) para não gastar unidades à toa."""),
    *bootstrap(),
    md("## Fase 0 · medir antes de gastar"),
    code("""
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 500)
LIMITE_FASE1_GPU_H = 8.0         # a Fase 1 so comeca se a projecao dos 4 alvos ficar abaixo disto
CONFIRMAR_ACIMA_DO_LIMITE = False  # True so depois de ler a tabela abaixo e decidir gastar mesmo assim
UNID_POR_H = (11, 13)            # A100; confira no painel de recursos do Colab
ACC_MINIMA = 0.20                # 2x o acaso no teste depois de 450 iteracoes com lr > 0: "esta aprendendo"

CONFIGS = [  # (rotulo, arquitetura, argumentos, para que serve)
    ("ref_resnet18_ST", "resnet18", T.RECIPES["ST"], "referencia (real: 0,43 GPU-h)"),
    *[(f"alvo_{a}", a, T.TF_RECIPES[r], "Fase 1, alvo") for a, r in T.TF_TARGETS.items()],
    ("sub_vit_SAM", "vit_s4_cnn", T.TF_RECIPES["cnn_adamw"] + T.RECIPES["SAM"], "Fase 2, substituto"),
    ("sub_vit_MU", "vit_s4_cnn", T.TF_RECIPES["cnn_adamw"] + T.RECIPES["MU_p0.9"], "Fase 2, substituto"),
]
rows = []
for rot, arch, args, uso in CONFIGS:
    b = T.bench_train(arch, args, rot)
    rows.append({"rotulo": rot, "uso": uso, "ms/it": b["ms_per_it"], "aval_s": b["eval_s"], "proj_GPU_h": b["proj_gpu_h"],
                 "acc_teste": b["test_acc"][-1], "perda": " -> ".join(f"{v:.2f}" for v in b["train_loss"] if v is not None)})
    print(f"{rot:22s} {b['ms_per_it']:6.0f} ms/it | ~{b['proj_gpu_h']:5.2f} GPU-h (200 epocas) | acc {b['test_acc'][-1]:.3f}", flush=True)
bench = pd.DataFrame(rows).set_index("rotulo")

# calibracao com o treino real do ResNet-18 ST nesta mesma GPU (DONE.json)
reais = [d["gpu_hours"] for d in T.done_runs("surrogate") if T.recipe_of(d["name"]) == "ST" and d.get("gpu") == T.gpu_name()]
fator = float(np.mean(reais)) / bench.loc["ref_resnet18_ST", "proj_GPU_h"] if reais else 1.0
bench["calibrado_GPU_h"] = bench.proj_GPU_h * fator
bench["usado_GPU_h"] = bench[["proj_GPU_h", "calibrado_GPU_h"]].max(axis=1)   # o maior dos dois: conservador
print(f"\\nfator de calibracao (real / projetado, ResNet-18 ST): {fator:.2f}" + ("" if reais else " (sem treino real nesta GPU)"))
print(bench.round(3).to_string())

alvos = [f"alvo_{a}" for a in T.TF_TARGETS]
fase1_h = bench.loc[alvos, "usado_GPU_h"].sum()
st_vit = bench.loc["alvo_vit_s4_cnn", "usado_GPU_h"]      # ViT ST da Fase 2 = mesma receita do alvo ViT+CNN
fase2_h = 3 * (st_vit + bench.loc["sub_vit_SAM", "usado_GPU_h"] + bench.loc["sub_vit_MU", "usado_GPU_h"]) \\
    + bench.loc["ref_resnet18_ST", "usado_GPU_h"]
gasto0 = sum(T.bench_train(a, g, r)["wall_s"] for r, a, g, _ in CONFIGS) / 3600
un = lambda h: f"{h * UNID_POR_H[0]:.0f}-{h * UNID_POR_H[1]:.0f} unidades"
print(f"\\nFase 0 (este benchmark): {gasto0:.2f} h de relogio ({un(gasto0)})")
print(f"Fase 1 (4 alvos): ~{fase1_h:.1f} GPU-h ({un(fase1_h)}) + ~0,3 GPU-h de ataques/GS | limite {LIMITE_FASE1_GPU_H}")
print(f"Fase 2 (ViT x ST/SAM/MU x 3 seeds + ResNet-18 AdamW): ~{fase2_h:.1f} GPU-h ({un(fase2_h)}) -- so informativo aqui")
nao_aprende = bench[bench.acc_teste < ACC_MINIMA].index.tolist()
BENCH_TXT = (f"Fase 0 ({T.gpu_name()}): fator de calibracao {fator:.2f}\\n" + bench.round(3).to_string() +
             f"\\nprojecao Fase 1: {fase1_h:.1f} GPU-h ({un(fase1_h)}); Fase 2: {fase2_h:.1f} GPU-h ({un(fase2_h)})")
"""),
    md("### Trava antes da Fase 1"),
    code("""
problemas = []
if fase1_h > LIMITE_FASE1_GPU_H:
    problemas.append(f"projecao da Fase 1 ({fase1_h:.1f} GPU-h) acima do limite ({LIMITE_FASE1_GPU_H}). Opcoes: trocar o "
                     "ViT-S/4 por um ViT-Tiny/4 em tas_transformers.py, ou aceitar o custo (CONFIRMAR_ACIMA_DO_LIMITE = True)")
if nao_aprende:
    problemas.append(f"nao aprenderam no teste curto (acc < {ACC_MINIMA}): {nao_aprende}. Mande a tabela antes de seguir")
if problemas and not CONFIRMAR_ACIMA_DO_LIMITE:
    raise RuntimeError("FASE 1 BLOQUEADA:\\n- " + "\\n- ".join(problemas) +
                       "\\n(nada foi treinado; desconecte o ambiente se for parar aqui)")
print("trava ok: seguindo para a Fase 1" + (" (CONFIRMADO acima do limite)" if problemas else ""))
"""),
    md("""
## Fase 1 · treino dos 4 alvos novos (seed 40)
200 épocas, batch 128, cosseno com 10 épocas de warm-up, como no artigo. Ordem = prioridade: se o saldo acabar no meio,
os alvos mais importantes já estão prontos e a análise roda com os que existirem.

Faixas **aproximadas** de acurácia limpa para 32 px treinando do zero (literatura): ViT+tf ~85–90%, ViT+CNN ~75–82%
(sem augmentation forte o ViT sobreajusta), Swin+tf ~88–92%, ConvNeXt+tf ~92–95%. Se na época ~30 o `test_acc`
de algum estiver abaixo de 0,5, interrompa a célula e me mande a saída: provavelmente a receita precisa de ajuste."""),
    code("""
for arch, rec in T.TF_TARGETS.items():
    T.train_run(arch, T.TF_RECIPES[rec], T.target_name(arch), T.TARGET_SEED, who=QUEM, epochs=200)
"""),
    md("""
## Fase 1 · ASR nos alvos novos (exemplos adversariais já salvos) e GS
Os 144 conjuntos adversariais dos 24 substitutos (PGD L∞ 20 × 2/255, ε ∈ {4, 8, 16}, com e sem alvo) já estão em
`advs/cifar10_test_passo2/`. Aqui só se prediz nos alvos novos. MS dos substitutos já está calculado; falta só a GS."""),
    code("""
KEY = ["surrogate", "eps", "mode", "target"]
subs = [d["name"] for d in T.done_runs("surrogate")]
alvos_tf = [a for a in T.TF_TARGETS if a in {d["arch"] for d in T.done_runs("target")}]
TAG = T.asr_tag("cifar10", "test")
falta = [(n, e, m) for n in subs for e in (4, 8, 16) for m in ("untargeted", "targeted")
         if not os.path.exists(os.path.join(T.ROOT, "advs", TAG, n, f"eps{e}_{m}.npz"))]
print(f"substitutos: {len(subs)} (esperado 24) | alvos novos prontos: {alvos_tf} | exemplos adversariais faltando: {len(falta)}")
assert len(subs) == 24, "esperava os 24 substitutos da reproducao"
if falta:
    print("ATENCAO: estes serao gerados de novo (PGD, ~14 s cada):", falta[:10])
asr_tf = T.run_attacks(subs, alvos_tf, dataset="cifar10", split="test", out=TAG + "_tf")
mg, (xs, ys) = T.run_ms_gs(subs, list(T.TARGETS) + alvos_tf, dataset="cifar10", split="test", n=1000)
print(asr_tf[asr_tf.target.isin(alvos_tf) & (asr_tf["mode"] == "untargeted")]
      .pivot_table(index=["eps", "recipe"], columns="target", values="asr_paper").round(1).to_string())
"""),
    md("""
## Suavidade num ViT: LA × LM (D6)
Na ResNet a Hessiana na entrada é PSD e o maior autovalor algébrico (LA, notebook oficial) coincide com o de maior módulo
(LM, README e a nossa iteração de potência). No ViT (LayerNorm, GELU, softmax) não precisa coincidir: quando o
autovalor de maior módulo é **negativo**, LA < LM. A Fase 2 usa ViTs como **substitutos**, então a diferença precisa ser
conhecida antes. **Regra:** em 20 amostras do teste, como o MS entra na regressão como **média**, se a média de LA diferir
da média de LM em ≤ 5%, o MS do ViT usa a iteração de potência como nos ResNets; senão, a escolha vai para D6 antes da
Fase 2. Também são mostradas a fração de amostras com diferença > 5% e a concordância da iteração de potência com o LM."""),
    code("""
LANCZOS_TXT = "checagem LA x LM: vit_s4_tf nao treinado (pulada)"
if "vit_s4_tf" in alvos_tf:
    vit = T.load_model("vit_s4_tf", T.target_name("vit_s4_tf"))
    N_LZ = 20
    pot, lm = T.lanczos_check(vit, xs, ys, n=N_LZ, which="LM")
    _, la = T.lanczos_check(vit, xs, ys, n=N_LZ, which="LA")
    chk = pd.DataFrame({"iteracao_potencia": pot, "lanczos_LM": lm, "lanczos_LA": la})
    chk["|LA-LM|/LM"] = (chk.lanczos_LA - chk.lanczos_LM).abs() / chk.lanczos_LM
    chk["|pot-LM|/LM"] = (chk.iteracao_potencia - chk.lanczos_LM).abs() / chk.lanczos_LM
    dif_medias = abs(chk.lanczos_LA.mean() - chk.lanczos_LM.mean()) / chk.lanczos_LM.mean()
    LANCZOS_TXT = (f"checagem LA x LM no vit_s4_tf ({N_LZ} amostras do teste):\\n" + chk.round(4).to_string() +
                   f"\\namostras com |LA-LM|/LM > 5%: {(chk['|LA-LM|/LM'] > 0.05).sum()} de {N_LZ} | "
                   f"iteracao de potencia x LM: mediana {chk['|pot-LM|/LM'].median():.3f}, max {chk['|pot-LM|/LM'].max():.3f}"
                   f"\\ndiferenca entre as medias de LA e LM = {dif_medias:.3f} -> " +
                   ("LA = LM na media: a iteracao de potencia serve no ViT" if dif_medias <= 0.05 else
                    "LA e LM DIFEREM na media: decidir em D6 antes da Fase 2"))
    del vit
print(LANCZOS_TXT)
"""),
    md("## Relatório e veredito da H1"),
    code("""
asr_cnn = pd.read_csv(T.asr_file("cifar10", "test")).drop_duplicates(KEY, keep="last")
texto, regs = T.h1_report(asr_tf, asr_cnn, mg)
texto = BENCH_TXT + "\\n\\n" + LANCZOS_TXT + "\\n" + texto
print(texto)
f = T.dfile("results", "fase1_relatorio.txt")
open(f, "w").write(texto)
print("\\nsalvo em", f)
print("Agora: Ambiente de execucao -> Desconectar e excluir o ambiente de execucao (para de gastar unidades).")
"""),
]

# =====================================================================================================
NOTEBOOKS["11_figuras_draft1.ipynb"] = [
    md("""
# 11 · Figuras, tabelas e números do Draft 1 (só CPU)
Lê os resultados que já estão no Drive (reprodução: 24 substitutos × 4 alvos CNN; Fase 1: 4 alvos novos) e gera:
- `figuras/fig2…fig10` em PDF e PNG (largura de coluna do IEEE), que vão para o Overleaf;
- `figuras/t1…t4_*.tex`, com as tabelas em LaTeX (o relatório as inclui com `\\input`);
- `figuras/numeros_draft1.txt`, com todos os números citados no texto, mais a análise de robustez da H1.

A robustez da H1 é **post hoc**: R² nas médias das 8 receitas (n = 8) e Q² deixando uma receita de fora. Ela não
substitui a regra pré-registrada; só mostra se o veredito se sustenta com n efetivo pequeno.

**Não precisa de GPU:** *Ambiente de execução → Alterar tipo → CPU*. Leva ~1 min. *Executar tudo* e depois desconecte."""),
    md("## Configuração"),
    code("""
TAS_ROOT = "/content/drive/MyDrive/CIn-DL/adv-transfer"
from google.colab import drive
drive.mount("/content/drive")
import os, sys
os.environ["TAS_ROOT"] = TAS_ROOT
os.makedirs("/content/tas_src", exist_ok=True)
"""),
    writefile("tas_colab.py"),
    writefile("paper_cifar10_asr.csv"),
    writefile("figuras_draft.py"),
    md("## Gera tudo"),
    code("""
sys.path.insert(0, "/content/tas_src")
import importlib, tas_colab as T, figuras_draft as F
importlib.reload(T); importlib.reload(F)
d = F.gerar_tudo()
"""),
    md("## Conferência visual"),
    code("""
import glob
from IPython.display import Image, display
for f in sorted(glob.glob(os.path.join(T.ROOT, "figuras", "fig*.png"))):
    print(os.path.basename(f)); display(Image(f, width=700))
print("Pronto. Ambiente de execucao -> Desconectar e excluir o ambiente de execucao.")
"""),
]

# =====================================================================================================
# 12: pacote do Draft 1 = todas as celulas que rodaram ate aqui, em ordem, em modo so-leitura, + figuras + relatorio Word.
_NB = len(bootstrap()) + 1          # celulas de cabecalho + configuracao de cada notebook de origem
# As celulas do nucleo da reproducao (00-05) continuam definidas acima e entram no notebook 12; o notebook avulso
# REPRODUCAO_TUDO_EM_UM nao e mais gerado (removido do repositorio em 30/11/2026: duplicava 00-05 e o notebook 12).
_ALL_IN_ONE = NOTEBOOKS.pop("REPRODUCAO_TUDO_EM_UM.ipynb")
_REP = _ALL_IN_ONE[_NB:-2]   # sem a secao 6 (PathMNIST, desligada)
assert "PathMNIST" in "".join(_ALL_IN_ONE[-2]["source"])
NOTEBOOKS["12_draft1_notebook_completo.ipynb"] = [
    md("""
# 12 · Draft 1: notebook completo (tudo o que rodou até aqui) + relatório Word
Reúne, em ordem e com as saídas, todas as etapas executadas até o Draft 1:

- **Parte A.** Reprodução do artigo (núcleo dos notebooks 00–05): checagens do código corrigido, alvos CNN,
  24 substitutos, ataques, comparação com o artigo (C1–C3), ablação do passo do PGD, suavidade, similaridade e Tab. VI.
- **Parte B.** Teste do desvio do AT, sem início aleatório (notebook 09).
- **Parte C.** Extensão, Fases 0 e 1 (notebook 10): custo medido, alvos transformer, H1.
- **Parte D.** Figuras, tabelas e números do Draft 1 (notebook 11).
- **Parte E.** Relatório completo em Word (`figuras/Draft1_relatorio_completo.docx` no Drive): arquiteturas extraídas
  dos próprios modelos, hiperparâmetros, resultados, discussão e memorial de dúvidas.

**Modo só-leitura.** Nada é treinado de novo: cada treino só confirma o `DONE.json` no Drive, os benchmarks saem do cache,
e ataques e métricas já calculados são pulados. Só rodam de verdade as checagens rápidas (3 treinos de 5 iterações) e as
checagens de Hessiana (Lanczos), alguns minutos ao todo.

**Como rodar.** GPU **T4** é suficiente (*Ambiente de execução → Alterar tipo → T4*), ~20–40 min, ~1–3 unidades. *Executar tudo*.
No fim: *Arquivo → Baixar → .ipynb* (este é o "notebook completo", com as saídas) e baixe o .docx do Drive.
**Depois desconecte o ambiente** (*Ambiente de execução → Desconectar e excluir*)."""),
    code("""
import os
os.environ["TAS_SOMENTE_LEITURA"] = "1"   # modo so-leitura: nenhum treino novo (ver tas_colab.SOMENTE_LEITURA)
"""),
    *bootstrap(),
    writefile("figuras_draft.py"),
    writefile("relatorio_word.py"),
    code("""
!pip -q install python-docx
assert T.SOMENTE_LEITURA, "modo so-leitura deveria estar ligado"
print("modo so-leitura ligado: nenhum treino sera iniciado")
"""),
    md("---\n# Parte A · Reprodução do artigo (notebooks 00–05)"),
    *_REP,
    md("---\n# Parte B · Desvio do AT: teste sem início aleatório (notebook 09)"),
    *NOTEBOOKS["09_teste_at_sem_inicio_aleatorio.ipynb"][_NB:],
    md("---\n# Parte C · Extensão, Fases 0 e 1: custo e H1 (notebook 10)"),
    *NOTEBOOKS["10_extensao_fase0_fase1.ipynb"][_NB:],
    md("---\n# Parte D · Figuras, tabelas e números do Draft 1 (notebook 11)"),
    code("""
import importlib, figuras_draft as F
importlib.reload(F)
d = F.gerar_tudo()
import glob
from IPython.display import Image, display
for f in sorted(glob.glob(os.path.join(T.ROOT, "figuras", "fig*.png"))):
    print(os.path.basename(f)); display(Image(f, width=700))
"""),
    md("---\n# Parte E · Relatório completo em Word"),
    md("As tabelas de camadas saem dos próprios modelos (instanciados pelo nome, como no treino, e executados num lote "
       "1×3×32×32); os números saem dos CSV/JSON do Drive. A tabela abaixo é a do ResNet-18, para conferência."),
    code("""
import relatorio_word as R
importlib.reload(R)
tab, total, n = R.resumo_arquitetura("resnet18")
print(f"resnet18: {total:,} parametros, {n} camadas conv/linear"); display(tab)
saida = R.gerar(os.path.join(T.ROOT, "figuras", "Draft1_relatorio_completo.docx"))
print("Baixe pelo Drive:", saida)
print("Agora: Arquivo -> Baixar -> .ipynb (notebook completo) e Ambiente de execucao -> Desconectar e excluir.")
"""),
]

# =====================================================================================================
# 13: Draft 2 = Fase 2 (substitutos ViT, H2 e H1 ViT->CNN) + controle ResNet-50+tf + MI/DI-FGSM + analise qualitativa.
NOTEBOOKS["13_draft2_fase2_e_analises.ipynb"] = [
    md("""
# 13 · Draft 2: Fase 2, controle, outros ataques e análise qualitativa
Pedido do professor para o Draft 2: evolução dos resultados, figuras melhores, discussões, análise qualitativa e quantitativa.

| Parte | O que faz | Custo (A100) |
|---|---|---|
| **A. Treino** | 9 substitutos ViT-S/4 (ST, SAM, MixUp × 3 seeds) + ResNet-18 com AdamW (controle do otimizador) + alvo ResNet-50 com a receita de transformer (controle arquitetura × receita) | ~13–14 GPU-h (~150–180 unidades) |
| **B. Avaliação** | PGD dos substitutos ViT em todos os alvos; ResNet-50+tf nos 144 conjuntos já salvos; MS (100 iterações no ViT) e GS; checagem LA × LM | ~0,5–1 GPU-h |
| **C. Outros ataques** | MI-FGSM e DI-FGSM (sem alvo) dos 33 substitutos em todos os alvos | ~1–1,5 GPU-h |
| **D. Qualitativo e frequência** | Mapas de saliência e perturbações das mesmas imagens; espectro das perturbações; GS por banda de frequência | ~0,2 GPU-h |
| **E. Relatório** | H2, H1 ViT→CNN e controle, pelas regras fixadas **antes** de rodar (`tas_colab.py`, "Regras do Draft 2") | CPU |

**Ordem do treino = prioridade:** seed 0 de cada receita ViT e o ResNet-18 AdamW, depois o ResNet-50+tf, depois as seeds 1 e 2.
Se o saldo acabar no meio, cada receita já tem um modelo.

**Como rodar.** A100, *Executar tudo*. Se a sessão cair, *Executar tudo* de novo: cada treino retoma do último checkpoint
(no máximo 5 épocas perdidas) e o que já foi calculado é pulado. As Partes B a E usam o que já estiver treinado; dá para
rodá-las no meio do caminho e de novo no fim. **Ao terminar cada sessão, desconecte o ambiente** (*Ambiente de execução →
Desconectar e excluir*)."""),
    *bootstrap(),
    writefile("draft2_analises.py"),
    code("""
import importlib, numpy as np, pandas as pd, draft2_analises as D
importlib.reload(D)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
ETAPAS = {"treino": True, "avaliacao": True, "ataques_extra": True, "qualitativo": True, "relatorio": True}
FILA = [(T.F2_RECIPES[r][0], T.f2_name(r, s), r, s) for r, s in T.F2_QUEUE]
FILA.insert(4, ("resnet50_tf", T.target_name("resnet50_tf"), "tf", T.TARGET_SEED))   # depois da seed 0 de tudo
T.queue_status([(a, n) for a, n, _, _ in FILA]);
"""),
    md("## A. Treino (substitutos ViT, controle do otimizador e alvo ResNet-50+tf)"),
    code("""
if ETAPAS["treino"]:
    for arch, nome, rec, seed in FILA:
        args = T.TF_RECIPES[rec] if nome.startswith("target-") else T.F2_RECIPES[rec][1]
        T.train_run(arch, args, nome, seed, who=QUEM, dataset="cifar10")
    T.queue_status([(a, n) for a, n, _, _ in FILA]);
"""),
    md("## B. Avaliação: ASR, MS e GS"),
    code("""
SUBS24 = [d["name"] for d in T.done_runs("surrogate")]
SUBS_F2 = [d["name"] for d in T.done_runs("surrogate", "cifar10_f2")]
ALVOS = [a for a in T.ALL_TARGETS if os.path.exists(T.dfile("runs", T.target_name(a), "DONE.json"))]
print(f"{len(SUBS24)} substitutos CNN | {len(SUBS_F2)} da Fase 2: {SUBS_F2}\\nalvos prontos: {ALVOS}")
if ETAPAS["avaliacao"]:
    if "resnet50_tf" in ALVOS:   # controle: os 144 conjuntos ja salvos, sem PGD novo
        T.run_attacks(SUBS24, ["resnet50_tf"], dataset="cifar10", out=T.asr_tag() + "_tf")
        T.run_ms_gs(SUBS24, ["resnet50_tf"], dataset="cifar10")
    if SUBS_F2:
        asr_f2 = T.run_attacks(SUBS_F2, ALVOS, dataset="cifar10", out=T.asr_tag() + "_f2")
        mg_f2, (xs, ys) = T.run_ms_gs(SUBS_F2, ALVOS, dataset="cifar10")
        display(mg_f2.assign(receita=mg_f2.surrogate.map(T.recipe_of)).drop(columns="surrogate")
                .groupby("receita").mean().round(4))
        # D6 no ViT: LM (definicao adotada) x LA (sensibilidade) em 20 amostras do ViT ST seed 0
        vit0 = [n for n in SUBS_F2 if T.recipe_of(n) == "vit-ST"][:1]
        if vit0:
            m = T.load_model("vit_s4", vit0[0], dataset="cifar10")
            lm_ours, lm = T.lanczos_check(m, xs, ys, n=20, which="LM")
            _, la = T.lanczos_check(m, xs, ys, n=20, which="LA")
            LA_LM_TXT = (f"D6 ({vit0[0]}, 20 amostras): potencia {lm_ours.mean():.4g} | Lanczos LM {lm.mean():.4g} | LA "
                         f"{la.mean():.4g} | dif. relativa LA x LM {abs(la.mean() - lm.mean()) / lm.mean():.1%} | "
                         f"amostras com potencia a > 5% do LM: {(np.abs(lm_ours - lm) > 0.05 * lm).sum()}")
            print(LA_LM_TXT)
"""),
    md("## C. Outros ataques: MI-FGSM e DI-FGSM (sem alvo, mesmo orçamento do PGD)"),
    code("""
if ETAPAS["ataques_extra"]:
    for kind in ("mifgsm", "difgsm"):
        D.run_attacks_extra(SUBS24 + SUBS_F2, ALVOS, kind)
"""),
    md("## D. Análise qualitativa e de frequência"),
    code("""
if ETAPAS["qualitativo"]:
    D.run_espectros(SUBS24 + SUBS_F2)
    D.run_gs_bandas(SUBS24 + SUBS_F2, ALVOS)
    vit_st = [n for n in SUBS_F2 if T.recipe_of(n) == "vit-ST"][:1]
    MODELOS = [("ResNet-18 ST", "resnet18", T.run_name("ST", 0)), ("ResNet-18 SAM&IR", "resnet18", T.run_name("SAM_IR", 0)),
               ("ResNet-18 MixUp", "resnet18", T.run_name("MU_p0.9", 0)),
               *[("ViT-S/4 ST (subst.)", "vit_s4", n) for n in vit_st],
               ("ResNet-50", "resnet50", T.target_name("resnet50")), ("VGG16", "vgg16", T.target_name("vgg16")),
               ("ViT+tf", "vit_s4_tf", T.target_name("vit_s4_tf")), ("Swin+tf", "swin_t2_tf", T.target_name("swin_t2_tf"))]
    PERT = [("ST", T.run_name("ST", 0)), ("SAM&IR", T.run_name("SAM_IR", 0)), ("MixUp", T.run_name("MU_p0.9", 0)),
            *[("ViT ST", n) for n in vit_st]]
    D.dados_qualitativos(MODELOS, PERT, [("ResNet-50", "resnet50"), ("ViT+tf", "vit_s4_tf"), ("Swin+tf", "swin_t2_tf")])
"""),
    md("## E. Relatório (regras fixadas antes de rodar)"),
    code("""
if ETAPAS["relatorio"]:
    R = os.path.join(T.ROOT, "results"); KEY = ["surrogate", "eps", "mode", "target"]
    ler = lambda f: pd.read_csv(f"{R}/{f}").drop_duplicates(KEY, keep="last") if os.path.exists(f"{R}/{f}") else pd.DataFrame(columns=KEY)
    asr_cnn, asr_tf, asr_f2 = ler(f"asr_{T.asr_tag()}.csv"), ler(f"asr_{T.asr_tag()}_tf.csv"), ler(f"asr_{T.asr_tag()}_f2.csv")
    mg_all, _ = T.run_ms_gs(SUBS24 + SUBS_F2, [], dataset="cifar10")
    txt = [D.h2_report(asr_f2, mg_all[mg_all.surrogate.isin(SUBS_F2)])[0]]
    t1, h1 = D.h1_conjunta(pd.concat([asr_cnn, asr_f2]), mg_all, SUBS24 + SUBS_F2); txt.append(t1)
    txt.append(D.controle_report(pd.concat([asr_cnn[asr_cnn.target == "resnet50"], asr_tf]))[0])
    if "LA_LM_TXT" in globals(): txt.append(LA_LM_TXT)
    if len(h1): display(h1.round(3))
    open(f"{R}/draft2_relatorio.txt", "w").write("\\n\\n".join(txt) + "\\n")
    print("\\n\\n".join(txt))
print("Pronto. Ambiente de execucao -> Desconectar e excluir o ambiente de execucao.")
"""),
]

# =====================================================================================================
# 14: figuras e numeros do Draft 2 (so CPU) + relatorio completo em texto para conferencia.
NOTEBOOKS["14_draft2_figuras_e_numeros.ipynb"] = [
    md("""
# 14 · Figuras e números do Draft 2 (só CPU)
Lê o que o notebook 13 gravou no Drive e gera, em `figuras/draft2/`:
- `d2_fig1` a `d2_fig10` (PDF e PNG): matriz de transferência, inversão dos fatores com IC 95%, H2, H1 conjunta,
  controle arquitetura × receita, outros ataques, mapas de saliência, perturbações, espectros e GS por banda;
- `numeros_draft2.txt`: todos os números do texto e os vereditos das regras pré-registradas, recalculados aqui.

**Como rodar:** *Ambiente de execução → Alterar tipo → CPU*, *Executar tudo* (~2–5 min, o bootstrap é a parte mais lenta).
**Copie a saída de texto inteira** (do "1. Treinos novos" até o fim) e cole na conversa. Depois desconecte o ambiente."""),
    code("""
TAS_ROOT = "/content/drive/MyDrive/CIn-DL/adv-transfer"
from google.colab import drive
drive.mount("/content/drive")
import os, sys
os.environ["TAS_ROOT"] = TAS_ROOT
os.makedirs("/content/tas_src", exist_ok=True)
"""),
    writefile("tas_colab.py"),
    writefile("paper_cifar10_asr.csv"),
    writefile("figuras_draft.py"),
    writefile("draft2_analises.py"),
    writefile("figuras_draft2.py"),
    code("""
sys.path.insert(0, "/content/tas_src")
import importlib, tas_colab as T, figuras_draft as F, draft2_analises as D, figuras_draft2 as G
for m in (T, F, D, G): importlib.reload(m)
d = G.gerar_tudo()
"""),
    md("## Conferência visual"),
    code("""
import glob
from IPython.display import Image, display
for f in sorted(glob.glob(os.path.join(T.ROOT, "figuras", "draft2", "d2_*.png"))):
    print(os.path.basename(f)); display(Image(f, width=750))
print("Pronto. Ambiente de execucao -> Desconectar e excluir o ambiente de execucao.")
"""),
]

# =====================================================================================================
# 15: Draft 3 = fatorial MixUp x RandAugment (alvos ResNet-50) + 12 substitutos com receitas novas (validacao da LFR).
NOTEBOOKS["15_draft3_fatorial_e_lfr.ipynb"] = [
    md("""
# 15 · Draft 3: o que causa a falha da GS (MixUp × RandAugment) e a LFR fora da amostra

| Parte | O que faz | Custo (A100) |
|---|---|---|
| **A. Treino** | 3 alvos ResNet-50 com AdamW: sem nada, só MixUp, só RandAugment (o 4º canto, os dois, é o ResNet-50+tf da Fase 2) + 12 substitutos ResNet-18 com receitas novas (MixUp p 0,1; CutMix p 0,9; label smoothing 0,1; Cutout 24 × 3 seeds) | ~9–10 GPU-h (~100–120 unidades) |
| **B. Avaliação** | ASR dos 24 substitutos nos 3 alvos novos (exemplos já salvos); PGD dos 12 substitutos novos em todos os alvos; MS, GS e espectros | ~0,5–1 GPU-h |
| **C. Relatório** | R1 (anomalia da GS por alvo do fatorial), R2 (LFR fora da amostra) e replicação das receitas novas contra o artigo | CPU |

**Regras fixadas antes de rodar** em `tas_colab.py` ("Regras do Draft 3") e na seção 13 do `docs/problems_and_decisions.md`.

**Ordem do treino = prioridade:** os 3 alvos primeiro (respondem a R1), depois a seed 0 das 4 receitas, depois as seeds 1 e 2.
**Como rodar:** A100, *Executar tudo*; se a sessão cair, *Executar tudo* de novo (retoma do checkpoint). **Desconecte ao fim de cada sessão.**"""),
    *bootstrap(),
    writefile("draft2_analises.py"),
    writefile("draft3_analises.py"),
    code("""
import importlib, numpy as np, pandas as pd, draft2_analises as D, draft3_analises as D3
for m in (D, D3): importlib.reload(m)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
ETAPAS = {"treino": True, "avaliacao": True, "relatorio": True}
FILA = []   # (arquitetura, nome, argumentos, seed), na ordem de prioridade
for k, a in T.D3_QUEUE:
    if k == "alvo":
        FILA.append((a, T.target_name(a), T.D3_TARGETS[a], T.TARGET_SEED))
    else:
        FILA.append(("resnet18", T.d3_name(k, a), T.RECIPES["ST"] + T.D3_RECIPES[k], a))
T.queue_status([(a, n) for a, n, _, _ in FILA]);
"""),
    md("## A. Treino"),
    code("""
if ETAPAS["treino"]:
    for arch, nome, args, seed in FILA:
        T.train_run(arch, args, nome, seed, who=QUEM, dataset="cifar10")
    T.queue_status([(a, n) for a, n, _, _ in FILA]);
"""),
    md("## B. Avaliação: ASR, MS, GS e espectros"),
    code("""
SUBS24 = [d["name"] for d in T.done_runs("surrogate")]
SUBS_D3 = [d["name"] for d in T.done_runs("surrogate", "cifar10_d3")]
NOVOS_ALVOS = [a for a in T.D3_TARGETS if os.path.exists(T.dfile("runs", T.target_name(a), "DONE.json"))]
ALVOS = [a for a in T.ALL_TARGETS if os.path.exists(T.dfile("runs", T.target_name(a), "DONE.json"))] + NOVOS_ALVOS
print(f"{len(SUBS24)} substitutos originais | {len(SUBS_D3)} novos | alvos novos prontos: {NOVOS_ALVOS}")
if ETAPAS["avaliacao"]:
    if NOVOS_ALVOS:   # os 144 conjuntos ja salvos dos 24 substitutos, sem PGD novo
        T.run_attacks(SUBS24, NOVOS_ALVOS, dataset="cifar10", out=T.asr_tag() + "_d3alvos")
        T.run_ms_gs(SUBS24, NOVOS_ALVOS, dataset="cifar10")
    if SUBS_D3:
        T.run_attacks(SUBS_D3, ALVOS, dataset="cifar10", out=T.asr_tag() + "_d3")
        T.run_ms_gs(SUBS_D3, ALVOS, dataset="cifar10")
        D.run_espectros(SUBS_D3)
"""),
    md("## C. Relatório (regras fixadas antes de rodar)"),
    code("""
if ETAPAS["relatorio"]:
    R = os.path.join(T.ROOT, "results"); KEY = ["surrogate", "eps", "mode", "target"]
    ler = lambda f: pd.read_csv(f"{R}/{f}").drop_duplicates(KEY, keep="last") if os.path.exists(f"{R}/{f}") else pd.DataFrame(columns=KEY)
    tag = T.asr_tag()
    asr = pd.concat([ler(f"asr_{tag}.csv"), ler(f"asr_{tag}_tf.csv"), ler(f"asr_{tag}_d3alvos.csv"), ler(f"asr_{tag}_d3.csv")],
                    ignore_index=True).drop_duplicates(KEY, keep="last")
    mg, _ = T.run_ms_gs(SUBS24 + SUBS_D3, [], dataset="cifar10")
    esp = pd.read_csv(f"{R}/espectros_pert.csv")
    t1, tab1 = D3.r1_report(asr, mg, SUBS24)
    t2, tab2 = D3.r2_report(asr, esp, mg, SUBS24, SUBS_D3)
    t3, tab3 = D3.replicacao_novas(asr[asr.surrogate.isin(SUBS_D3)])
    for t, tab in ((t1, tab1), (t2, tab2)):
        print(t); display(tab.round(3))
    print(t3)
    acc = {d["name"]: 100 * d["final_test_acc"] for d in T.done_runs("all") + T.done_runs("all", "cifar10_d3")}
    txt = "\\n\\n".join([t1, tab1.round(3).to_string(index=False), t2, tab2.round(3).to_string(index=False), t3,
                         "acuracias: " + ", ".join(f"{n} {v:.2f}" for n, v in sorted(acc.items())
                                                   if n.startswith("d3-") or any(a in n for a in T.D3_TARGETS))])
    open(f"{R}/draft3_relatorio.txt", "w").write(txt + "\\n")
print("Pronto. Ambiente de execucao -> Desconectar e excluir o ambiente de execucao.")
"""),
]

# =====================================================================================================
# 16: figuras e numeros do Draft 3 (so CPU).
NOTEBOOKS["16_draft3_figuras.ipynb"] = [
    md("""
# 16 · Figuras e números do Draft 3 (só CPU)
Gera em `figuras/draft3/`: `d3_fig1_fatorial` (MixUp × RandAugment no alvo ResNet-50), `d3_fig2_lfr_fora_da_amostra`
(LFR e suavidade nos 12 substitutos novos) e `numeros_draft3.txt` (vereditos R1 e R2, replicação das receitas novas).
*Ambiente de execução → CPU*, *Executar tudo* (~1 min) e desconecte."""),
    code("""
TAS_ROOT = "/content/drive/MyDrive/CIn-DL/adv-transfer"
from google.colab import drive
drive.mount("/content/drive")
import os, sys
os.environ["TAS_ROOT"] = TAS_ROOT
os.makedirs("/content/tas_src", exist_ok=True)
"""),
    writefile("tas_colab.py"),
    writefile("paper_cifar10_asr.csv"),
    writefile("figuras_draft.py"),
    writefile("draft2_analises.py"),
    writefile("draft3_analises.py"),
    writefile("figuras_draft3.py"),
    code("""
sys.path.insert(0, "/content/tas_src")
import importlib, tas_colab as T, figuras_draft as F, draft2_analises as D, draft3_analises as D3, figuras_draft3 as G
for m in (T, F, D, D3, G): importlib.reload(m)
d = G.gerar_tudo()
print("Pronto. Ambiente de execucao -> Desconectar e excluir o ambiente de execucao.")
"""),
]

# =====================================================================================================
# 17: artifact versioning (CPU only). Checksums everything on Drive and uploads it to a private Hugging Face dataset.
NOTEBOOKS["17_artifacts_manifest_and_hf_upload.ipynb"] = [
    md("""
# 17 · Artifact manifest and Hugging Face upload (CPU only)
Versions the artifacts that do not fit in git. The small results are mirrored in the GitHub repository under `data/`.
1. **Manifest.** Computes the SHA-256 of every artifact in `TAS_ROOT` (trained models, per-epoch logs, results; figures
   are not versioned, notebook 21 regenerates them from the results)
   and writes `TAS_ROOT/MANIFEST.sha256` (`sha256sum -c` format) and `TAS_ROOT/runs_file_listing.json` (files of each run
   folder). Commit both to GitHub under `data/`; `audit/audit.py` then checks that the files in `data/` are byte-identical
   to the ones on Drive and that every finished run has its final checkpoint. **Run this notebook last** (after 20 and 21),
   so that the manifest and the upload include every model and result.
2. **Upload.** Stages the same files on the Colab disk and uploads them to the Hugging Face dataset repository (created
   private if it does not exist yet)
   (if the session drops, run the notebook again: files already on the Hub are not sent again).

Token: create a token of type **Write** (not read-only) at https://huggingface.co/settings/tokens and either add it as the Colab secret `HF_TOKEN`
(key icon in the left bar) or paste it when asked. The token is never written to disk or to the notebook.
*Runtime → CPU*, *Run all*. The first upload of the models (a few GB) takes 10 to 30 min."""),
    code("""
TAS_ROOT = "/content/drive/MyDrive/CIn-DL/adv-transfer"
HF_REPO_NAME = "cnn-vit-adversarial-transferability"   # dataset under the account that owns the token (created private if missing)
GITHUB_REPO = "https://github.com/pilotodeteste/cnn-vit-adversarial-transferability"
INCLUDE_ADVS = False   # adversarial examples (advs/) can be regenerated by notebook 04; True uploads them as well
UPLOAD = True          # False = manifest only
"""),
    code("""
from google.colab import drive
drive.mount("/content/drive")
import hashlib, json, os, shutil, time
os.chdir(TAS_ROOT)
SKIP = {"LOCK.json"}                       # runtime lock files (session owner), not artifacts
SUBDIRS = ["runs", "results"] + (["advs"] if INCLUDE_ADVS else [])   # figures: regenerated by notebook 21, not versioned
files = []
for sub in SUBDIRS:
    for base, dirs, names in os.walk(sub):
        dirs.sort()
        for n in sorted(names):
            if n in SKIP or n.endswith(".tmp") or n.startswith("ckpt"):
                continue
            files.append(os.path.join(base, n))
print(len(files), "files,", round(sum(os.path.getsize(f) for f in files) / 2**30, 2), "GiB")

def sha256(path, chunk=2**22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()

t0, lines = time.time(), []
for k, f in enumerate(files, 1):
    lines.append(f"{sha256(f)}  {f}")
    if k % 50 == 0:
        print(f"{k}/{len(files)} ({time.time() - t0:.0f} s)")
open("MANIFEST.sha256", "w").write("\\n".join(lines) + "\\n")
done = [f for f in files if f.endswith("DONE.json")]
print(f"MANIFEST.sha256: {len(lines)} entries, {len(done)} trained models -> commit it to GitHub as data/MANIFEST.sha256")
# file listing of every run folder (the audit uses it to check final checkpoints of models whose weights are not in git)
listing = {n: sorted(os.listdir(os.path.join("runs", n))) for n in sorted(os.listdir("runs"))
           if os.path.isdir(os.path.join("runs", n))}
json.dump(listing, open("runs_file_listing.json", "w"), indent=1)
print(f"runs_file_listing.json: {len(listing)} run folders -> commit it to GitHub as data/runs_file_listing.json")
"""),
    code("""
if UPLOAD:
    !pip -q install -U huggingface_hub
    from huggingface_hub import HfApi
    try:
        from google.colab import userdata
        token = userdata.get("HF_TOKEN")
    except Exception:
        from getpass import getpass
        token = getpass("Hugging Face write token: ")
    api = HfApi(token=token)
    me = api.whoami()
    role = me.get("auth", {}).get("accessToken", {}).get("role")
    print(f"Hugging Face user: {me['name']} | token role: {role}")
    if role == "read":
        raise SystemExit("This token is read-only: create a token of type Write and update the HF_TOKEN secret.")
    HF_REPO = f"{me['name']}/{HF_REPO_NAME}"
    api.create_repo(HF_REPO, repo_type="dataset", private=True, exist_ok=True)
    stage = "/content/hf_stage"                # local copy: upload_large_folder keeps its resume cache inside the folder
    for f in files + ["MANIFEST.sha256", "runs_file_listing.json"]:
        dst = os.path.join(stage, f)
        st = os.stat(f)                         # copy2 keeps mtime: same size and mtime = already staged
        if not (os.path.exists(dst) and os.path.getsize(dst) == st.st_size and int(os.path.getmtime(dst)) == int(st.st_mtime)):
            os.makedirs(os.path.dirname(dst) or stage, exist_ok=True)
            shutil.copy2(f, dst)
    card = f'''---
license: mit
pretty_name: CNN-to-ViT adversarial transferability artifacts
tags: [adversarial-examples, transferability, cifar10, vision-transformer]
configs:
- config_name: asr_cifar10
  default: true
  data_files:
  - split: test
    path: [results/asr_cifar10_test_passo2.csv, results/asr_cifar10_test_passo2_tf.csv,
           results/asr_cifar10_test_passo2_f2.csv, results/asr_cifar10_test_passo2_d3alvos.csv,
           results/asr_cifar10_test_passo2_d3.csv]
- config_name: asr_cifar10_nb20
  data_files: [{{split: test, path: results/asr_cifar10_test_passo2_d6.csv}}]
- config_name: asr_cifar10_mi_di_fgsm
  data_files: [{{split: test, path: [results/asr_cifar10_test_mifgsm.csv, results/asr_cifar10_test_difgsm.csv]}}]
- config_name: gs_cifar10
  data_files: [{{split: test, path: [results/gs_cifar10_test.csv, results/gs_cifar10_test_d6.csv]}}]
- config_name: gs_bands_cifar10
  data_files: [{{split: test, path: results/gs_bandas_cifar10_test.csv}}]
- config_name: ms_cifar10
  data_files: [{{split: test, path: results/ms_cifar10_test.csv}}]
- config_name: spectra_cifar10
  data_files: [{{split: test, path: results/espectros_pert.csv}}]
- config_name: asr_imagenet
  data_files: [{{split: validation, path: results/in_asr.csv}}]
- config_name: gs_imagenet
  data_files: [{{split: validation, path: results/in_gs.csv}}]
- config_name: ms_imagenet
  data_files: [{{split: validation, path: results/in_ms.csv}}]
- config_name: spectra_imagenet
  data_files: [{{split: validation, path: results/in_spectra.csv}}]
- config_name: clean_accuracy_imagenet
  data_files: [{{split: validation, path: results/in_clean.csv}}]
---
# CNN-to-ViT adversarial transferability: artifacts

Trained models and raw results of {GITHUB_REPO} (reproduction of Zhang et al., "Why Does Little Robustness
Help?", IEEE S&P 2024, on CIFAR-10, extended to CNN and ViT surrogates and targets).

| Path | Content |
|---|---|
| `runs/<model>/model-fin-model.pkl` | final weights of each of the {len(done)} trained models (`{{"model_state_dict": ...}}`) |
| `runs/<model>/DONE.json`, `metrics.csv`, `times.json` | training recipe, final accuracy, per-epoch log (the first target, `target-vgg16-s40`, predates `metrics.csv`; its `times.json` covers every epoch) |
| `results/` | attack success rates, smoothness, gradient similarity, spectra (also mirrored in the GitHub repo) |
| `MANIFEST.sha256` | SHA-256 of every file (`sha256sum -c MANIFEST.sha256`) |

The dataset viewer shows one table per config (`asr_cifar10`, `gs_cifar10`, `ms_cifar10`, `asr_imagenet`, ...). Files
left out of the configs (a superseded first attack run, ablations, measurements on training images) are still in
`results/`; the column meanings are in `data/README.md` of the GitHub repo.

Model names: `<recipe>-s<seed>` (ResNet-18 surrogates), `f2-*` (Phase 2: ViT-S/4 and AdamW ResNet-18 surrogates),
`d3-*` (Draft 3 recipes), `d6-*` (ViT corners and seeds 41/42 of the MixUp x RandAugment factorial), `abl-*`
(ablation), `target-<arch>-s40` (targets). Loading: `load_model` in `colab/src/tas_colab.py`. The `.pkl` files are
PyTorch pickles loaded with `torch.load(..., weights_only=False)`: load only files whose SHA-256 matches the manifest.

`results/in_*.csv` hold aggregate numbers of the ImageNet validation (17 pre-trained surrogates x 12 targets on 5,000
validation images). No ImageNet image is included. `results/qualitativo.npz` contains 6 CIFAR-10 test images
(Krizhevsky, 2009) used for the saliency figure; they keep the CIFAR-10 terms. The MIT license covers the code-derived
artifacts (weights, logs, results). Figures are not included: notebook 21 of the GitHub repo regenerates them from
`results/` on CPU.

Please cite Zhang et al. (IEEE S&P 2024) for the method being reproduced.
'''
    open(os.path.join(stage, "README.md"), "w").write(card)
    if hasattr(api, "upload_large_folder"):   # resumable (huggingface_hub 0.25+); missing in some releases
        api.upload_large_folder(repo_id=HF_REPO, repo_type="dataset", folder_path=stage)
    else:                                     # one commit; files already on the Hub are not sent again
        api.upload_folder(repo_id=HF_REPO, repo_type="dataset", folder_path=stage, ignore_patterns=[".cache/**"],
                          commit_message="Upload models, results and manifest")
    remote = set(api.list_repo_files(HF_REPO, repo_type="dataset"))
    missing = [f for f in files if f not in remote]
    print("remote files:", len(remote), "| missing:", missing[:10] if missing else "none")
    print(f"https://huggingface.co/datasets/{HF_REPO}")
"""),
]

# =====================================================================================================
# 18: ImageNet-scale validation with pre-trained 224 px models (Draft 4). Nothing is trained.
NOTEBOOKS["18_imagenet_pretrained_validation.ipynb"] = [
    md("""
# 18 · ImageNet-scale validation with pre-trained models (Draft 4)
Do the CIFAR-10 findings hold for real models at 224 px? **Nothing is trained**: 17 surrogates and 12 targets come
pre-trained from `timm` and from the Madry lab (adversarially trained ResNet-50s), chosen so that the training recipe
varies with the architecture fixed (ResNet-50 with and without MixUp/CutMix, with and without adversarial training;
ViT with SAM or with strong augmentation). Models, recipes and the four decision rules (I1–I4) are fixed in
`imagenet_scale.py` and in section 15 of `docs/problems_and_decisions.md` **before** running.

**Before running (once):**
1. With the Hugging Face account of the `HF_TOKEN` secret, open https://huggingface.co/datasets/ILSVRC/imagenet-1k
   and accept the terms (access is granted immediately). The notebook downloads the 14 validation shards (6.7 GB) once
   and keeps only 5,000 images (5 per class, 0.75 GB) in the Drive cache.
2. The `HF_TOKEN` secret must be visible to this notebook (key icon, *Notebook access*).

*Runtime → A100* (an L4 also works, about 2–3× slower; set `BS = 50`), *Run all*. Expected cost on an A100: ~4–6 h,
mostly attacks and smoothness. Every stage is resumable: if the session drops, run everything again and it continues
where it stopped. Adversarial images are not stored (0.75 GB per surrogate and eps); every target is evaluated on the fly."""),
    code("""
TAS_ROOT = "/content/drive/MyDrive/CIn-DL/adv-transfer"
STAGES = {
    "images": True,     # 5,000 validation images (download once, then from the Drive cache)
    "clean": True,      # top-1 of the 29 models vs the published values (stops if a model loads wrong) ~10 min
    "attacks": True,    # PGD from 17 surrogates x 3 eps, evaluated on 12 targets ~2-3 h
    "ms": True,         # smoothness of the 17 surrogates on 500 images ~1 h
    "gs": True,         # gradient similarity of the 17 x 12 pairs on 500 images ~20 min
    "report": True,     # rules I1-I4 -> results/in_relatorio.txt
}
BS = 100                # PGD batch (transformer surrogates use BS // 2); 50 on an L4
"""),
    code("""
from google.colab import drive
drive.mount("/content/drive")
import os, sys
os.environ["TAS_ROOT"] = TAS_ROOT
os.makedirs("/content/tas_src", exist_ok=True)
"""),
    writefile("tas_colab.py"),
    writefile("draft2_analises.py"),
    writefile("imagenet_scale.py"),
    code("""
!pip -q install -U timm huggingface_hub
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception:
    from getpass import getpass
    os.environ["HF_TOKEN"] = getpass("Hugging Face token: ")
sys.path.insert(0, "/content/tas_src")
import importlib, torch, tas_colab as T, imagenet_scale as IN
for m in (T, IN): importlib.reload(m)
torch.backends.cuda.matmul.allow_tf32 = True      # TF32 matmuls, as the convolutions already use by default
print("GPU:", T.gpu_name(), "| results in", T.ROOT)
"""),
    code("""
if STAGES["images"] or any(STAGES[k] for k in ("clean", "attacks", "ms", "gs")):
    X, Y = IN.imagenet_val(5, token=os.environ["HF_TOKEN"])
if STAGES["clean"]:
    display(IN.clean_check(X, Y).round(2))
"""),
    code("""
if STAGES["attacks"]:
    IN.run_attacks(X, Y, bs=BS)
"""),
    code("""
if STAGES["ms"]:
    display(IN.run_ms(X, Y).round(4))
if STAGES["gs"]:
    IN.run_gs(X, Y)
"""),
    code("""
if STAGES["report"]:
    txt, d = IN.report()
    print(txt)
print("Done. Runtime -> Disconnect and delete runtime.")
"""),
]

# =====================================================================================================
# 19: figuras e numeros do Draft 4 (so CPU).
NOTEBOOKS["19_draft4_figuras.ipynb"] = [
    md("""
# 19 · Figuras e números do Draft 4 (só CPU)
Lê os resultados do notebook 18 (`results/in_*.csv`) e gera em `figuras/draft4/`: `d4_fig1_escada_robustez` (I4),
`d4_fig2_mixup_gs` (I2), `d4_fig3_dois_fatores_lfr` (I1 e I3) e `numeros_draft4.txt` (vereditos e todos os números do
texto). *Ambiente de execução → CPU*, *Executar tudo* (~1 min) e desconecte."""),
    code("""
TAS_ROOT = "/content/drive/MyDrive/CIn-DL/adv-transfer"
from google.colab import drive
drive.mount("/content/drive")
import os, sys
os.environ["TAS_ROOT"] = TAS_ROOT
os.makedirs("/content/tas_src", exist_ok=True)
"""),
    writefile("tas_colab.py"),
    writefile("paper_cifar10_asr.csv"),
    writefile("figuras_draft.py"),
    writefile("draft2_analises.py"),
    writefile("imagenet_scale.py"),
    writefile("figuras_draft4.py"),
    writefile("posthoc_draft4.py"),
    code("""
sys.path.insert(0, "/content/tas_src")
import importlib, tas_colab as T, figuras_draft as F, imagenet_scale as IN, figuras_draft4 as G, posthoc_draft4 as PH
for m in (T, F, IN, G, PH): importlib.reload(m)
d = G.gerar_tudo()
print(PH.gerar(T.ddir("figuras", "draft4")))   # analises post hoc (LFR nos grupos, bootstrap de I1, permutacao de I2)
print("Pronto. Ambiente de execucao -> Desconectar e excluir o ambiente de execucao.")
"""),
]

# =====================================================================================================
# 20: experimentos de fortalecimento para o artigo (pos-Draft 5): fatorial com alvo ViT (R3) e seeds do fatorial (R4).
NOTEBOOKS["20_factorial_vit_and_seeds.ipynb"] = [
    md("""
# 20 · Strengthening the central claim: ViT factorial (R3) and seeds of the ResNet-50 factorial (R4)
The paper's central claim is that gradient similarity stops explaining transfer when the target is trained with MixUp.
Two weaknesses are attacked here, with rules fixed **before** training (`factorial_checks.py`; section 18 of
`docs/problems_and_decisions.md`):
- **R3:** the MixUp × RandAugment factorial was run only on a ResNet-50 target. Two ViT-S/4 targets complete the same
  factorial on a transformer (MixUp only; RandAugment only). The other two corners already exist.
- **R4:** the ResNet-50 factorial had one target per corner. Seeds 41 and 42 give three seeds per corner.

| Stage | What | Cost (A100) |
|---|---|---|
| **A. Training** | 2 ViT-S/4 targets, then 8 ResNet-50 targets (4 corners × seeds 41, 42), 200 epochs each, in priority order | ~12–14 GPU-h (~150 units) |
| **B. Evaluation** | ASR of the 24 surrogates' **saved** PGD sets on the new targets (no new attack) and gradient similarity | ~15 min |
| **C. Report** | rules R3 and R4 → `results/d6_relatorio.txt` (the figure is drawn by notebook 21) | CPU |

The queue is in priority order: the two ViT targets answer R3; then seed 41; then seed 42. If units run out, stop after
the ViT targets and seed 41 and report R4 as incomplete. **Runtime → A100**, *Run all*; if the session drops, *Run all*
again (training resumes from the checkpoint). Disconnect at the end of each session."""),
    *bootstrap(),
    writefile("factorial_checks.py"),
    code("""
import importlib, pandas as pd, factorial_checks as FC
importlib.reload(FC)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
STAGES = {"training": True, "evaluation": True, "report": True}
T.queue_status([(a, n) for a, n, _, _ in FC.QUEUE]);
"""),
    md("## A. Training"),
    code("""
if STAGES["training"]:
    for arch, name, args, seed in FC.QUEUE:
        T.train_run(arch, args, name, seed, who=QUEM, dataset="cifar10")
    T.queue_status([(a, n) for a, n, _, _ in FC.QUEUE]);
"""),
    md("## B. Evaluation (saved PGD sets, no new attack)"),
    code("""
if STAGES["evaluation"]:
    FC.evaluate()
"""),
    md("## C. Report (rules fixed before training)"),
    code("""
if STAGES["report"]:
    print(FC.report())
print("Done. Runtime -> Disconnect and delete runtime.")
"""),
]

# =====================================================================================================
# 21: figuras finais (relatorio final em portugues e versao IJCNN em ingles), no padrao IEEE. CPU.
NOTEBOOKS["21_final_figures.ipynb"] = [
    md("""
# 21 · Final figures (course report in Portuguese, IJCNN version in English)
Redraws the report figures in the IEEE style (`figuras_final.py`): drawn at the final column width (3.5 in or 7.16 in),
8/7 pt Times-like text, TrueType fonts (IEEE PDF eXpress rejects Type 3), colour plus marker shape, uncertainty as point +
interval. Reads only `results/`; nothing is trained or attacked. Output: `TAS_ROOT/figuras/final/pt/` (decimal comma) and
`TAS_ROOT/figuras/final/en/` (decimal point). **Runtime → CPU**, *Run all* (~3 min), disconnect."""),
    code("""
TAS_ROOT = "/content/drive/MyDrive/CIn-DL/adv-transfer"
from google.colab import drive
drive.mount("/content/drive")
import os, sys
os.environ["TAS_ROOT"] = TAS_ROOT
os.makedirs("/content/tas_src", exist_ok=True)
"""),
    writefile("tas_colab.py"),
    writefile("paper_cifar10_asr.csv"),
    writefile("figuras_draft.py"),
    writefile("draft2_analises.py"),
    writefile("figuras_draft2.py"),
    writefile("imagenet_scale.py"),
    writefile("factorial_checks.py"),
    writefile("figuras_final.py"),
    code("""
sys.path.insert(0, "/content/tas_src")
import subprocess
out = os.path.join(TAS_ROOT, "figuras", "final")
for lang in ("pt", "en"):
    subprocess.run([sys.executable, "/content/tas_src/figuras_final.py", out], check=True,
                   env=dict(os.environ, FIG_LANG=lang), cwd="/content/tas_src")
print("Done. Runtime -> Disconnect and delete runtime.")
"""),
]

if __name__ == "__main__":
    for fname, cells in NOTEBOOKS.items():
        with open(os.path.join(HERE, fname), "w", encoding="utf-8") as f:
            json.dump(nb(cells, gpu=fname not in CPU_NOTEBOOKS), f, ensure_ascii=False, indent=1)
        print("gerado", fname, f"({len(cells)} celulas)")
