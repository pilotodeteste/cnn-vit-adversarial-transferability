"""Relatorio completo do Draft 1 em Word (.docx), gerado no Colab a partir dos resultados no Drive.

Uso (notebook 12):  import relatorio_word as R; R.gerar(saida)
Precisa de: figuras ja geradas (figuras_draft.gerar_tudo), repositorio oficial corrigido (T.setup_repo, para instanciar as
arquiteturas e extrair camadas/filtros/parametros direto do codigo que treinou) e python-docx. Roda em CPU.
Todo numero vem dos CSV/JSON do Drive (via figuras_draft); o texto so formata. Arquiteturas: as tabelas de camadas sao
extraidas dos proprios modelos (hooks num lote 1x3x32x32), nao digitadas.
"""
import json
import os
import re

import numpy as np
import pandas as pd

import figuras_draft as F
import tas_colab as T

# ----------------------------------------------------------------------------- formatacao
def fmt(x, nd=2):
    """numero com virgula decimal"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def faixa(a, b, nd=2):
    return f"{fmt(a, nd)} a {fmt(b, nd)}"


class Doc:
    """Envelope fino sobre python-docx: estilos, titulos, paragrafos com **negrito**/*italico*, figuras e tabelas numeradas."""

    def __init__(self):
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml.ns import qn
        from docx.shared import Cm, Pt, RGBColor
        self.Cm, self.Pt, self.RGB, self.AL, self.qn = Cm, Pt, RGBColor, WD_ALIGN_PARAGRAPH, qn
        self.d = Document()
        self.nfig = 0
        self.ntab = 0
        st = self.d.styles["Normal"]
        st.font.name = "Times New Roman"
        st.font.size = Pt(11)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.line_spacing = 1.15
        for nome, tam in (("Title", 18), ("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)):
            h = self.d.styles[nome]
            h.font.name = "Times New Roman"
            h.font.size = Pt(tam)
            h.font.bold = True
            h.font.color.rgb = RGBColor(0, 0, 0)
            h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        for s in self.d.sections:
            s.page_height, s.page_width = Cm(29.7), Cm(21.0)
            s.left_margin = s.right_margin = Cm(2.5)
            s.top_margin = s.bottom_margin = Cm(2.2)

    # texto -----------------------------------------------------------------
    def _runs(self, p, texto, size=None, italic_all=False):
        for parte in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", texto):
            if not parte:
                continue
            if parte.startswith("**"):
                r = p.add_run(parte[2:-2]); r.bold = True
            elif parte.startswith("*"):
                r = p.add_run(parte[1:-1]); r.italic = True
            else:
                r = p.add_run(parte)
            if italic_all:
                r.italic = True
            if size:
                r.font.size = self.Pt(size)
        return p

    def h(self, texto, nivel=1):
        self.d.add_heading(texto, level=nivel)

    def p(self, texto, size=None, center=False, italic=False):
        par = self._runs(self.d.add_paragraph(), texto, size=size, italic_all=italic)
        par.alignment = self.AL.CENTER if center else self.AL.JUSTIFY
        return par

    def bullets(self, itens, size=None):
        for it in itens:
            self._runs(self.d.add_paragraph(style="List Bullet"), it, size=size)

    def numerada(self, itens):
        for it in itens:
            self._runs(self.d.add_paragraph(style="List Number"), it)

    def quebra(self):
        self.d.add_page_break()

    # figuras e tabelas -------------------------------------------------------
    def figura(self, caminho, legenda, largura_cm=15.0):
        if not os.path.exists(caminho):
            self.p(f"[figura ausente: {os.path.basename(caminho)}]", italic=True)
            return
        self.d.add_picture(caminho, width=self.Cm(largura_cm))
        self.d.paragraphs[-1].alignment = self.AL.CENTER
        self.nfig += 1
        cap = self._runs(self.d.add_paragraph(), f"**Figura {self.nfig}.** {legenda}", size=9)
        cap.alignment = self.AL.JUSTIFY
        return self.nfig

    def tabela(self, df, legenda, size=8, larguras=None, cab_cinza=True):
        """df: DataFrame (o indice nao entra; resete antes). Legenda acima, como no padrao academico."""
        from docx.oxml import OxmlElement
        self.ntab += 1
        cap = self._runs(self.d.add_paragraph(), f"**Tabela {self.ntab}.** {legenda}", size=9)
        cap.alignment = self.AL.JUSTIFY
        t = self.d.add_table(rows=1, cols=len(df.columns))
        t.style = "Table Grid"
        for j, c in enumerate(df.columns):
            cel = t.rows[0].cells[j]
            cel.text = ""
            r = cel.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = self.Pt(size)
            if cab_cinza:
                sh = OxmlElement("w:shd"); sh.set(self.qn("w:val"), "clear"); sh.set(self.qn("w:fill"), "E7E6E6")
                cel._tc.get_or_add_tcPr().append(sh)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for j, v in enumerate(row):
                cells[j].text = ""
                self._runs(cells[j].paragraphs[0], "" if v is None else str(v), size=size)
        if larguras:
            for j, w in enumerate(larguras):
                for row in t.rows:
                    row.cells[j].width = self.Cm(w)
        self.d.add_paragraph()
        return self.ntab

    def paisagem(self, ligar=True):
        from docx.enum.section import WD_ORIENT, WD_SECTION
        s = self.d.add_section(WD_SECTION.NEW_PAGE)
        w, h = self.Cm(21.0), self.Cm(29.7)
        s.orientation = WD_ORIENT.LANDSCAPE if ligar else WD_ORIENT.PORTRAIT
        s.page_width, s.page_height = (h, w) if ligar else (w, h)
        s.left_margin = s.right_margin = self.Cm(2.0 if ligar else 2.5)

    def sumario(self):
        """Campo de sumario do Word (atualiza ao abrir: o documento pede para atualizar os campos)."""
        from docx.oxml import OxmlElement
        par = self.d.add_paragraph()
        fld = OxmlElement("w:fldSimple")
        fld.set(self.qn("w:instr"), 'TOC \\o "1-2" \\h \\z \\u')
        r = OxmlElement("w:r"); tx = OxmlElement("w:t")
        tx.text = "Sumário: clique com o botão direito e escolha 'Atualizar campo'."
        r.append(tx); fld.append(r); par._p.append(fld)
        upd = OxmlElement("w:updateFields"); upd.set(self.qn("w:val"), "true")
        self.d.settings.element.append(upd)

    def salvar(self, caminho):
        self.d.save(caminho)


# ----------------------------------------------------------------------------- diagramas (substituem os TikZ do LaTeX)
def _diagramas(out, cond):
    plt = F._plt()
    from matplotlib.patches import FancyBboxPatch

    def caixa(ax, x, y, w, h, txt, cor):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02", fc=cor, ec="k", lw=0.7))
        ax.text(x, y, txt, ha="center", va="center", fontsize=7)

    def seta(ax, a, b, ls="-"):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.8, ls=ls))

    fig, ax = plt.subplots(figsize=(6.3, 2.4)); ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
    caixa(ax, 1.3, 3.0, 2.2, 0.9, "Substituto ResNet-18\n(caixa-branca)", "#dbe9f6")
    caixa(ax, 4.3, 3.0, 2.2, 0.9, "x + δ\nPGD, ε = 4/255", "#fde5cc")
    caixa(ax, 8.0, 3.55, 3.0, 0.75, f"Alvo CNN (caixa-preta)\n{cond['cnn']:.0f}% enganado", "#d9f2d9")
    caixa(ax, 8.0, 2.45, 3.0, 0.75, f"Alvo transformer\n{min(cond[t] for t in T.H1_ALVOS):.0f}–{max(cond[t] for t in T.H1_ALVOS):.0f}% enganado", "#f9d6d5")
    seta(ax, (2.4, 3.0), (3.2, 3.0)); seta(ax, (5.4, 3.1), (6.5, 3.5)); seta(ax, (5.4, 2.9), (6.5, 2.5))
    caixa(ax, 5.0, 0.8, 9.4, 1.1, "Pergunta: que propriedade do substituto governa a transferência? Suavidade (MS, curvatura da\n"
          "perda na entrada) ou similaridade (GS, cosseno entre os gradientes de entrada)? O modelo vale entre famílias?", "#eee4f4")
    seta(ax, (1.3, 2.55), (1.3, 1.35), ls="--")
    F._save(fig, out, "figw_setup")

    fig, ax = plt.subplots(figsize=(6.3, 4.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    caixa(ax, 5, 9.3, 7.0, 0.9, "8 receitas de treino: ST, MixUp, SAM, AT, IR, JR, SAM&IR, SAM&JR", "#dbe9f6")
    caixa(ax, 5, 7.9, 4.0, 0.9, "24 substitutos ResNet-18 (3 seeds, 200 épocas)", "#dbe9f6")
    caixa(ax, 1.25, 7.9, 2.1, 1.0, "GS: cosseno dos\ngradientes (par)", "#eee4f4")
    caixa(ax, 8.75, 7.9, 2.1, 1.0, "MS: autovalor da\nHessiana na entrada", "#eee4f4")
    caixa(ax, 5, 6.5, 6.6, 0.9, "PGD ℓ∞, 20 passos de 2/255, ε ∈ {4, 8, 16}/255, com e sem alvo", "#fde5cc")
    caixa(ax, 5, 5.1, 4.0, 0.9, "144 conjuntos adversariais (teste do CIFAR-10)", "#fde5cc")
    caixa(ax, 3.1, 3.6, 3.7, 1.0, "Reprodução: 4 alvos CNN\nResNet-50, VGG16, Inc-v3, DenseNet-121", "#d9f2d9")
    caixa(ax, 6.9, 3.6, 3.3, 1.0, "Extensão: ViT+tf, ViT+CNN,\nSwin+tf, ConvNeXt+tf", "#d9f2d9")
    caixa(ax, 5, 2.2, 4.0, 0.8, "ASR por (substituto, alvo, ε, modo)", "#e6e6e6")
    caixa(ax, 5, 0.8, 5.0, 0.9, "Regressão por (alvo, ε): ASR ~ −log MS + GS ($R^2_1$, $Q^2$)", "#eee4f4")
    for a, b in [((5, 8.85), (5, 8.35)), ((5, 7.45), (5, 6.95)), ((5, 6.05), (5, 5.55)), ((4.4, 4.65), (3.3, 4.1)),
                 ((5.6, 4.65), (6.7, 4.1)), ((3.3, 3.1), (4.4, 2.6)), ((6.7, 3.1), (5.6, 2.6)), ((5, 1.8), (5, 1.25)),
                 ((3.0, 7.9), (2.35, 7.9)), ((7.0, 7.9), (7.65, 7.9))]:
        seta(ax, a, b)
    for x0, x1 in ((0.5, 2.5), (9.5, 7.5)):          # GS e MS descem pelas laterais ate a regressao
        ax.plot([x0, x0], [7.4, 0.8], color="k", lw=0.8); seta(ax, (x0, 0.8), (x1, 0.8))
    F._save(fig, out, "figw_pipeline")


# ----------------------------------------------------------------------------- arquiteturas (extraidas do codigo)
def _conv_txt(c):
    k = c.kernel_size if isinstance(c.kernel_size, tuple) else (c.kernel_size, c.kernel_size)
    s = c.stride[0] if isinstance(c.stride, tuple) else c.stride
    dw = " dw" if c.groups > 1 and c.groups == c.in_channels else ""
    return f"{k[0]}×{k[1]}{('/' + str(s)) if s > 1 else ''}{dw}, {c.out_channels}"


def _convs(m):
    import torch.nn as nn
    return [_conv_txt(c) for c in m.modules() if isinstance(c, nn.Conv2d)]


def _detalhe(nome, m):
    """Descricao compacta de um bloco, com os filtros/kernels lidos do proprio modulo."""
    import torch.nn as nn
    tipo = type(m).__name__
    try:
        if tipo in ("BasicBlock", "Bottleneck") and hasattr(m, "shortcut"):
            principal = [_conv_txt(c) for n, c in m.named_modules() if isinstance(c, nn.Conv2d) and "shortcut" not in n]
            atalho = [_conv_txt(c) for n, c in m.named_modules() if isinstance(c, nn.Conv2d) and "shortcut" in n]
            return " → ".join(principal) + " | atalho: " + (", ".join(atalho) if atalho else "identidade")
        if tipo == "Bottleneck" and hasattr(m, "conv2"):         # DenseNet
            return " → ".join(_convs(m)) + " + concatenação"
        if tipo == "Sequential" and len(m) and type(m[0]).__name__ == "Bottleneck" and not hasattr(m[0], "shortcut"):
            c = _convs(m[0])
            return f"{len(m)} camadas × [BN-ReLU-{c[0]} → BN-ReLU-{c[1]}], cada uma concatenada às anteriores"
        if tipo == "Transition":
            return f"BN-ReLU-{_convs(m)[0]} → avgpool 2×2"
        if tipo == "BasicConv2d":
            return f"{_convs(m)[0]} (+BN+ReLU)"
        if tipo == "InceptionE":                                 # ramos que se bifurcam: nao da para listar os filhos em fila
            c = lambda n: _conv_txt(getattr(m, n).conv)
            return (f"{c('branch1x1')} ‖ {c('branch3x3_1')} → [{c('branch3x3_2a')} + {c('branch3x3_2b')}] ‖ "
                    f"{c('branch3x3stack_1')} → {c('branch3x3stack_2')} → [{c('branch3x3stack_3a')} + {c('branch3x3stack_3b')}] ‖ "
                    f"avgpool → {_conv_txt(m.branch_pool[1].conv)}  ([a + b] = ramos paralelos concatenados)")
        if tipo.startswith("Inception"):
            ramos = []
            for n, c in m.named_children():
                if isinstance(c, (nn.MaxPool2d, nn.AvgPool2d)):
                    ramos.append(f"{'max' if isinstance(c, nn.MaxPool2d) else 'avg'}pool")
                elif isinstance(c, nn.Sequential):
                    partes = ["avgpool" if isinstance(x, nn.AvgPool2d) else _conv_txt(x.conv) for x in c]
                    ramos.append(" → ".join(partes))
                else:
                    ramos.append(_conv_txt(c.conv))
            return " ‖ ".join(ramos)
        if tipo == "Block" and hasattr(m, "attn"):               # ViT (timm)
            return (f"LN → MHSA ({m.attn.num_heads} cabeças) → +res; LN → MLP {m.mlp.fc1.in_features}→"
                    f"{m.mlp.fc1.out_features}→{m.mlp.fc2.out_features} (GELU) → +res")
        if tipo == "SwinTransformerStage":
            b = m.blocks[0]
            ws = b.window_size[0] if isinstance(b.window_size, tuple) else b.window_size
            ds = "patch merging (2×2 → linear) + " if type(m.downsample).__name__ != "Identity" else ""
            return (f"{ds}{len(m.blocks)} blocos [LN → W-MSA/SW-MSA ({b.attn.num_heads} cabeças, janela {ws}×{ws}) → +res; "
                    f"LN → MLP {b.mlp.fc1.in_features}→{b.mlp.fc1.out_features} (GELU) → +res]")
        if tipo == "ConvNeXtStage":
            b = m.blocks[0]
            ds = ("LN + conv " + _convs(m.downsample)[0] + " + ") if len(_convs(m.downsample)) else ""
            return (f"{ds}{len(m.blocks)} blocos [{_conv_txt(b.conv_dw)} → LN → linear {b.mlp.fc1.in_features}→"
                    f"{b.mlp.fc1.out_features} (GELU) → {b.mlp.fc2.out_features} → escala → +res]")
        if tipo == "PatchEmbed":
            return f"conv {_convs(m)[0]} (patches) → tokens"
        if isinstance(m, nn.Conv2d):
            return f"conv {_conv_txt(m)}"
        if isinstance(m, nn.Linear):
            return f"linear {m.in_features}→{m.out_features}"
        if isinstance(m, (nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d)):
            return type(m).__name__
        if tipo == "Sequential" and len(_convs(m)):
            return " → ".join(_convs(m))
        if tipo in ("NormMlpClassifierHead", "ClassifierHead"):
            lin = [x for x in m.modules() if isinstance(x, nn.Linear)]
            return "pool global → " + ("LN → " if tipo == "NormMlpClassifierHead" else "") + \
                   (f"linear {lin[-1].in_features}→{lin[-1].out_features}" if lin else "")
    except Exception as e:                                     # nunca derruba o relatorio por um detalhe
        return f"{tipo} ({type(e).__name__})"
    return tipo


def _blocos(arch, net):
    """Lista (nome, modulo) dos blocos a mostrar, por familia."""
    import torch.nn as nn
    out = []
    if arch.startswith("resnet"):
        out += [("conv1", net.conv1)]
        for L in ("layer1", "layer2", "layer3", "layer4"):
            out += [(f"{L}.{i}", b) for i, b in enumerate(getattr(net, L))]
        out += [("linear", net.linear)]
    elif arch == "vgg16":
        out += [(f"features.{i}", m) for i, m in enumerate(net.features) if isinstance(m, (nn.Conv2d, nn.MaxPool2d))]
        out += [("classifier", net.classifier)]
    elif arch == "inceptionv3":
        out += [(n, m) for n, m in net.named_children() if n != "dropout"]
    elif arch == "densenet121":
        out += [(n, m) for n, m in net.named_children() if n != "bn"]
    elif arch.startswith("vit"):
        out += [("patch_embed", net.patch_embed)] + [(f"blocks.{i}", b) for i, b in enumerate(net.blocks)]
        out += [("norm", net.norm), ("head", net.head)]
    elif arch.startswith("swin"):
        out += [("patch_embed", net.patch_embed)] + [(f"layers.{i}", s) for i, s in enumerate(net.layers)]
        out += [("norm", net.norm), ("head", net.head)]
    elif arch.startswith("convnext"):
        out += [("stem", net.stem)] + [(f"stages.{i}", s) for i, s in enumerate(net.stages)] + [("head", net.head)]
    return out


def resumo_arquitetura(arch):
    """Instancia o modelo pelo nome (como o train.py oficial), roda 1x3x32x32 e devolve (DataFrame de blocos, n de
    parametros, n de camadas com pesos). Blocos repetidos consecutivos e iguais (ex.: 12 blocos do ViT) viram uma linha."""
    import torch
    import torch.nn as nn
    import models
    net = getattr(models, arch)(10).eval()
    blocos = _blocos(arch, net)
    shapes = {}
    hooks = [m.register_forward_hook(lambda mod, i, o, n=n: shapes.__setitem__(n, tuple((o[0] if isinstance(o, tuple) else o).shape[1:])))
             for n, m in blocos]
    with torch.no_grad():
        net(torch.zeros(1, 3, 32, 32))
    for h in hooks:
        h.remove()
    rows = []
    for n, m in blocos:
        rows.append({"bloco": n, "tipo": type(m).__name__, "detalhe": _detalhe(n, m),
                     "saída": "×".join(str(v) for v in shapes.get(n, ())) or "--",
                     "parâmetros": sum(p.numel() for p in m.parameters())})
    # agrupa repeticoes consecutivas identicas (mesmo tipo, detalhe e saida)
    agrup = []
    for r in rows:
        if agrup and (agrup[-1]["tipo"], agrup[-1]["detalhe"], agrup[-1]["saída"]) == (r["tipo"], r["detalhe"], r["saída"]):
            agrup[-1]["n"] += 1; agrup[-1]["parâmetros"] += r["parâmetros"]; agrup[-1]["fim"] = r["bloco"]
        else:
            agrup.append({**r, "n": 1, "fim": r["bloco"]})
    linhas = []
    for r in agrup:
        nome = r["bloco"] if r["n"] == 1 else f"{r['bloco']} … {r['fim']} ({r['n']}×)"
        linhas.append({"Bloco": nome, "Estrutura (kernel/passo, filtros)": r["detalhe"], "Saída": r["saída"],
                       "Parâmetros": f"{r['parâmetros']:,}".replace(",", ".")})
    total = sum(p.numel() for p in net.parameters())
    n_pesos = sum(1 for m in net.modules() if isinstance(m, (nn.Conv2d, nn.Linear)))
    return pd.DataFrame(linhas), total, n_pesos


ARQ_TEXTO = {
    "resnet18": ("ResNet-18 (substituto, 24 modelos)",
        "Variante CIFAR do repositório oficial (He et al.). Convolução inicial 3×3 com 64 filtros e passo 1, sem max-pooling, "
        "para preservar a resolução 32×32. Quatro estágios de 2 blocos residuais básicos (*BasicBlock*) com 64, 128, 256 e 512 "
        "filtros; o primeiro bloco dos estágios 2 a 4 reduz a resolução com passo 2 (32→16→8→4). Cada bloco tem **dois ramos**: "
        "o principal (conv 3×3 → BN → ReLU → conv 3×3 → BN) e o atalho (identidade, ou conv 1×1 com passo 2 + BN quando muda a "
        "dimensão); os dois são somados e passam por ReLU. Saída: *average pooling* 4×4 → vetor de 512 → camada linear 512→10. "
        "Convoluções sem viés; ativação ReLU; normalização BatchNorm."),
    "resnet50": ("ResNet-50 (alvo)",
        "Mesma variante CIFAR, com blocos *bottleneck* em [3, 4, 6, 3]: conv 1×1 (C) → conv 3×3 (C, passo 2 no primeiro bloco "
        "do estágio) → conv 1×1 (4C), cada uma com BN, ReLU após as duas primeiras e após a soma com o atalho. Larguras C = 64, "
        "128, 256 e 512, com saídas de 256, 512, 1024 e 2048 canais. Saída: *average pooling* 4×4 → linear 2048→10."),
    "vgg16": ("VGG16 (alvo)",
        "Treze convoluções 3×3 (padding 1) na configuração [64, 64, M, 128, 128, M, 256, 256, 256, M, 512, 512, 512, M, 512, "
        "512, 512, M], cada uma seguida de BatchNorm e ReLU; M = max-pooling 2×2 (cinco reduções, 32→1). Ramo único, sem "
        "atalhos. Diferença em relação à VGG original: o classificador é **uma única camada linear 512→10** (a original tem três "
        "camadas densas com dropout) e há BatchNorm em todas as convoluções."),
    "inceptionv3": ("Inception-v3 (alvo)",
        "Variante CIFAR do repositório. Tronco: convoluções 3×3 com 32, 32 e 64 filtros (padding 1), 1×1 com 80 e 3×3 com 192 "
        "sem padding (32→30), sem pooling inicial. Cada convolução (*BasicConv2d*) = conv sem viés → BN → ReLU. Os módulos "
        "Inception têm **3 ou 4 ramos paralelos concatenados** nos canais: InceptionA (Mixed_5b–5d: 1×1 ‖ 1×1→5×5 ‖ "
        "1×1→3×3→3×3 ‖ avgpool→conv), InceptionB (Mixed_6a, redução 30→14), InceptionC (Mixed_6b–6e, convoluções fatoradas "
        "1×7 e 7×1), InceptionD (Mixed_7a, redução 14→6) e InceptionE (Mixed_7b–7c, ramos que se bifurcam em 1×3 e 3×1). "
        "Saída: *pooling* global → Dropout2d (p = 0,5) → linear 2048→10. Diferença em relação ao original: no ramo de "
        "pooling do InceptionA a convolução é 3×3, e não 1×1."),
    "densenet121": ("DenseNet-121 (alvo)",
        "Variante CIFAR com taxa de crescimento 32: convolução inicial 3×3 com 64 filtros, sem pooling. Quatro blocos densos "
        "com 6, 12, 24 e 16 camadas; cada camada (*bottleneck*) faz BN→ReLU→conv 1×1 (128) → BN→ReLU→conv 3×3 (32) e "
        "**concatena** sua saída a todas as anteriores do bloco (conexões densas). Entre os blocos, transições "
        "BN→ReLU→conv 1×1 com compressão 0,5 → avgpool 2×2 (32→16→8→4). Canais: 64→256→128→512→256→1024→512→1024. Saída: "
        "BN→ReLU→avgpool 4×4 → linear 1024→10."),
    "vit_s4_tf": ("ViT-S/4 (alvos ViT+tf e ViT+CNN; mesma arquitetura)",
        "*Vision Transformer* Small adaptado a 32×32 (timm). *Patch embedding* por convolução 4×4 com passo 4 (3→384), que "
        "gera 8×8 = 64 *tokens*, mais um *token* de classe; embeddings de posição aprendidos. Doze blocos *pre-norm*, cada um "
        "com **dois ramos residuais**: LayerNorm → atenção multi-cabeça (6 cabeças de dimensão 64) → soma; LayerNorm → MLP "
        "384→1536→384 com GELU → soma. LayerNorm final e cabeça linear 384→10 sobre o *token* de classe. Sem dropout nem "
        "*drop-path*; atenção \"fundida\" desligada (precisa de derivada segunda para a suavidade)."),
    "swin_t2_tf": ("Swin-T/2 (alvo Swin+tf)",
        "*Swin Transformer* Tiny adaptado a 32×32 (timm): *patch embedding* 2×2 (3→96) → 16×16 *tokens*; quatro estágios com "
        "2, 2, 6 e 2 blocos, dimensões 96, 192, 384 e 768 e 3, 6, 12 e 24 cabeças. Cada bloco: LayerNorm → atenção em janelas "
        "locais 4×4 (alternando janelas deslocadas, *shifted windows*, com viés de posição relativa) → soma; LayerNorm → MLP "
        "4× com GELU → soma. Entre estágios, *patch merging* (concatena vizinhos 2×2 → linear) reduz a resolução 16→8→4→2; no "
        "último estágio a janela fica limitada ao tamanho do mapa. Saída: LayerNorm → *pooling* global → linear 768→10."),
    "convnext_n2_tf": ("ConvNeXt-Nano/2 (alvo de controle ConvNeXt+tf)",
        "CNN \"modernizada\" (timm): *stem* convolução 2×2 com passo 2 (3→80) + LayerNorm → 16×16; quatro estágios com 2, 2, 8 "
        "e 2 blocos e larguras 80, 160, 320 e 640, cada um começando por LayerNorm + convolução 2×2 com passo 2. Cada bloco: "
        "convolução *depthwise* 7×7 → LayerNorm → linear C→4C → GELU → linear 4C→C → escala aprendida (*layer scale*) → soma "
        "residual. Saída: *pooling* global → LayerNorm → linear 640→10. É uma CNN, mas com escolhas de projeto vindas dos "
        "transformers (patches, LayerNorm, GELU, kernel grande). **Observação da extração (Tabela a seguir):** com *stem* de "
        "passo 2, o timm mantém a redução também no primeiro estágio, e a resolução cai 32→16→8→4→2→1; os dois últimos "
        "estágios (10 dos 14 blocos, 96% dos parâmetros) operam em mapas 2×2 e 1×1, menores que o kernel 7×7. É uma causa "
        "provável do subajuste (82,8%, Seção 3.4), a confirmar com *stem* de passo 1."),
}
ARQ_ORDEM = ["resnet18", "resnet50", "vgg16", "inceptionv3", "densenet121", "vit_s4_tf", "swin_t2_tf", "convnext_n2_tf"]


# ----------------------------------------------------------------------------- numeros
def _numeros(d):
    cmp = F._cmp(d)
    reg = F._regs(d)
    regt = F._regs(d, "targeted")
    rob = F.robustez(d)
    from scipy.stats import spearmanr
    c1 = cmp.groupby(["mode", "eps", "target"]).apply(lambda g: spearmanr(g["mean"], g.asr_mean).correlation)
    c2 = cmp[(cmp["mode"] == "untargeted") & (cmp.eps == 4) & cmp.recipe.isin(["ST", "SAM", "MU_p0.9"])]
    piv = cmp.pivot_table(index=["mode", "eps", "target"], columns="recipe", values="mean")
    both = pd.concat([d["asr"], d["tf"]], ignore_index=True)
    both = both[both.target != "WHITE-BOX"]
    cond = {}
    for t in [*F.NEW]:
        cond[t] = both[(both.target == t) & (both["mode"] == "untargeted") & (both.eps == 4)].asr_cond.mean()
    cond["cnn"] = both[both.target.isin(T.TARGETS) & (both["mode"] == "untargeted") & (both.eps == 4)].asr_cond.mean()
    h1 = rob[rob.alvo.isin(T.H1_ALVOS)]
    acc_sub = pd.DataFrame([{"rec": T.recipe_of(r["name"]), "acc": 100 * r["final_test_acc"]} for r in d["runs"]])
    acc_sub["dif"] = acc_sub.apply(lambda r: r.acc - T.PAPER_CLEAN_ACC[r.rec], axis=1)
    return dict(cmp=cmp, reg=reg, regt=regt, rob=rob, c1=c1, c2=c2, piv=piv, cond=cond, h1=h1, acc_sub=acc_sub,
                mae=cmp.delta.abs().mean(), mae5=cmp[cmp.target != "resnet50"].delta.abs().mean(),
                mae_alvo=cmp.delta.abs().groupby(cmp.target).mean(), mae_modo=cmp.delta.abs().groupby(cmp["mode"]).mean(),
                mae_rec=cmp.delta.abs().groupby(cmp.recipe).mean(), vies_rec=cmp.groupby("recipe").delta.mean())


def _ablacao_at():
    """Resultado do notebook 09 (AT sem inicio aleatorio), se existir."""
    R = os.path.join(T.ROOT, "results")
    f_new, f_main = f"{R}/asr_cifar10_test_passo2_abl.csv", f"{R}/asr_cifar10_test_passo2.csv"
    if not (os.path.exists(f_new) and os.path.exists(f_main)):
        return None
    new = pd.read_csv(f_new).drop_duplicates(F.KEY, keep="last")
    main = pd.read_csv(f_main).drop_duplicates(F.KEY, keep="last")
    main = main[main.surrogate.map(T.recipe_of) == "AT_l2_0.03"]
    paper = pd.DataFrame(T.paper_asr(os.path.join(os.path.dirname(os.path.abspath(T.__file__)), "paper_cifar10_asr.csv")))
    paper = paper[paper.recipe == "AT_l2_0.03"].assign(eps=lambda x: x.eps.astype(int), asr_mean=lambda x: x.asr_mean.astype(float))
    A = main[main.target.isin(T.TARGETS)].groupby(["mode", "eps", "target"]).asr_paper.mean().rename("A")
    N = new[new.target.isin(T.TARGETS)].set_index(["mode", "eps", "target"]).asr_paper.rename("N")
    P = paper.set_index(["mode", "eps", "target"]).asr_mean.rename("P")
    t = pd.concat([A, N, P], axis=1).dropna()
    return {"shift": (t.N - t.A).mean(), "mae_A": (t.A - t.P).abs().mean(), "mae_N": (t.N - t.P).abs().mean(),
            "max_shift": (t.N - t.A).abs().max(), "n": len(t)}


# ----------------------------------------------------------------------------- relatorio
REFS = [
    "Y. Zhang, S. Hu, L. Y. Zhang, J. Shi, M. Li, X. Liu, W. Wan e H. Jin. Why does little robustness help? A further step towards understanding adversarial transferability. IEEE Symposium on Security and Privacy (S&P), 2024.",
    "A. Demontis et al. Why do adversarial attacks transfer? Explaining transferability of evasion and poisoning attacks. USENIX Security Symposium, 2019.",
    "M. Gubri, M. Cordy, M. Papadakis, Y. Le Traon e K. Sen. LGV: Boosting adversarial example transferability from large geometric vicinity. ECCV, 2022.",
    "K. Simonyan, A. Vedaldi e A. Zisserman. Deep inside convolutional networks: Visualising image classification models and saliency maps. ICLR Workshop, 2014.",
    "P. Foret, A. Kleiner, H. Mobahi e B. Neyshabur. Sharpness-aware minimization for efficiently improving generalization. ICLR, 2021.",
    "A. S. Ross e F. Doshi-Velez. Improving the adversarial robustness and interpretability of deep neural networks by regularizing their input gradients. AAAI, 2018.",
    "J. Hoffman, D. A. Roberts e S. Yaida. Robust learning with Jacobian regularization. arXiv:1908.02729, 2019.",
    "H. Zhang, M. Cisse, Y. N. Dauphin e D. Lopez-Paz. mixup: Beyond empirical risk minimization. ICLR, 2018.",
    "A. Madry, A. Makelov, L. Schmidt, D. Tsipras e A. Vladu. Towards deep learning models resistant to adversarial attacks. ICLR, 2018.",
    "A. Dosovitskiy et al. An image is worth 16x16 words: Transformers for image recognition at scale. ICLR, 2021.",
    "Z. Liu et al. Swin Transformer: Hierarchical vision transformer using shifted windows. ICCV, 2021.",
    "Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell e S. Xie. A ConvNet for the 2020s. CVPR, 2022.",
    "K. Mahmood, R. Mahmood e M. van Dijk. On the robustness of vision transformers to adversarial examples. ICCV, 2021.",
    "K. He, X. Zhang, S. Ren e J. Sun. Deep residual learning for image recognition. CVPR, 2016.",
    "K. Simonyan e A. Zisserman. Very deep convolutional networks for large-scale image recognition. ICLR, 2015.",
    "C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens e Z. Wojna. Rethinking the Inception architecture for computer vision. CVPR, 2016.",
    "G. Huang, Z. Liu, L. van der Maaten e K. Q. Weinberger. Densely connected convolutional networks. CVPR, 2017.",
    "I. Loshchilov e F. Hutter. Decoupled weight decay regularization. ICLR, 2019.",
    "E. D. Cubuk, B. Zoph, J. Shlens e Q. V. Le. RandAugment: Practical automated data augmentation with a reduced search space. CVPR Workshops, 2020.",
    "A. Krizhevsky. Learning multiple layers of features from tiny images. Relatório técnico, Universidade de Toronto, 2009.",
    "S. Krishna et al. The disagreement problem in explainable machine learning: A practitioner's perspective. arXiv:2202.01602, 2022.",
    "J. Yang et al. MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. Scientific Data, 10, 2023.",
]

BUGS = [
    ("B1", "train.py", "`if not args.sam` sem dois-pontos", "SyntaxError: o script publicado não executa", "acrescentar ':'"),
    ("B2", "train.py", "importa `trade_loss`, que não existe no repositório", "ImportError", "remover (TRADES não é usado no artigo)"),
    ("B3", "train.py", "lê `args.wsam`, `args.constant` e `args.setting_lr`, nunca declarados", "AttributeError", "declarar com padrão desligado"),
    ("B4", "train.py", "`scheduler.step()` removido num commit posterior ao primeiro envio", "LR constante (0,1), ou ZERO o treino inteiro com --warm-up", "restaurar a chamada a cada época"),
    ("B5", "train.py", "`except Exception: print(e)` no fim", "qualquer erro termina com código 0 (treino quebrado parece concluído)", "relançar a exceção"),
    ("B6", "train.py", "MixUp sem regularização compara rótulo suave [B,10] com predição [B]", "RuntimeError na 1ª iteração", "converter o rótulo suave em classe"),
    ("B7", "train.py", "compara com 'imagenette', mas o argparse aceita 'imagenett'", "AssertionError no Imagenette", "corrigir o nome"),
    ("B8", "models/__init__.py", "`from .IFP import *`, mas IFP.py não existe", "`import models` falha (treino e ataque)", "remover a linha"),
]

MEMORIAL = [
    ("O código oficial roda como publicado?", "Não executa: erro de sintaxe, módulos ausentes, argumentos não declarados e, pior, o scheduler removido (LR zero com warm-up).",
     "8 correções mínimas (B1–B8), cada uma casando exatamente um trecho e verificada em CPU antes de treinar.", "Resolvida"),
    ("Qual a norma e o ε do treino adversarial (AT)?", "O artigo não diz; o README usa ℓ2 com 0,5; o apêndice lista ε ∈ {0,01; 0,03; …} e a acurácia limpa do AT (94,30%) é quase igual à do ST.",
     "ℓ2 com ε = 0,03 e 10 passos de 0,0075 (D1). Conferido depois no código e no script de ataque.", "Resolvida"),
    ("O que é o 'τ' das tabelas?", "As tabelas indexam hiperparâmetros por posição na lista.", "τ = posição: MixUp τ = 5 → p = 0,9 (D2); acurácia limpa bate (95,97% contra 96,13%).", "Resolvida"),
    ("λ do IR e do JR: artigo ou README?", "Artigo: IR 0,5 e JR 1e-4; README: 0,1 e 0,05.", "Valores do artigo (D3); a acurácia limpa de IR (93,20%) e JR (94,53%) bate com o apêndice.", "Resolvida"),
    ("Qual o passo do PGD para ε = 4 e 16?", "O script oficial só tem ε = 8 (20 passos de 2/255).", "Ablação no VGG16: passo fixo 2/255 deu erro médio 2,26 p.p. contra 3,55 com ε/4; adotado 2/255 (D4).", "Resolvida com evidência"),
    ("Como o código define a ASR?", "O script oficial conta como sucesso imagens que o alvo já erra sem ataque.", "Reportamos a ASR do código (comparável ao artigo), a ASR condicional e a Def. 3 do artigo (D5, D15).", "Resolvida"),
    ("Qual autovalor é o 'dominante'? Em quantas imagens?", "Artigo: 'dominante'; README: maior módulo (LM); notebook oficial: maior algébrico (LA).", "Em redes ReLU a Hessiana na entrada é semidefinida positiva e LA = LM; usamos −log MS, 1000 imagens fixas (D6).", "Resolvida (CNN); pendente (ViT)"),
    ("Medir MS e GS no treino ou no teste?", "O texto fala em amostras do treino; o notebook oficial usa o teste. No treino a perda ≈ 0 e o MS do ST cai de ~300 para ~1.", "Teste, como o código que gerou os números (D14).", "Resolvida com evidência"),
    ("As fórmulas de IR/JR do código batem com as do artigo?", "O código soma a perda no lote e aplica a norma do gradiente do lote inteiro (λ efetivo ≈ λ/√B no IR, λ/(2B) sobre ‖J‖² no JR).", "Manter o código oficial e declarar a diferença (D16).", "Resolvida (declarada)"),
    ("O MixUp do código é o padrão?", "O código mistura cada imagem até duas vezes (num_mix = 2).", "Manter o código e declarar (D17).", "Resolvida (declarada)"),
    ("Seed, weight decay, checkpoint e receita dos alvos não informados", "Lacunas do artigo.", "Seed dos alvos 40 (script oficial), substitutos 0–2, weight decay 1e-4 (padrão), checkpoint final (o 'melhor' é escolhido no teste), alvos com a receita ST (D7–D12).", "Resolvida"),
    ("Por que o AT transfere ~9,6 p.p. acima do artigo?", "Desvio sistemático (seeds estáveis). ε, norma, passos, ataque, checkpoint e GS (0,137 contra 0,139) conferem.",
     "Hipótese do início aleatório do torchattacks antigo testada com um AT sem início aleatório: mudança de −0,37 p.p. → descartada.", "Em aberto (limitação)"),
    ("Por que o ResNet-50 é mais vulnerável aqui (critério C2 falha)?", "A GS dos substitutos ST, SAM e SAM&JR com o ResNet-50 é maior que com os outros alvos.", "Registrado como desvio; não afeta as ordens nem o modelo de dois fatores.", "Parcialmente explicada"),
    ("Por que a correlação com a acurácia limpa diverge do artigo?", "Com 8 receitas, acurácia e receita ficam confundidas (IR e SAM&IR têm a menor acurácia e ASR alta).", "Declarado; o artigo tem dezenas de modelos (D10).", "Explicada"),
    ("Que receita usar nos alvos transformer?", "ViT não treina com SGD lr 0,1; o LabelSmoothingLoss oficial não aceita rótulos suaves do MixUp.", "AdamW lr 5e-4 (1e-3 arrisca divergir sem gradient clipping), RandAugment + MixUp 0,5, TF32 nas matmuls; benchmark curto antes (X1–X3).", "Resolvida"),
    ("O controle ConvNeXt separa arquitetura de receita?", "Subajustou (82,8%, treino ≈ teste) e já é uma CNN 'modernizada'. A extração das camadas mostra que, com stem de passo 2, o timm reduz a resolução até 1×1: os 10 últimos blocos operam em mapas 2×2 e 1×1, menores que o kernel 7×7.", "Inconclusivo; proposta: alvo ResNet-50 com a receita de transformer (~1,2 GPU-h) e/ou ConvNeXt com stem de passo 1.", "Em aberto"),
    ("Como medir a suavidade num substituto ViT?", "No ViT a Hessiana não é semidefinida: LA e LM diferem 13% em média; a iteração de potência não convergiu em 1 de 20 amostras.", "Proposta: LM pelo Lanczos oficial, LA como análise de sensibilidade. Decidir antes da Fase 2.", "Em aberto"),
    ("O R² alto significa que o modelo prevê?", "Validação cruzada deixando uma receita de fora dá Q² negativo em vários casos (mediana −0,03 nas células da H1).", "Reportado como 'explicar não é prever'; Q² passa a ser critério adicional nas próximas fases.", "Em aberto (metodológica)"),
]

PERGUNTAS = [
    "A regra da H1 usa o R² dentro da amostra, como o artigo. Devemos adotar o Q² (validação cruzada por receita) como critério principal nas próximas fases?",
    "Para uma publicação, basta CIFAR-10 em 32 px com modelos treinados do zero, ou é importante incluir modelos pré-treinados em 224 px (por exemplo, Imagenette)?",
    "O desvio do AT (+9,6 p.p.) continua sem explicação depois das verificações. Vale contatar os autores?",
    "O ConvNeXt subajustou com a receita de transformer. Retreinar com outra receita ou substituí-lo pelo controle ResNet-50 + receita de transformer?",
    "No ViT, que definição de suavidade adotar como principal: maior módulo (LM) ou maior algébrico (LA)?",
    "Qual conferência ou revista o senhor recomenda como alvo para a versão final?",
]


def gerar(saida=None):
    fig_dir = os.path.join(T.ROOT, "figuras")
    saida = saida or os.path.join(fig_dir, "Draft1_relatorio_completo.docx")
    d = F.load()
    N = _numeros(d)
    at = _ablacao_at()
    _diagramas(fig_dir, N["cond"])
    fg = lambda n: os.path.join(fig_dir, f"{n}.png")
    D = Doc()
    cmp, reg, rob, h1, cond = N["cmp"], N["reg"], N["rob"], N["h1"], N["cond"]
    reg_cnn, reg_new = reg[reg.alvo.isin(T.TARGETS)], reg[reg.alvo.isin(F.NEW)]
    tf2 = rob[rob.alvo.isin(["vit_s4_tf", "swin_t2_tf"])]
    cnn4 = rob[rob.alvo.isin(T.TARGETS) & (rob.eps == 4)]
    gs = d["mg"]
    gs_cnn = gs[[f"gs_{t}" for t in T.TARGETS]].mean(axis=1).groupby(gs.recipe).mean()
    gs_new = gs[[f"gs_{t}" for t in F.NEW]].mean(axis=1).groupby(gs.recipe).mean()
    targets = d["targets"]
    acc_t = lambda a: 100 * targets[a]["final_test_acc"] if a in targets else np.nan

    # ---- capa
    D.d.add_heading("Transferibilidade adversarial de CNNs para Vision Transformers: a suavidade do substituto explica "
                    "mais que a similaridade de gradientes", level=0)
    D.p("**Draft 1: relatório técnico completo, com solução proposta, metodologia, experimentos, resultados e discussão**", center=True)
    D.p("Edson Gonçalves dos Santos Junior (egsj2@cin.ufpe.br)", center=True)
    D.p("Deep Learning, Centro de Informática, Universidade Federal de Pernambuco. Prof. Cleber Zanchettin", center=True)
    D.p("Anexos: A. Memorial de dúvidas; B. Notebooks e reprodutibilidade", center=True, italic=True)
    D.sumario()
    D.quebra()

    # ---- resumo
    D.h("Resumo", 1)
    D.p("Ataques por transferência (*transfer-based attacks*) geram exemplos adversariais num modelo substituto (*surrogate*) "
        "e enganam modelos em caixa-preta (*black-box*). Zhang et al. [1] explicam a transferibilidade entre CNNs por dois "
        "fatores do substituto: a **suavidade** do *loss landscape* na entrada (autovalor dominante da Hessiana, MS) e a "
        "**similaridade de gradientes** com o alvo (GS). Este relatório descreve (i) a replicação desse experimento no "
        "CIFAR-10 com o código oficial, após oito correções mínimas, com 24 substitutos ResNet-18 (8 receitas × 3 seeds) e "
        f"4 alvos CNN; e (ii) a primeira fase da extensão a alvos *Vision Transformer*, Swin e ConvNeXt. A replicação "
        f"reproduz as ordens entre receitas e o poder explicativo do modelo: R² de {faixa(reg_cnn.R2_1.min(), reg_cnn.R2_1.max())} "
        f"contra 0,77 a 0,92 publicados, com erro médio de {fmt(N['mae'])} p.p. na taxa de sucesso do ataque (ASR). Entre "
        f"famílias o R² se mantém (mediana {fmt(h1['R2_1 (24)'].median(), 3)}), mas o peso dos fatores se inverte: nos "
        f"transformers treinados com a receita usual de transformer, a suavidade sozinha explica até "
        f"{fmt(100 * tf2['R2 so suav.'].max(), 0)}% da variância e a similaridade de gradientes no máximo "
        f"{fmt(100 * tf2['R2 so GS'].max(), 0)}%. Uma validação cruzada que deixa uma receita de fora mostra o limite dessa "
        f"evidência (Q² mediano {fmt(h1['Q2 deixa-1-receita'].median())}): o modelo descreve as receitas observadas, mas não "
        "prevê com segurança uma receita nova.")
    D.p("**Palavras-chave:** transferibilidade adversarial, ataques por transferência, modelo substituto, suavidade, "
        "alinhamento de gradientes, Vision Transformers, reprodutibilidade.")

    # ---- 1 solucao proposta
    D.h("1. Solução proposta", 1)
    D.h("1.1 O problema em uma frase", 2)
    D.p("Exemplos adversariais gerados num substituto transferem para modelos em caixa-preta **e** Zhang et al. [1] explicam "
        "essa transferibilidade entre CNNs pela suavidade do substituto e pela similaridade de gradientes com o alvo, "
        "**mas** esse modelo nunca foi testado entre famílias de arquitetura, nas quais a transferibilidade cai muito "
        "(Figura 1). **Portanto**, replicamos o experimento do artigo e o estendemos a alvos transformer, para medir se os "
        "dois fatores continuam explicando a transferência e qual deles pesa mais.")
    D.figura(fg("figw_setup"), f"O mesmo exemplo adversarial que engana {fmt(cond['cnn'], 0)}% das imagens de uma CNN engana "
             f"só {fmt(min(cond['vit_s4_tf'], cond['vit_s4_cnn'], cond['swin_t2_tf']), 0)}–"
             f"{fmt(max(cond['vit_s4_tf'], cond['vit_s4_cnn'], cond['swin_t2_tf']), 0)}% num transformer (ASR condicional sem "
             "alvo, ε = 4/255, média dos 24 substitutos). A pergunta é quais propriedades do substituto explicam essa diferença.")
    D.h("1.2 Artigo base: dois fatores do substituto", 2)
    D.p("O artigo modela a transferibilidade por duas propriedades do substituto f_s. A **suavidade** (*model smoothness*) é a "
        "curvatura do *loss landscape* em torno da entrada: MS = E_x[λ_max(∇²_x ℓ(f_s(x), y))]; menor MS significa substituto "
        "mais suave. A **similaridade de gradientes** (*gradient similarity*) com o alvo f_t é GS = E_x[cos(∇_x ℓ(f_s(x), y), "
        "∇_x ℓ(f_t(x), y))]. O gradiente da perda na entrada é o mapa de saliência de Simonyan et al. [4], então a GS mede se "
        "os dois modelos \"olham\" para os mesmos pixels. A evidência central do artigo (sua Tab. VI) é uma regressão linear, "
        "por alvo e orçamento ε, da ASR sobre −log MS e GS, com R²₁ entre 0,77 e 0,92. Receitas que favorecem mínimos planos "
        "(*flat minima*) e somam à perda um termo de suavização aumentam a ASR: SAM [5] e penalidades sobre a norma do "
        "gradiente de entrada (IR [6]) ou do Jacobiano (JR [7]), análogas à regularização L2, mas no espaço da entrada. O "
        "MixUp [8], que treina com rótulos suaves, reduz a similaridade e a ASR. A visão continua a linha que associa a "
        "transferibilidade ao alinhamento de gradientes e à complexidade do substituto [2] e à planicidade da região em que "
        "ele converge [3].")
    D.h("1.3 Lacunas e hipóteses", 2)
    D.p("Os experimentos controlados do artigo usam só CNNs como substitutos e alvos, embora a lacuna de transferibilidade "
        "entre arquiteturas (*transfer gap*) seja o caso mais difícil na prática [13]. Os autores conjecturam que a baixa "
        "transferibilidade de ViTs vem da receita de treino, mas comparam *checkpoints* públicos em que pré-treino, "
        "*augmentation* e otimizador mudam juntos. Hipóteses:")
    D.bullets(["**H1:** o modelo de dois fatores mantém R² comparável ao publicado também entre famílias (CNN→ViT e ViT→CNN).",
               "**H2:** num ViT treinado do zero, remover a *augmentation* forte aumenta a similaridade e a ASR, e o SAM aumenta a suavidade.",
               "**H3:** a ordem SAM > ST > MixUp e o poder explicativo se mantêm em histopatologia (PathMNIST [22])."])
    D.p("Este draft cobre a replicação e a H1 no sentido CNN→transformer; H2 e H3 vêm nas próximas entregas.")
    D.h("1.4 Solução: replicação fiel e extensão controlada", 2)
    D.p("**Replicação.** Refazemos o experimento com o código oficial (github.com/CGCL-codes/TransferAttackSurrogates, *commit* "
        "6fed370), alterando só o necessário para ele rodar (Seção 2.7). Resolvemos as ambiguidades do texto pelos *scripts* "
        "oficiais e documentamos cada decisão (Anexo A). **Extensão controlada.** Reaproveitamos os 144 conjuntos "
        "adversariais dos 24 substitutos e os avaliamos em alvos de outra família, treinados do zero no mesmo protocolo. O "
        "ViT é treinado com duas receitas, e uma CNN moderna (ConvNeXt) recebe a receita de transformer, para separar "
        "arquitetura de receita (Figura 2).")
    D.figura(fg("figw_pipeline"), "Gerar os ataques uma vez por substituto e reaproveitá-los em todos os alvos isola o efeito "
             "do alvo. MS depende só do substituto e GS do par substituto-alvo; a regressão testa se os dois explicam a ASR.")
    D.p("**Critérios fixados antes de rodar.** Replicação: (C1) correlação de Spearman ≥ 0,8 entre a ASR por receita "
        "reproduzida e a publicada, em cada (modo, ε, alvo); (C2) |Δ| ≤ 5 p.p. para ST, SAM e MixUp sem alvo em ε = 4; (C3) "
        "ordens SAM > ST > MixUp e SAM&JR ≥ SAM. H1: nas 9 células sem alvo (3 alvos transformer × 3 ε), **apoiada** se a "
        "mediana de R²₁ ≥ 0,75 e nenhuma célula < 0,60; **refutada** se a mediana < 0,50; inconclusiva nos demais casos.")

    # ---- 2 metodologia
    D.h("2. Metodologia detalhada", 1)
    D.h("2.1 Dados e pré-processamento", 2)
    D.p("CIFAR-10 [20]: 50 mil imagens de treino e 10 mil de teste, 32×32×3, 10 classes. A normalização (média 0,4914, "
        "0,4822, 0,4465; desvio 0,2471, 0,2435, 0,2616) fica num invólucro (*WrapModel*) dentro do modelo, então todo modelo "
        "recebe imagens em [0, 1] e os ataques operam nesse espaço. *Augmentation* de treino: *random crop* 32×32 com "
        "*padding* 4 e *flip* horizontal; as receitas MixUp e de transformer acrescentam o que está na Seção 2.3. Os ataques "
        "usam o teste inteiro; MS e GS usam 1000 imagens fixas do teste (sorteadas com seed 0), as mesmas para todos os modelos.")
    D.h("2.2 Arquiteturas", 2)
    D.p("Todas as redes recebem 32×32 e terminam numa camada linear com 10 saídas. As CNNs são as variantes CIFAR do repositório "
        "oficial (sem a redução agressiva de resolução das versões ImageNet); ViT, Swin e ConvNeXt foram adaptados a 32×32 "
        "com a biblioteca timm e treinados do zero, sem *dropout* nem *drop-path*, para que toda a regularização venha da "
        "receita. As tabelas de camadas abaixo foram **extraídas dos próprios modelos** (instanciados pelo nome, como no "
        "treino, e executados num lote 1×3×32×32); \"k×k/s, C\" indica kernel k×k, passo s e C filtros; \"dw\" indica "
        "convolução *depthwise*; a coluna Saída mostra o formato sem o lote (CNN: canais×altura×largura; ViT: tokens×dimensão; "
        "Swin: altura×largura×canais).")
    resumo = []
    for arch in ARQ_ORDEM:
        titulo, texto = ARQ_TEXTO[arch]
        D.h(f"2.2.{ARQ_ORDEM.index(arch) + 1} {titulo}", 3)
        D.p(texto)
        try:
            tab, total, npesos = resumo_arquitetura(arch)
            resumo.append({"Modelo": titulo.split(" (")[0], "Parâmetros": f"{total / 1e6:.1f} M".replace(".", ","),
                           "Camadas com pesos (conv + linear)": npesos})
            D.tabela(tab, f"Blocos do {titulo.split(' (')[0]} ({total / 1e6:.2f} M parâmetros; {npesos} camadas convolucionais "
                     "ou lineares).".replace(".", ",", 1), size=7, larguras=[3.2, 8.4, 2.4, 2.0])
        except Exception as e:
            D.p(f"[tabela de camadas indisponível: {type(e).__name__}: {e}]", italic=True)
    ativ = {"ResNet-18": "ReLU / BatchNorm / soma residual", "ResNet-50": "ReLU / BatchNorm / soma residual",
            "VGG16": "ReLU / BatchNorm / ramo único", "Inception-v3": "ReLU / BatchNorm / ramos paralelos concatenados",
            "DenseNet-121": "ReLU / BatchNorm / concatenação densa", "ViT-S/4": "GELU / LayerNorm / soma residual + atenção global",
            "Swin-T/2": "GELU / LayerNorm / soma residual + atenção em janelas", "ConvNeXt-Nano/2": "GELU / LayerNorm / soma residual"}
    if resumo:
        rs = pd.DataFrame(resumo)
        rs["Ativação / normalização / ramos"] = rs.Modelo.map(ativ)
        D.tabela(rs, "Resumo das arquiteturas: tamanho, profundidade e tipo de ativação, normalização e ramificação.", size=8)

    D.h("2.3 Receitas de treino e hiperparâmetros", 2)
    D.p("Os substitutos usam o protocolo do artigo; as receitas mudam uma coisa de cada vez (Tabelas a seguir). Os valores são "
        "os em negrito do apêndice do artigo; onde o artigo é omisso, usamos o padrão do código (Anexo A).")
    D.tabela(pd.DataFrame([
        ("Arquitetura", "ResNet-18 (variante CIFAR)"), ("Otimizador", "SGD, momento 0,9, weight decay 1e-4"),
        ("Taxa de aprendizado", "0,1; warm-up linear de 10 épocas (LR = 0 na época 0) + cosseno até 0"),
        ("Épocas / batch", "200 / 128"), ("Perda", "entropia cruzada (rótulos suaves no MixUp)"),
        ("Augmentation", "random crop 32 (padding 4) + flip horizontal"), ("Seeds", "0, 1, 2 (24 modelos)"),
        ("Checkpoint avaliado", "modelo da última época (o 'melhor' do código é escolhido no teste)")],
        columns=["Item", "Valor"]), "Protocolo comum de treino dos substitutos.", size=8, larguras=[4.5, 11.5])
    D.tabela(pd.DataFrame([
        ("ST", "treino padrão", "nenhum"),
        ("SAM", "Sharpness-Aware Minimization [5] (base SGD): sobe ρ na direção do gradiente e atualiza no ponto perturbado", "ρ = 0,1"),
        ("MixUp", "mistura pares de imagens e rótulos, λ ~ Beta(1, 1), até 2 misturas por imagem", "p = 0,9"),
        ("AT", "treino adversarial com PGD-ℓ2 [9] no espaço [0, 1], início aleatório, modelo em avaliação durante o ataque", "ε = 0,03; 10 passos de 0,0075"),
        ("IR", "perda + λ‖∇_x Σℓ‖₂, dividida pelo lote [6]", "λ = 0,5"),
        ("JR", "perda + λ·½‖J‖²_F (1 projeção aleatória), dividida pelo lote [7]", "λ = 1e-4"),
        ("SAM&IR", "SAM + IR", "ρ = 0,1; λ = 0,5"), ("SAM&JR", "SAM + JR", "ρ = 0,1; λ = 1e-4")],
        columns=["Receita", "O que muda", "Hiperparâmetro"]), "As 8 receitas de treino dos substitutos.", size=8, larguras=[2.0, 10.0, 4.0])
    D.tabela(pd.DataFrame([
        ("ResNet-50, VGG16, Inception-v3, DenseNet-121", "receita ST (SGD 0,1, cosseno, 200 épocas)", "40"),
        ("ViT+tf, Swin+tf, ConvNeXt+tf", "AdamW [18] lr 5e-4, weight decay 0,05, RandAugment(2, 9) [19] + MixUp p = 0,5, TF32; batch 128, 200 épocas, warm-up 10 + cosseno", "40"),
        ("ViT+CNN", "receita do artigo (só crop + flip) com AdamW lr 5e-4, weight decay 0,05", "40")],
        columns=["Alvos", "Receita", "Seed"]), "Receitas dos alvos. ViT+tf e ViT+CNN diferem só na receita; ViT+tf e "
        "ConvNeXt+tf diferem só na arquitetura (viés indutivo).", size=8, larguras=[4.5, 10.0, 1.5])

    D.h("2.4 Ataque", 2)
    D.tabela(pd.DataFrame([
        ("Método", "PGD ℓ∞ do repositório (attacks.PGDAttacker) [9]"), ("Orçamentos", "ε ∈ {4, 8, 16}/255"),
        ("Passo / iterações", "2/255 fixo, 20 iterações, sem início aleatório (ablação D4)"),
        ("Modos", "sem alvo (maximiza a entropia cruzada) e com alvo (classe (y+1) mod 10, minimiza)"),
        ("Quantização", "imagens adversariais arredondadas para inteiros 0–255 (|δ| ≤ ε verificado)"),
        ("Conjunto", "teste inteiro do CIFAR-10 (10 mil); 144 conjuntos = 24 substitutos × 3 ε × 2 modos, reaproveitados em todos os alvos")],
        columns=["Item", "Valor"]), "Configuração do ataque.", size=8, larguras=[3.5, 12.5])

    D.h("2.5 Métricas e análise", 2)
    D.bullets([
        "**ASR (código oficial):** fração do teste classificada errada (sem alvo) ou na classe-alvo (com alvo) após o ataque; inclui os erros que o alvo já comete sem ataque.",
        "**ASR condicional:** a mesma taxa, restrita às imagens que o alvo acerta sem ataque; permite comparar alvos com acurácias diferentes.",
        "**Def. 3 do artigo:** sucesso só se substituto e alvo acertam a imagem limpa e os dois erram a adversarial.",
        "**MS:** autovalor dominante da Hessiana da perda na entrada, por iteração de potência por amostra (50 produtos Hessiana-vetor, duplo *backward*), média em 1000 imagens; conferido contra o Lanczos oficial.",
        "**GS:** cosseno médio entre os gradientes de entrada do substituto e do alvo, nas mesmas 1000 imagens.",
        "**Tab. VI:** correlações de Pearson da ASR com acurácia limpa, *fooling probability* (ASR no próprio substituto), suavidade (−log MS) e GS; R²₁ = OLS(ASR ~ −log MS + GS) e R²₂ com os 4 fatores, por (alvo, ε).",
        "**Robustez (post hoc):** R² com um fator só; R²₁ nas médias das 8 receitas (n = 8); e Q² de validação cruzada que ajusta em 7 receitas e prevê as 3 seeds da oitava."])

    D.h("2.6 Infraestrutura e custo", 2)
    acc_tab = pd.DataFrame([{"rec": T.recipe_of(r["name"]), "h": r["gpu_hours"]} for r in d["runs"]])
    gpu_sub = acc_tab.h.sum()
    gpu_alv = sum(v["gpu_hours"] for a, v in targets.items())
    D.p(f"Tudo rodou no Google Colab (GPU A100), com *checkpoint* a cada 5 épocas no Google Drive e retomada automática. "
        f"Treino dos 24 substitutos: {fmt(gpu_sub, 1)} GPU-h; dos 8 alvos: {fmt(gpu_alv, 1)} GPU-h. Antes da extensão, um "
        "*benchmark* curto projetou o custo (4,3 GPU-h para os 4 alvos novos, contra 4,03 GPU-h reais). Ataques, MS e GS "
        "custam minutos. A lista de notebooks está no Anexo B.")

    D.h("2.7 Correções no código oficial", 2)
    D.p("O código publicado não executa. Aplicamos oito correções mínimas, cada uma casando exatamente um trecho do original "
        "e verificada em CPU com dados sintéticos antes de qualquer treino (Tabela a seguir). A mais grave é a B4: sem ela, "
        "quem rodasse o repositório treinaria com taxa de aprendizado zero.")
    D.tabela(pd.DataFrame(BUGS, columns=["Id", "Arquivo", "Problema", "Efeito", "Correção"]),
             "Correções mínimas no código oficial.", size=7, larguras=[1.0, 2.6, 4.6, 4.4, 3.4])

    # ---- 3 resultados
    D.h("3. Resultados", 1)
    D.h("3.1 A replicação reproduz o artigo", 2)
    ac = N["acc_sub"]
    D.p(f"As 24 acurácias limpas ficam a no máximo {fmt(ac.dif.abs().max())} p.p. do apêndice, e os alvos CNN atingem "
        f"{faixa(min(acc_t(a) for a in T.TARGETS), max(acc_t(a) for a in T.TARGETS), 1)}%. Os modelos treinados equivalem, "
        "portanto, aos do artigo.")
    g = d["runs"]
    t1 = pd.DataFrame([{"rec": T.recipe_of(r["name"]), "acc": 100 * r["final_test_acc"], "h": r["gpu_hours"]} for r in g]) \
        .groupby("rec").agg(m=("acc", "mean"), s=("acc", "std"), h=("h", "mean")).reindex(F.REC_ORDER)
    D.tabela(pd.DataFrame([{"Receita": F.REC_LABEL[k], "Nossa (%)": f"{fmt(r.m)} ± {fmt(r.s)}",
                            "Artigo (%)": fmt(T.PAPER_CLEAN_ACC[k]), "Diferença (p.p.)": fmt(r.m - T.PAPER_CLEAN_ACC[k]),
                            "GPU-h por modelo": fmt(r.h)} for k, r in t1.iterrows()]),
             "As 8 receitas reproduzem a acurácia limpa do apêndice (média ± desvio das 3 seeds).", size=8)
    c1, c2 = N["c1"], N["c2"]
    falhas = c2[c2.delta.abs() > 5]
    D.p(f"A ASR reproduzida acompanha a publicada nas {len(cmp)} células (8 receitas × 3 ε × 4 alvos × 2 modos; Figura 3). O "
        f"erro absoluto médio é de {fmt(N['mae'])} p.p. no total e de {fmt(N['mae5'])} p.p. sem o ResNet-50; por modo, "
        f"{fmt(N['mae_modo'].get('untargeted'))} p.p. sem alvo e {fmt(N['mae_modo'].get('targeted'))} p.p. com alvo; por alvo, "
        + "; ".join(f"{F.TGT_LABEL[t]} {fmt(v)}" for t, v in N["mae_alvo"].items()) + ". Critérios pré-registrados: "
        f"**C1** vale em {int((c1 >= 0.8).sum())} de {len(c1)} células"
        + (f" (exceções: {', '.join(f'{F.TGT_LABEL[k[2]]} {F.MODE_LABEL[k[0]]} ε={k[1]} ({fmt(v)})' for k, v in c1[c1 < 0.8].items())})" if (c1 < 0.8).any() else "")
        + f"; **C2** falha em {len(falhas)} casos"
        + (f" ({'; '.join(f'{F.TGT_LABEL[r.target]} {F.REC_LABEL[r.recipe]} {fmt(r.delta, 1)}' for r in falhas.itertuples())})" if len(falhas) else "")
        + f"; **C3** " + (lambda ok: "vale em todas as células. " if ok.all() else f"falha em {int((~ok).sum())} de {len(ok)} células. ")((N['piv'].SAM > N['piv'].ST) & (N['piv'].ST > N['piv']['MU_p0.9']) & (N['piv'].SAM_JR >= N['piv'].SAM))
        + "As ordens entre receitas, que são a afirmação qualitativa do artigo, se reproduzem (Figura 4).")
    D.figura(fg("fig2_asr_reproduzida_vs_artigo"), f"A ASR reproduzida segue a publicada (erro médio de {fmt(N['mae'], 1)} p.p.), e "
             "o desvio se concentra no ResNet-50 (pontos vazados) e no AT (verde). Cada ponto é uma célula (receita, ε, alvo, "
             "modo), com média e desvio das 3 seeds; a faixa cinza marca ±5 p.p.", largura_cm=12)
    D.figura(fg("fig3_vgg16_asr_por_eps"), "No VGG16 a ordem das receitas se reproduz em todo ε: SAM e SAM&JR acima de ST, "
             "MixUp abaixo. Linha cheia: reproduzida (média ± desvio das seeds); tracejada: publicada.", largura_cm=15)
    D.h("3.2 Desvios sistemáticos", 2)
    txt_at = (f"Treinar o AT sem início aleatório mudou a ASR em média {fmt(at['shift'])} p.p. (erro contra o artigo de "
              f"{fmt(at['mae_N'])} p.p., contra {fmt(at['mae_A'])} p.p. do AT original), dentro do ruído entre seeds, e essa "
              "causa foi descartada." if at else "O teste do início aleatório foi feito no notebook 09 (Anexo B).")
    D.bullets([f"**AT:** transfere em média {fmt(abs(N['vies_rec'].get('AT_l2_0.03')), 1)} p.p. {'acima' if N['vies_rec'].get('AT_l2_0.03') > 0 else 'abaixo'} do artigo, com seeds estáveis. "
               "Conferimos ε, norma, passos, ataque e *checkpoint*, todos iguais ao código oficial, e a GS do AT com o VGG16 "
               "bate com a publicada (0,137 contra 0,139). Nas versões ≤ 3.2.6 do torchattacks o início aleatório do PGD-ℓ2 "
               f"não tem efeito. {txt_at} O desvio fica como limitação não explicada.",
               "**ResNet-50:** é o alvo mais vulnerável aqui, com GS maior que a dos outros alvos para ST, SAM e SAM&JR."])
    D.h("3.3 O modelo de dois fatores se reproduz", 2)
    D.p(f"Nos 12 pares (alvo, ε), R²₁ vai de {faixa(reg_cnn.R2_1.min(), reg_cnn.R2_1.max())}, contra 0,77 a 0,92 no artigo "
        "(Tabela a seguir e Figura 5). A correlação da GS com a ASR cai com ε nos quatro alvos e a da suavidade sobe de ε = 4 "
        "para 8, como no artigo. Só a correlação com a acurácia limpa diverge: com 8 receitas, a acurácia fica confundida com "
        "a receita (IR e SAM&IR têm a menor acurácia e ASR alta).")
    tv = reg_cnn.copy()
    D.tabela(pd.DataFrame([{"Alvo": F.TGT_LABEL[r.alvo], "ε": r.eps, "r(suav.)": f"{fmt(r['r(smooth)'])} / {fmt(r['artigo r(MS)'])}",
                            "r(GS)": f"{fmt(r['r(GS)'])} / {fmt(r['artigo r(GS)'])}", "R²₁": f"{fmt(r.R2_1)} / {fmt(r['artigo R2_1'])}",
                            "R²₂": f"{fmt(r.get('R2_2'))} / {fmt(r['artigo R2_2'])}"} for _, r in tv.iterrows()]),
             "Tab. VI refeita nos alvos CNN (sem alvo, 24 substitutos); formato nosso / artigo.", size=8)
    D.figura(fg("fig5_r2_por_alvo"), "O modelo de dois fatores mantém R²₁ alto em todos os alvos, CNN ou transformer; só uma "
             "célula (Swin, ε = 16) fica abaixo do limiar da H1 (linha vermelha). ×: valor publicado.", largura_cm=15)
    D.h("3.4 Extensão: alvos de outra família", 2)
    D.p(f"ViT+tf chega a {fmt(acc_t('vit_s4_tf'), 1)}% e Swin+tf a {fmt(acc_t('swin_t2_tf'), 1)}%; ViT+CNN chega a "
        f"{fmt(acc_t('vit_s4_cnn'), 1)}%, com sobreajuste; ConvNeXt+tf fica em {fmt(acc_t('convnext_n2_tf'), 1)}%, com treino "
        "e teste iguais, sinal de subajuste (Figura 6).")
    D.figura(fg("fig9_curvas_alvos_novos"), "ViT+tf e Swin+tf treinam bem; ViT+CNN sobreajusta e ConvNeXt+tf subajusta. A "
             "acurácia de treino (tracejada) é medida nas imagens com augmentation.", largura_cm=12)
    D.p(f"Os mesmos exemplos que derrubam CNNs transferem pouco para transformers (Figura 7): em ε = 4 sem alvo, a ASR "
        f"condicional cai de {fmt(cond['cnn'], 1)}% nos alvos CNN para {fmt(cond['vit_s4_tf'], 1)}% (ViT+tf), "
        f"{fmt(cond['swin_t2_tf'], 1)}% (Swin+tf), {fmt(cond['vit_s4_cnn'], 1)}% (ViT+CNN) e {fmt(cond['convnext_n2_tf'], 1)}% "
        f"(ConvNeXt+tf). A GS média por receita cai de {faixa(gs_cnn.min(), gs_cnn.max(), 3)} nos alvos CNN para "
        f"{faixa(gs_new.min(), gs_new.max(), 3)} nos alvos novos (Figura 8). Contra CNNs vence SAM&JR; contra transformers "
        "vencem os substitutos de menor MS, SAM&IR e IR. A ordem SAM > ST > MixUp continua valendo nos 8 alvos.")
    D.figura(fg("fig6_familias_asr_condicional"), "Ataques que enganam a maioria das imagens das CNNs enganam poucas nos "
             "transformers. ASR condicional por família de alvo, média dos 24 substitutos.", largura_cm=15)
    D.figura(fg("fig8_gs_receita_x_alvo"), "A similaridade de gradientes desaba entre famílias, e o MixUp inverte de posição: tem "
             "a menor GS com os alvos CNN e a maior com os alvos treinados com MixUp (ViT+tf, Swin+tf).", largura_cm=12)
    D.h("3.5 H1 e a inversão dos fatores", 2)
    v, med, mn, n = T.h1_verdict(reg_new)
    ref = reg_cnn
    D.p(f"Pela regra pré-registrada, a H1 é **{v.lower()}**: mediana de R²₁ {fmt(med, 3)} e mínimo {fmt(mn, 3)} nas {n} células, "
        f"contra {fmt(ref.R2_1.median(), 3)} e {fmt(ref.R2_1.min(), 3)} nos alvos CNN. O peso dos fatores, porém, se inverte "
        f"(Figura 9 e Tabela a seguir): nos alvos CNN em ε = 4 a GS sozinha dá R² de {faixa(cnn4['R2 so GS'].min(), cnn4['R2 so GS'].max())} "
        f"e a suavidade sozinha {faixa(cnn4['R2 so suav.'].min(), cnn4['R2 so suav.'].max())}; no ViT+tf e no Swin+tf a "
        f"suavidade sozinha dá {faixa(tf2['R2 so suav.'].min(), tf2['R2 so suav.'].max())} e a GS sozinha no máximo "
        f"{fmt(tf2['R2 so GS'].max())}. Com os alvos \"tf\", os substitutos MixUp têm a maior GS, mas a menor ASR (Figura 10).")
    D.figura(fg("fig7_correlacoes_por_alvo"), "Nas CNNs a similaridade explica a ASR; nos transformers com receita \"tf\", só a "
             "suavidade explica. Correlação de Pearson da ASR com cada fator, por alvo (barra = média nos 3 ε; traço = faixa).", largura_cm=15)
    D.figura(fg("fig4_suavidade_vs_similaridade"), "Com alvos \"tf\", a GS fica comprimida e premia o MixUp, a receita que menos "
             "transfere. (a) Alvos CNN; (b) ViT+tf e Swin+tf.", largura_cm=15)
    D.tabela(pd.DataFrame([{"Alvo": F.TGT_LABEL[r.alvo], "ε": r.eps, "R²₁ (24)": fmt(r["R2_1 (24)"]),
                            "R² só suavidade": fmt(r["R2 so suav."]), "R² só GS": fmt(r["R2 so GS"]),
                            "R²₁ médias (8)": fmt(r["R2_1 medias (8)"]), "Q² deixa-1-receita": fmt(r["Q2 deixa-1-receita"])}
                           for _, r in rob.iterrows()]),
             "Robustez do modelo de dois fatores, sem alvo: R² com um fator só, R² nas médias das receitas e Q² fora da amostra.", size=7)
    D.h("3.6 Robustez: explicar não é prever", 2)
    D.p(f"Com só 8 pontos, um por receita, o R²₁ praticamente não muda (mediana {fmt(h1['R2_1 medias (8)'].median(), 3)} nas células "
        f"da H1): as seeds não inflam o ajuste. A validação cruzada que deixa uma receita de fora, porém, dá Q² mediano de "
        f"{fmt(h1['Q2 deixa-1-receita'].median())} nas células da H1 (mínimo {fmt(h1['Q2 deixa-1-receita'].min())}). O veredito "
        "pré-registrado se mantém, porque usa o R² dentro da amostra, como o artigo, mas com uma ressalva: o modelo descreve "
        "as receitas observadas e não prevê com segurança uma receita nova (Figura 11).")
    D.figura(fg("fig10_explicar_vs_prever"), "Explicar não é prever: células com R²₁ alto chegam a ter Q² negativo, ou seja, "
             "preveem uma receita nova pior que a média. Cada ponto é um par (alvo, ε) sem alvo.", largura_cm=12)

    # ---- tabelas largas em paisagem
    D.paisagem(True)
    D.h("3.7 Tabelas completas de ASR", 2)
    for modo in ("untargeted", "targeted"):
        c = cmp[cmp["mode"] == modo]
        linhas = []
        for rec in F.REC_ORDER:
            row = {"Receita": F.REC_LABEL[rec]}
            for t in T.TARGETS:
                for e in (4, 8, 16):
                    r = c[(c.recipe == rec) & (c.target == t) & (c.eps == e)]
                    row[f"{F.TGT_LABEL[t]} ε{e}"] = f"{fmt(r['mean'].iloc[0], 1)} ({fmt(r.asr_mean.iloc[0], 1)})" if len(r) else "--"
            linhas.append(row)
        D.tabela(pd.DataFrame(linhas), f"ASR {F.MODE_LABEL[modo]} (%) reproduzida, média das 3 seeds, e publicada entre "
                 "parênteses, nos alvos CNN.", size=6.5)
    both = pd.concat([d["asr"], d["tf"]], ignore_index=True)
    both = both[both.target != "WHITE-BOX"].copy()
    both["recipe"] = both.surrogate.map(T.recipe_of)
    for modo in ("untargeted", "targeted"):
        pv = both[both["mode"] == modo].pivot_table(index=["eps", "recipe"], columns="target", values="asr_paper")
        pv = pv.reindex(columns=[*T.TARGETS, *F.NEW])
        linhas = [{"ε": e, "Receita": F.REC_LABEL[r], **{F.TGT_LABEL[t]: fmt(pv.loc[(e, r), t], 1) for t in pv.columns}}
                  for (e, r) in pv.index]
        D.tabela(pd.DataFrame(linhas), f"ASR {F.MODE_LABEL[modo]} (%) por receita do substituto e alvo, incluindo os alvos da "
                 "extensão (média das 3 seeds).", size=6.5)
    D.paisagem(False)

    # ---- 4 discussao
    D.h("4. Discussão", 1)
    D.p("**Achado.** O modelo de dois fatores de Zhang et al. se reproduz entre CNNs e mantém o poder explicativo entre "
        "famílias, mas com outro mecanismo: contra transformers, a suavidade do substituto explica a transferência e a "
        "similaridade de gradientes deixa de explicar.")
    D.p("**Relação com a literatura.** O resultado confirma o artigo base onde ele foi testado e concorda com Demontis et al. "
        "[2], para quem substitutos de menor complexidade geram ataques mais transferíveis, e com o LGV [3], em que "
        "substitutos em regiões mais planas do *loss landscape* transferem melhor: os substitutos mais suaves (SAM&IR, IR) "
        "são os que mais transferem para transformers. A diferença está no alinhamento de gradientes, que Demontis et al. "
        "apontam como o outro determinante: entre famílias, ele deixa de explicar a transferência. A lacuna CNN→transformer "
        "concorda com Mahmood et al. [13]. A GS é a similaridade entre mapas de saliência por gradiente [4], e entre famílias "
        "esses mapas quase não se alinham, o que faz eco ao \"problema da discordância\" entre atribuições de modelos "
        "diferentes [21]. A pouca variação de GS que sobra reflete a receita do alvo: substitutos MixUp se parecem com alvos "
        "MixUp e não transferem mais por isso. Do lado do alvo, a arquitetura pesa mais que a receita (ViT+tf ≈ ViT+CNN); a "
        "conjectura dos autores trata da receita do substituto ViT, objeto da H2.")
    D.p("**Por que importa.** Para avaliar a robustez de um modelo de família desconhecida, o atacante (ou o auditor) deve "
        "escolher o substituto mais suave, e não o de maior similaridade com CNNs. Para quem usa o modelo de dois fatores como "
        "ferramenta, o R² alto descreve receitas já vistas, mas o Q² negativo em ε alto mostra que ele não prevê receitas "
        "novas. Uma explicação provável, a verificar, é que as receitas extremas (SAM&IR, a mais suave, e MixUp, de GS atípica) "
        "exigem extrapolação quando ficam de fora, e que em ε alto a ASR satura perto de 100% nos alvos CNN. O artigo original "
        "reporta só o R² dentro da amostra, então esse limite provavelmente se aplica a ele também.")
    D.p("**Escopo e limitações.** Os resultados valem para CIFAR-10, 32×32, PGD ℓ∞ e um alvo por arquitetura (seed 40). Com 8 "
        "receitas, o n efetivo é pequeno, como no artigo. O controle ConvNeXt não separa arquitetura de receita, porque "
        "subajustou (provavelmente por reduzir a resolução até 1×1; Seção 2.2.8) e já é uma CNN \"modernizada\". O desvio do AT segue sem explicação. No ViT, os autovalores algébrico e de "
        "maior módulo da Hessiana diferem 13% em média, e a definição do MS para substitutos ViT precisa ser fixada antes da Fase 2.")
    D.h("5. Conclusões parciais e próximos passos", 1)
    D.bullets(["A replicação é fiel no que o artigo afirma: ordens entre receitas, R² do modelo de dois fatores e tendências com ε.",
               "Entre famílias, a transferibilidade cai muito e a suavidade substitui a similaridade como fator explicativo.",
               "O modelo explica as receitas observadas, mas não prevê receitas novas com segurança (Q²)."])
    D.p("Próximos passos (em ordem): (1) Fase 2, com ViTs como substitutos (ST, SAM, MixUp × 3 seeds, ~12 GPU-h), testando a H2 "
        "e a H1 no sentido ViT→CNN, com Q² e intervalos de confiança; (2) controle ResNet-50 com a receita de transformer e "
        "ataques MI-FGSM/DI-FGSM; (3) receitas intermediárias e mais seeds de alvo; (4) H3 no PathMNIST.")
    D.h("Referências", 1)
    for i, r in enumerate(REFS, 1):
        D.p(f"[{i}] {r}", size=9)

    # ---- anexo A
    D.paisagem(True)
    D.h("Anexo A. Memorial de dúvidas", 1)
    D.p("Registro das dúvidas que surgiram durante a reprodução e a extensão, do que observamos, da decisão tomada e do status. "
        "Os detalhes técnicos de cada item (com códigos D1–D17, B1–B8 e X1–X3) estão em docs/problems_and_decisions.md, no repositório do projeto.")
    D.tabela(pd.DataFrame([(f"A{i}", *m) for i, m in enumerate(MEMORIAL, 1)],
                          columns=["Nº", "Dúvida", "O que observamos / evidência", "Decisão / encaminhamento", "Status"]),
             "Memorial de dúvidas.", size=7.5, larguras=[1.0, 5.0, 8.0, 8.0, 3.0])
    D.h("Perguntas em aberto para o professor", 2)
    D.numerada(PERGUNTAS)
    D.paisagem(False)

    # ---- anexo B
    D.h("Anexo B. Notebooks e reprodutibilidade", 1)
    D.p("Todo o código roda no Google Colab; resultados e *checkpoints* ficam no Google Drive (pasta CIn-DL/adv-transfer). O "
        "notebook completo (12) reúne, em ordem, tudo o que foi executado, em modo só-leitura (nada é retreinado).")
    D.tabela(pd.DataFrame([
        ("REPRODUCAO_TUDO_EM_UM", "reprodução completa: checagens do código corrigido, alvos, 24 substitutos, ataques, MS/GS, Tab. VI, ablação do passo do PGD"),
        ("08_resumo_final_texto", "resumo da reprodução em texto (CPU)"),
        ("09_teste_at_sem_inicio_aleatorio", "ablação: AT sem início aleatório (hipótese descartada)"),
        ("10_extensao_fase0_fase1", "benchmark de custo e treino dos 4 alvos da extensão, ASR/GS, checagem LA × LM, relatório da H1"),
        ("11_figuras_draft1", "figuras, tabelas e números do Draft 1 (CPU)"),
        ("12_draft1_notebook_completo", "este pacote: tudo acima em ordem, em modo só-leitura, e a geração deste relatório")],
        columns=["Notebook", "O que faz"]), "Notebooks do projeto.", size=8, larguras=[5.0, 11.0])
    D.salvar(saida)
    print("relatorio salvo em", saida)
    return saida
