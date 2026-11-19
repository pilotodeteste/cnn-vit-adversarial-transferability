# Plano da extensão (H1–H3) e custo

Escrito em 14/10/2026, depois da reprodução completa (24 substitutos ResNet-18, 4 alvos CNN; ver `problems_and_decisions.md`, seção 8).
As hipóteses seguem a proposta de 1 página:

- **H1:** o modelo suavidade + similaridade mantém R² comparável ao do artigo (0,77–0,92) também entre famílias (CNN→ViT e ViT→CNN).
- **H2:** num ViT treinado do zero, remover a augmentation forte aumenta a similaridade e a ASR, e SAM aumenta a suavidade. Se a lacuna ViT→CNN persistir com receita idêntica, o fator dominante é o viés indutivo.
- **H3:** a ordem SAM > ST > MixUp e o poder explicativo dos dois fatores se mantêm na histopatologia (PathMNIST), também sob mudança de centro clínico.

## Base de custo

**Medido na A100, 200 épocas no CIFAR-10:**

| Receita (ResNet-18) | GPU-h | Alvo | GPU-h |
|---|---|---|---|
| ST | 0,43 | VGG16 | ~0,4 (estimado) |
| MixUp | 0,55 | ResNet-50 | 1,20 |
| SAM | 0,75 | DenseNet121 | 1,89 |
| IR / JR | 1,4–1,8 | InceptionV3 | 2,47 |
| AT | 2,2 | | |
| SAM&IR / SAM&JR | 2,7–3,5 | | |

**Outros custos:**
- Ataques: ~14 s por (substituto, ε, modo), ou seja, ~1,5 min por substituto. MS/GS: ~25 s por substituto. Os dois são desprezíveis perto do treino.
- **Alvos novos não exigem regerar ataques.** Os 144 conjuntos de exemplos adversariais dos 24 substitutos já estão no Drive; avaliar um alvo novo é só predição.
- Arquiteturas transformer (ViT/Swin/ConvNeXt em 32 px): **ainda não medidas**. A estimativa é 2–3× o ResNet-18 por época, com incerteza de ±50%. A Fase 0 mede antes de gastar.
- Unidades do Colab: A100 ≈ 11–13 unidades/h (confira no painel de recursos). As faixas abaixo usam esse intervalo.

## Fases (em ordem de valor por custo)

### Fase 0: medir antes de gastar (~0,3–0,5 GPU-h, ~5 unidades)
- Código (trabalho meu, sem GPU): um patch que acrescenta ao `CIFAR_Train/models` três modelos `timm` adaptados a 32 px: **ViT-S/4**, **Swin pequeno** (patch 2, janela 4) e **ConvNeXt pequeno** (stem sem *downsample* agressivo). Também acrescenta a opção de **RandAugment** ao carregador, para a "receita de transformer" (AdamW + RandAugment + MixUp/CutMix + label smoothing). O `train.py` oficial já aceita `--optim adamw`, SAM com AdamW, MixUp, CutMix e label smoothing.
- No Colab: 2 épocas de cada arquitetura × receita, para medir s/época, memória e se a perda cai. Com isso a tabela de custo vira medida.
- Cuidado: no ViT (LayerNorm/GELU) a Hessiana na entrada **não é PSD**, então os autovalores LA e LM podem diferir (D6). Conferir com o Lanczos oficial nas duas versões e decidir antes da Fase 2.

### Fase 1: H1 no sentido CNN→ViT (~4–6 GPU-h, ~50–75 unidades) ← começar por aqui
- Treinar **4 alvos novos** (seed 40):
  - ViT-S/4 com receita de transformer;
  - ViT-S/4 com a **receita CNN do artigo** (crop + flip, sem augmentation forte), que é o controle de H2;
  - Swin pequeno;
  - **ConvNeXt pequeno com receita de transformer**, a CNN que separa arquitetura de receita.
- Avaliar os **24 substitutos já treinados** nesses alvos, reaproveitando os exemplos adversariais (~10 min), e medir a GS (~10 min).
- Responde a H1 (CNN→ViT): o R² da OLS se mantém nos alvos transformer? Também mede a lacuna dentro da família contra entre famílias.
- O ViT com receita de transformer serve depois como substituto na Fase 2.

### Fase 2: H2 e H1 no sentido ViT→CNN (~11–17 GPU-h, ~130–220 unidades)
- **Substitutos ViT-S/4 × {ST, MixUp p = 0,9, SAM} × 3 seeds = 9 modelos.** Mesmas épocas, agenda e augmentation da CNN; a única troca obrigatória é o otimizador (AdamW, porque o ViT não treina com SGD lr 0,1). Como controle, 1 ResNet-18 ST com AdamW (+0,4 GPU-h) separa o efeito do otimizador do efeito da arquitetura.
- Atacar os 4 alvos CNN e os alvos da Fase 1 (~20 min), e calcular MS/GS.
- Responde a H2 (MixUp derruba a GS? SAM melhora a suavidade?) e a H1 (ViT→CNN). Também permite a **regressão conjunta**, 24 CNN + 9 ViT = 33 substitutos, com um termo de família que testa se o modelo de dois fatores basta.
- A acurácia limpa do ViT vai ficar abaixo da CNN (~80–90% vs. ~95%). Ela entra como covariável, como já previsto na proposta.

### Fase 3: H3 no PathMNIST (~11–14 GPU-h, ~130–180 unidades)
- O PathMNIST custa ~1,8× o CIFAR por época (90 mil imagens de treino).
- **2 alvos** (VGG16 e ResNet-50) + **ST, SAM e MixUp × 3 seeds** = 9 substitutos. São 9 pontos para a regressão e 3 seeds para testar a ordem SAM > ST > MixUp.
- Avaliação no **teste (outro centro clínico)** e na **validação (mesmo centro)**, que é o eixo de mudança de domínio.
- O notebook 06 já existe e roda as 4 CNNs + 5 receitas × 1 seed (~23 GPU-h). Ele seria ajustado para esta versão menor.

### Opcionais (só se sobrar orçamento)

| Item | GPU-h | Unidades |
|---|---|---|
| AT ε = 0,03 num ViT, 1 seed ("o pico de *little robustness* existe no ViT?") | ~8–12 | ~100–150 |
| Ataques MI-FGSM e DI-FGSM (proposta) sobre os substitutos existentes, só ataque | ~1 cada | ~12 cada |
| IR/JR/SAM&JR no ViT, 1 seed | ~6–10 por receita | — |
| Imagenette com DeiT-S/ResNet-50 pré-treinados (224 px) | ~15–25 | — |

## Totais

| Cenário | GPU-h (A100) | Unidades (11–13/h) |
|---|---|---|
| Fases 0 + 1 (H1 CNN→ViT) | ~5–6 | ~55–80 |
| **Mínimo recomendado: Fases 0–3** | **~27–38** | **~300–490** |
| + AT no ViT | ~35–50 | ~390–650 |
| Fatorial completo da proposta (todas as receitas no ViT × 3 seeds, Imagenette, ablações) | 100+ | 1100+ (não recomendado) |

## Escopo que fica de fora, e por quê (registrar no relatório)
- O fatorial completo {ResNet-18, ViT} × {todas as receitas} × 3 seeds, porque passa de 100 GPU-h.
- O Imagenette em 224 px: é opcional na proposta e caro.
- IR/JR/SAM&JR/AT no ViT: o custo do *double backprop* e do PGD-10 no transformer é alto. A H2 se testa com ST/MixUp/SAM, que são as receitas citadas na hipótese.

## Estado (14/10/2026)
- Fases 0 e 1 implementadas em `10_extensao_fase0_fase1.ipynb` (patch v5; decisões X1–X3 e regra da H1 em `problems_and_decisions.md`, seção 9).
- Receitas efetivas: `tf` = AdamW lr 5e-4, wd 0,05, RandAugment + MixUp p = 0,5 (sem label smoothing, que o código oficial não combina com MixUp); `cnn_adamw` = receita do artigo com AdamW. Treino dos modelos novos com TF32 nas matmuls.
- A Fase 0 mede 7 configurações: ResNet-18 ST como referência calibrada (0,43 GPU-h reais), os 4 alvos da Fase 1 e o ViT com SAM e com MixUp da Fase 2. A Fase 1 só começa se a projeção dos 4 alvos ficar ≤ 8 GPU-h e todos aprenderem.

- **Fases 0 e 1 rodadas em 15/10/2026:** H1 APOIADA, com ressalvas (seção 9 do `problems_and_decisions.md`). Custo real ≈ 4,6 GPU-h. A projeção da Fase 2 caiu para ~11,9 GPU-h (131–155 unidades). Pendências antes da Fase 2: decidir o D6 (LA × LM) no ViT e a convergência da iteração de potência.

## Ordem sugerida e pontos de decisão
1. Fase 0. Se o ViT-S/4 ficar muito acima da estimativa ou não convergir, reduzir para ViT-Tiny/4.
2. Fase 1. Com ela H1 (CNN→ViT) fica respondida, e se decide se a Fase 2 vale o custo.
3. Fase 2 e depois Fase 3 (ou a 3 antes, se a prioridade for o domínio médico).
4. Os opcionais, conforme o saldo de unidades.

## Rumo à publicação (estratégia combinada em 15/10/2026)
Cada entrega da disciplina fecha alguns gaps, para que no fim só falte lapidar e submeter a uma revista citada nas aulas (a definir).
Gaps que um revisor apontaria no Draft 1, com custo e entrega sugerida:

| # | Gap | Como fechar | Custo | Entrega |
|---|---|---|---|---|
| 1 | Sem intervalos de confiança nas correlações, R² e Q² | bootstrap sobre receitas e seeds (notebook 11) | CPU, ~0 | próxima |
| 2 | H1 só no sentido CNN→transformer; H2 não testada | Fase 2: ViT-S/4 × {ST, SAM, MixUp} × 3 seeds + ResNet-18 AdamW | ~12 GPU-h (~130–155 un.) | próxima |
| 3 | Definição do MS no ViT (LA ≠ LM, iteração de potência não convergiu em 1/20) | decidir em D6 (proposta: LM pelo Lanczos oficial, LA como sensibilidade) | CPU/GPU leve | antes da Fase 2 |
| 4 | Controle arquitetura × receita inconclusivo (ConvNeXt subajustou) | alvo ResNet-50 com a receita de transformer | ~1,2 GPU-h | próxima |
| 5 | Só PGD | MI-FGSM e DI-FGSM sobre os substitutos existentes (só ataque) | ~1–2 GPU-h | próxima ou seguinte |
| 6 | Q² negativo: extrapolação entre receitas | receitas intermediárias (MixUp p = 0,1, label smoothing, CutMix) × 3 seeds | ~4–6 GPU-h | seguinte |
| 7 | Uma seed por alvo | +2 seeds para ViT+tf, Swin+tf e ResNet-50 | ~5 GPU-h | seguinte |
| 8 | Novidade não verificada | revisão de literatura: Naseer et al. (ICLR 2022), TGR (CVPR 2023), benchmarks recentes de transferibilidade | leitura | Intro/Trabalhos relacionados |
| 9 | Escala (32 px, do zero) | Imagenette com modelos pré-treinados (224 px) | ~15–25 GPU-h | final (opcional) |
| 10 | H3 | PathMNIST, 2 alvos + ST/SAM/MixUp × 3 seeds | ~11–14 GPU-h | final ou artigo separado |
| 11 | Artefatos de reprodutibilidade | repositório limpo (patch + notebooks), versão anônima para revisão | trabalho, sem GPU | final |
| 12 | Texto | Introdução em funil, Trabalhos relacionados, Conclusão, graphical abstract; versão em inglês se a revista exigir | escrita | conforme as entregas |

Núcleo (itens 1–7): ~24 GPU-h (~270–320 unidades). Com a escala (9) e a H3 (10): ~50–60 GPU-h.
