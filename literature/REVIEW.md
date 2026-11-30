# Revisão de literatura verificada (29/11/2026)

Objetivo: checar se o achado central do artigo (a similaridade de gradientes deixa de explicar a transferência quando o
alvo é treinado com MixUp) já foi publicado e achar as referências que o artigo precisa citar.

## Método

- **hyperresearch** (`search.sh`, `queries.txt`): 12 buscas em OpenAlex, Crossref e CORE, artigos desde 2017, 15 por
  base; 292 registros únicos em `search_results.json`. Os textos completos lidos ficam no acervo local
  (`../pesquisa_literatura/research/notes/`, fora do repositório).
- **Citações dos dois artigos que definem o modelo**: as 47 citações de Zhang et al. (S&P 2024) no Semantic Scholar
  (revisão anterior) e as 471 citações de Demontis et al. (USENIX 2019) no OpenAlex, filtradas por "mixup", "cutmix",
  "augmentation", "label smoothing", "gradient similarity/alignment", "training recipe" e "target model".
- Leitura do texto completo no arXiv quando o resumo indicava sobreposição. Nada foi aceito só pelo título.

## Resultado sobre a novidade

1. **Precedente mais próximo, no próprio artigo base** (conferido no texto, arXiv v8): Tab. VII–VIII de Zhang et al.
   Num único par ResNet-18→VGG16 no CIFAR-10, o substituto MixUp tem a maior GS com o alvo MixUp (+0,122 sobre o ST)
   e transfere menos (54,4% contra 69,3%, sem alvo). Os autores tratam o caso como exceção ("they are not good
   surrogates since D_t is unknown"). **O artigo deve citar essa tabela.**
2. **Nenhum estudo sistemático do efeito foi encontrado.** Nas citações de Demontis et al., as buscas por "mixup" e
   "cutmix" voltam vazias; nas de Zhang et al., nada trata do lado do alvo. A contribuição defensável é mostrar que o
   efeito é sistemático, isolar a causa (fatorial) e replicá-lo entre famílias e em ImageNet, não "descobrir" o fenômeno.
3. **Chen, Xu, Lv, Liu e Ji, "Understanding and improving adversarial transferability of vision transformers and
   convolutional neural networks", *Information Sciences*, vol. 648, 2023** ([DOI](https://doi.org/10.1016/j.ins.2023.119474);
   [GitHub](https://github.com/chenxiaoyupetter/inductive-biase-attack)). Lidos o código dos autores, o resumo, os destaques
   e a introdução (prévia do ScienceDirect, 29/11/2026). É um **método de ataque** ("Inductive Bias Attack") a partir de
   substitutos ViT pré-treinados. Diagnóstico: CNNs preferem informação de alta frequência; ViTs preferem baixa frequência e
   interação entre patches. Método: escolhe as combinações de patches de maior impacto, suprime o viés próprio do ViT
   suavizando o gradiente nas bordas dos patches e ataca o viés comum suprimindo baixa e realçando alta frequência
   (wavelets no código). Avaliado ViT→ViT, ViT→CNN e contra CNNs com treino adversarial, em ImageNet. Não trata da receita
   do alvo, de MixUp, da GS nem do modelo de dois fatores: **sem sobreposição com o achado central**. A preferência dos ViTs
   por baixa frequência é evidência independente a favor do nosso mecanismo (LFR alta transfere melhor para transformers);
   **citado no Draft 5** junto de Shao et al. e Yin et al. A seção de resultados não foi lida (acesso fechado).

## Referências a incorporar

| Trabalho | O que mostra | Uso no artigo |
|---|---|---|
| Hwang et al., *Similarity of Neural Architectures using Adversarial Attack Transferability*, ECCV 2024 ([arXiv](https://arxiv.org/abs/2210.11407)) | Em 69 modelos ImageNet, a arquitetura base é o fator que mais pesa na similaridade medida pela transferência; técnicas de treino também pesam, mas menos (Sec. 4.2) | Apoia a família do substituto como terceiro fator |
| Fan et al., *Transferability Bound Theory*, NeurIPS 2024 ([DOI](https://doi.org/10.52202/079017-1325)) | Prova que maior planura dos exemplos adversariais não garante maior transferência | Apoia "o substituto mais suave não é o melhor" |
| Mao et al., *Transfer Attacks Revisited*, IEEE S&P 2022 ([DOI](https://doi.org/10.1109/sp46214.2022.9833783)) | Em plataformas reais, substitutos mais simples não melhoram necessariamente a transferência e não há arquitetura dominante | Mesmo ponto, do lado empírico |
| Lee et al., *Gradient Masking of Label Smoothing in Adversarial Robustness*, IEEE Access 2020 ([DOI](https://doi.org/10.1109/access.2020.3048120)) | A receita de treino do modelo (label smoothing) altera os gradientes sem dar robustez real | Análogo, do lado do alvo, a "a receita do alvo engana a GS" |
| Miller e Vosoughi, *Query-Free Adversarial Transfer via Undertrained Surrogates*, 2020 ([arXiv](https://arxiv.org/abs/2007.00806)) | Substitutos subtreinados transferem mais, atribuído à menor curvatura | Literatura sobre suavidade do substituto |
| Wu et al., *LRS: Lipschitz Regularized Surrogate*, AAAI 2024 ([DOI](https://doi.org/10.1609/aaai.v38i6.28430)) | Regularizar a suavidade do substituto aumenta a transferência | Idem |
| Djilani et al., *RobustBlack*, SaTML 2026 ([DOI](https://doi.org/10.1109/satml68715.2026.00046)) | O alinhamento de robustez entre substituto e alvo é decisivo contra alvos robustos | Discussão da robustez leve |
| Li et al., *TA-Bench*, NeurIPS 2023; Zhao et al., *Good Practices in Evaluating Transfer Attacks*, 2022 | Avaliação sistemática de ataques por transferência | Justificam protocolo e escolha de substitutos/alvos |
| Yang et al., *Masking Unimportant Parameters of Surrogate Model*, IJCNN 2023 ([DOI](https://doi.org/10.1109/ijcnn54540.2023.10191679)) | Exemplo de artigo de transferibilidade aceito na IJCNN | Referência de escopo da venue |

## Limitações desta revisão

O Google Scholar não foi consultado; a triagem da maioria dos 292 registros foi por título e resumo; as buscas são em
inglês. Para uma revisão mais ampla, rodar `/hyperresearch` numa sessão do Claude Code aberta em
`../pesquisa_literatura/`, com a pergunta delimitada aos quatro temas acima, e conferir cada citação antes de usá-la.
