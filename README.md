# Identificação e Análise de Padrões em Imagens Históricas

**Processamento Digital de Sinais e Imagens (PDSI) — Bacharelado em Inteligência Artificial, UFG**
Equipe: _(nomes dos integrantes)_ · Estudo de caso: manto de Nossa Senhora de Guadalupe

## 1. Introdução

Obras de arte e registros históricos chegam até nós por fotografias digitais em que desgaste, iluminação, cores semelhantes e excesso de detalhe dificultam a observação. Métodos computacionais ajudam a recuperar detalhes pouco visíveis em pinturas e manuscritos, mas têm limites: não criam informação ausente do registro (TONAZZINI et al., 2019). Técnicas de realce de cor, como o *decorrelation stretch* do DStretch, ampliam diferenças sutis de cor em fotografias de pinturas rupestres (HARMAN, 2005/2006). A base para manipular pixels, histogramas, filtros e contraste é clássica (GONZALEZ; WOODS, 2018), e modelos pré-treinados como o SAM permitem separar regiões a partir de poucos pontos, sem treinamento (KIRILLOV et al., 2023).

**Pergunta central.** O processamento digital ajuda a identificar melhor padrões em imagens históricas, e como distinguir um padrão da obra de um artefato da fotografia ou do próprio processamento?

## 2. Objetivos

**Geral.** Investigar se técnicas digitais de realce e segmentação facilitam a detecção de padrões em imagens históricas, sem afirmar a descoberta de elementos ocultos.

**Específicos.** (1) reunir e documentar uma coleção de imagens históricas; (2) segmentar regiões com IA pré-treinada (SAM) e avaliar as máscaras com IoU contra referência manual; (3) medir cor, contraste e bordas por região; (4) construir mapas de diferença de cor, identificar os pixels mais discrepantes e classificá-los, separando padrões de artefatos. Aplicação demonstrativa: o manto da imagem de Guadalupe.

## 3. Material e métodos

Quatro etapas, uma por integrante, executadas em sequência no Google Colab (OpenCV, NumPy, pandas, Matplotlib, PyTorch/SAM); parâmetros em `resultados/parte*/parametros_*.json`.

<p align="center"><img src="resultados/parte4/pipeline_resumo.png" width="80%"></p>
*Figura 1 — Pipeline aplicado ao manto: original → máscara SAM → CLAHE + Canny → ΔE\* local → estrelas candidatas.*

**3.1 Dados (`PDSI_Colab.ipynb`).** Dez obras do Met Open Access (domínio público), com procedência, licença e hash SHA-256 registrados em `catalogo_dataset_pdsi.csv`, foram convertidas para RGB e reduzidas a no máximo 1024 px no lado maior (Lanczos, sem ampliação). O estudo de caso é uma reprodução digital da Guadalupe (`img_011.jpeg`, 1200 × 1800).

**3.2 Segmentação (`PDSI_Pessoa2_Segmentacao.ipynb`).** Limiares de cor não isolam o manto: em HSV capturaram 0,2% da imagem; em Lab incluíram rosto, mãos e manchas do fundo, porque a foto é amarelada e o azul está desbotado. Usamos o SAM `vit_b` pré-treinado, guiado por pontos positivos e negativos (12 + 10 no manto), com refinamento pela própria máscara e limpeza morfológica (fechamento, abertura, remoção de ilhas). Foram geradas máscaras disjuntas de manto, rosto e vestido (prioridade rosto > manto > vestido). Para validar, desenhamos à mão uma referência do manto (polígono de 280 vértices no makesense.ai; definição: tecido azul-esverdeado + galão dourado, incluindo o capuz) e calculamos

$$\text{IoU}=\frac{|A\cap B|}{|A\cup B|}=\frac{TP}{TP+FP+FN},$$

além de Dice, precisão e revocação, e do IoU excluindo uma faixa de ±3 px de imprecisão do traço.

**3.3 Processamento (`PDSI_Pessoa3_Processamento.ipynb`).** Média e desvio padrão de R, G e B e histogramas normalizados por região, sempre na imagem original. Também foram aplicados CLAHE no canal L do Lab (clip 2,0; grade 8 × 8), filtro gaussiano 5 × 5 (σ = 1) e Canny (50/150) em três variantes, com a densidade de bordas por região; recortes ampliados ×3 (vizinho mais próximo) e outras 5 obras.

**3.4 Padrões e interpretação (`PDSI_Pessoa4_Padroes_Integracao.ipynb`).**
(a) *Mapa de diferença.* Em CIELAB, onde a distância euclidiana é o $\Delta E^*_{76}$, calculamos para cada pixel $p$ do manto $\mathcal M$ a distância à média da região, $d(p)=\lVert x_p-\mu\rVert_2$ (referência **global**). Calculamos também a distância à média **local** restrita à máscara, por convolução normalizada:
$\bar x_\sigma(p)=\frac{G_\sigma*(x\,\mathbb 1_\mathcal M)}{G_\sigma*\mathbb 1_\mathcal M}$, com σ = 20 px. A versão local funciona como passa-altas de cor e remove a variação lenta de iluminação.
(b) *Pixels discrepantes.* São os 5% maiores de $\Delta E^*_{local}$ (P95), com sensibilidade testada em P90 e P99.
(c) *Do pixel ao padrão.* Os pixels mais amarelos que a vizinhança ($\Delta b^*>8$) formam componentes conexos (vizinhança-8), descritos por área $A$ e alongamento $e=\sqrt{\lambda_{max}/\lambda_{min}}$ da covariância das coordenadas. A classificação: **estrela candidata** se $20\le A\le600$ px e $e\le2$; **dourado alongado** (galão, dobra) caso contrário; **escuro** se $\Delta L^*<-8$. Todas as candidatas foram conferidas visualmente.
(d) *Testes de artefato.* A detecção foi repetida após perturbações que não mudam a pintura: gaussiano, recompressão JPEG (q = 70), CLAHE e erosão de 5 px da máscara. A estabilidade foi medida pelo IoU entre os conjuntos de pixels discrepantes e pela fração de estrelas que reaparecem a ≤ 6 px.

## 4. Resultados

**4.1 Segmentação.** Os *scores* do SAM foram 0,878 (manto), 0,967 (rosto) e 0,958 (vestido), mas o *score* é autoavaliação do modelo. Contra a referência manual, o manto obteve:

| IoU | Dice | Precisão | Revocação | IoU sem faixa ±3 px |
|---|---|---|---|---|
| **0,859** | 0,924 | 0,996 | 0,862 | 0,902 |

O SAM quase não invade outras regiões. Os erros são omissões e se concentram em três locais: o capuz sobre a cabeça (44% dos FN), região escura e de baixo contraste com o cabelo, onde não havia ponto positivo; o trecho inferior da aba esquerda (35%); e o galão interno junto ao vestido, também dourado (11%).

**4.2 Cor e bordas (Parte 3).** Todas as regiões têm R > G > B, inclusive o manto (média 119/109/92, contra 163/128/103 no vestido): a reprodução é amarelada, e o "azul" do manto é relativo. A densidade de bordas Canny no manto cai de 19,3% (original) para 3,0% (gaussiano) e volta a 15,4% (CLAHE + gaussiano): boa parte das bordas da imagem original é textura fina ou ruído, e o realce reintroduz gradientes fracos.

**4.3 Mapas de diferença.** Em CIELAB, a média do manto é $(L^*,a^*,b^*)=(46{,}4;\ 1{,}6;\ 11{,}1)$, isto é, amarelada (b\* > 0). No mapa global, os destaques misturam a variação lenta de luminosidade da foto (27% da variância de ΔL\*) com todo o galão. O P95 global e o P95 local coincidem pouco (IoU = 0,44). O mapa local destaca estruturas: dos 5% de pixels mais discrepantes, 57% são galões/dobras douradas, **22% estrelas**, 20% linhas escuras (dobras, sombras, manchas) e 1% outros.

<p align="center"><img src="resultados/parte4/classificacao_discrepantes_manto.png" width="55%"></p>
*Figura 2 — Pixels discrepantes (P95 local) por categoria e estrelas candidatas (círculos).*

**4.4 Estrelas.** Foram detectadas 50 candidatas. Na conferência visual, 45 são estrelas (precisão 0,90). Uma estrela visível ficou de fora, fundida ao galão (revocação 0,98 sobre as estrelas encontradas). As 46 estrelas identificadas coincidem com a contagem descritiva tradicional do manto (46). Refazendo a detecção com a máscara manual, as regiões perdidas pelo SAM não trazem nenhuma estrela nova.

**4.5 Testes de artefato.**

| Perturbação | IoU dos pixels P95 | Estrelas que persistem |
|---|---|---|
| Gaussiano 5 × 5 | 0,70 | 94% |
| JPEG q = 70 | 0,59 | 94% |
| CLAHE | 0,46 | 98% |
| Máscara erodida 5 px | 0,84 | 96% |

A blocagem JPEG é leve (razão 1,17), e os destaques não se alinham à grade 8 × 8 (44,7% nas fronteiras contra 43,8% esperado ao acaso). Os pixels discrepantes se concentram na borda da máscara (12%, contra 6% do manto). A contagem de estrelas variou de 46 a 58 entre os parâmetros testados (σ ∈ {10, 20, 40}; limiar Δb\* ∈ {6…12}) e se manteve em 48–50 nas combinações centrais. Numa seleção retangular do manto de *A Virgem e o Menino* (Bellini), o mapa é dominado por luminosidade (correlação ΔE\* × |ΔL\*| = 0,73).

## 5. Discussão e comparação com a literatura

**Alcance dos objetivos.** (1) Coleção documentada: alcançado, com pendências de procedência em uma obra (`img_008`). (2) Segmentação com IoU: alcançado no manto (0,86), sem referência manual para rosto e vestido. (3) Métricas e filtros: alcançado. (4) Padrões e artefatos: alcançado no estudo de caso, com estrelas, galões e linhas escuras separados e testados. A avaliação comparativa "original × realce" foi respondida de forma negativa para o realce: o CLAHE muda **quais pixels** destacam (IoU 0,46), mas não **quais estruturas** existem (98% das estrelas persistem).

**Tonazzini et al. (2019).** A revisão indica que o processamento pode tornar visíveis detalhes, mas que esses métodos têm limites. Nossos resultados concordam: as estruturas mais estáveis (estrelas) já são visíveis no original, e os destaques que mudam com o realce ou a compressão são justamente os pixels isolados. Por isso o resultado foi tratado como triagem, não como revelação.

**Harman (2005/2006).** O DStretch amplia diferenças de cor para facilitar a inspeção visual. O mapa ΔE\* local tem objetivo análogo (destacar desvios de cor sutis), mas acrescenta a quantificação e os testes de artefato, que mostram quanto do destaque depende do realce escolhido.

**Gonzalez e Woods (2018); Zuiderveld (1994); Canny (1986).** O comportamento observado é o previsto pela teoria: a suavização remove bordas de alta frequência, e o CLAHE eleva o contraste local e o número de gradientes acima do limiar.

**Kirillov et al. (2023).** O SAM segmentou o manto sem treinamento, com precisão ≈ 1,00. Suas falhas apareceram onde o contraste é baixo (capuz escuro junto ao cabelo) e onde as bordas são ambíguas (galão dourado contra vestido dourado), e dependem dos pontos escolhidos. A mesma limitação foi observada na Parte 2.

**Limitações.** Fotografia única e sem calibração de cor (sRGB/D65 presumido). Regras e limiares ajustados a uma imagem. Conferência das estrelas e referência do IoU feitas por uma única pessoa, que já tinha visto a máscara do SAM. Análise de padrões restrita à máscara do SAM, que omite ≈ 14% do manto. Sem verdade-terreno para as demais obras.

## 6. Conclusão

A combinação de segmentação por IA pré-treinada, métricas clássicas e mapas de diferença de cor em CIELAB permitiu localizar, classificar e testar padrões no manto de Guadalupe de forma reprodutível. A segmentação atingiu IoU 0,86 contra a referência manual. As 46 estrelas do manto foram recuperadas com precisão 0,90 e se mantiveram sob perturbações que não alteram a pintura. Os testes também mostraram quais destaques dependem da fotografia (iluminação, JPEG), do realce (CLAHE) ou da segmentação (borda). O processamento digital ajuda a **organizar e priorizar a inspeção visual** de registros históricos, mas não comprova elementos ausentes do original. Próximos passos: anotação independente, calibração de cor e obras com verdade-terreno.

**Reprodução.** Notebooks em ordem: `PDSI_Colab` → `PDSI_Pessoa2_Segmentacao` (GPU) → `PDSI_Pessoa3_Processamento` → `PDSI_Pessoa4_Padroes_Integracao` (usa só as saídas salvas; sem GPU).

## Referências

1. TONAZZINI, A. et al. Analytical and mathematical methods for revealing hidden details in ancient manuscripts and paintings: a review. *Journal of Advanced Research*, 2019.
2. HARMAN, J. *Using decorrelation stretch to enhance rock art images*. 2005; rev. 2006.
3. GONZALEZ, R. C.; WOODS, R. E. *Digital Image Processing*. 4. ed. Pearson, 2018.
4. KIRILLOV, A. et al. Segment Anything. *ICCV*, 2023.
5. ZUIDERVELD, K. Contrast limited adaptive histogram equalization. In: *Graphics Gems IV*, 1994.
6. CANNY, J. A computational approach to edge detection. *IEEE TPAMI*, 1986.
7. MATUTE, P. Descripción del manto guadalupano. *Catholic.net*. Disponível em: https://es.catholic.net/op/articulos/63457/cat/1078/descripcion-del-manto-guadalupano.html (contagem descritiva de 46 estrelas).
