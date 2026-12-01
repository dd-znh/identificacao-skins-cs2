# Identificação automática de skins de CS2

Trabalho da disciplina de Visão Computacional, Reconhecimento de Padrões e Processamento Digital de Imagens (UFSC, Prof. Aldo von Wangenheim, 2026.2).
Grupo: Eduardo Achar, Felipe Murta e Emanuelle Guse.

A partir de um quadro de gameplay do Counter-Strike 2 em primeira pessoa, com a AK-47 em repouso, o sistema devolve as 5 skins mais prováveis entre 20 do protótipo. São duas soluções comparadas no mesmo teste:

- **Cascata clássica:** segmentação por encaixe de molde sobre as bordas de Canny (Etapa A), características HSV, HoG e Gabor com Random Forest (Etapa B) e reordenação por casamento de pontos SIFT (Etapa C).
- **CNN:** ResNet34 com fast.ai, por transferência de aprendizado e ajuste fino (Etapa D).

Resultado no teste com 20 quadros de vídeos de terceiros (top-1): CNN 0,70 e cascata 0,40. O relatório completo está em `relatorio/relatorio.pdf`.

## Conteúdo

| Pasta | Conteúdo |
|---|---|
| `src/catalog/` | Download do catálogo de skins (ByMykel/CSGO-API) |
| `src/synthetic/` | Geração das imagens sintéticas no ChainSkins 3D Viewer |
| `src/segmentation/` | Etapa A: molde do viewmodel, região das mãos e encaixe por chanfro |
| `src/color_texture/` | Etapa B: características e classificadores |
| `src/keypoints/` | Etapa C: SIFT/ORB, teste de Lowe e filtro de posição |
| `src/embedding/` | Etapa D: preparação dos recortes, treino, previsão, DINOv2 e Grad-CAM |
| `src/eval/` | Métricas, protocolo de perturbações e avaliação em imagens reais |
| `configs/` | Subconjunto de skins, parâmetros dos experimentos e artefatos da segmentação |
| `notebooks/etapa_d_vlab.ipynb` | Roteiro de treino da CNN (executado no VLAB/UFSC) |
| `data/renders/chainskins/` | 900 imagens sintéticas (600 de treino, 300 de validação) com máscaras e `labels.csv` |
| `data/val_real/`, `data/test_real/` | Quadros reais de validação e de teste, com `labels.csv` (URL e instante de cada quadro) |
| `reports/` | Resultados de cada etapa (tabelas e figuras) |
| `relatorio/` | Relatório em LaTeX e PDF |
| `docs/poster/poster.pdf`, `slides/` | Pôster e slides da apresentação |

No arquivo `.zip` entregue no Moodle, a pasta `data/renders/` (284 MB) não está incluída por tamanho; ela está neste repositório.

## Checkpoints da CNN

Os pesos da CNN principal (ResNet34, 3 sementes) estão na versão `v1.0` deste repositório, em *Releases* (`checkpoints_cnn_resnet34.tar.gz`). Para usar:

```sh
tar -xzf checkpoints_cnn_resnet34.tar.gz      # na raiz do repositório
```

```python
from fastai.vision.all import load_learner
learn = load_learner("data/etapa_d/runs/recorte__resnet34__forte__288x512__e3-24__s0/model.pkl")
```

## Como executar

Ambiente (Python 3.10; visão clássica roda em CPU):

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.catalog.fetch                 # catálogo e ícones (data/catalog/)
```

Cascata clássica nas imagens reais (gera `reports/test_real/`):

```sh
python -m src.segmentation.reference        # molde e região das mãos (já salvos em configs/segmentation/)
python -m src.color_texture.classifier      # treina e salva o Random Forest da Etapa B
python -m src.eval.real data/test_real/gameplay data/test_real/in_game_showcase --out reports/test_real
```

CNN (requer `fastai` e GPU; ver `notebooks/etapa_d_vlab.ipynb`):

```sh
python -m src.embedding.prepare --jobs 8    # recortes e índice
python -m src.embedding.sweep --stage aug   # treinos (ou baixar os checkpoints acima)
python -m src.embedding.predict             # previsões em imagens novas
python -m src.embedding.report              # tabelas e comparação com a cascata
python -m src.embedding.gradcam             # mapas de atenção
```
