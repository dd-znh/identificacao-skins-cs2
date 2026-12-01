# Teste real de AK-47

Amostra para avaliação com 20 quadros 16:9 de vídeos de terceiros gravados no CS2, um por paint kit do protótipo. Todos mostram a AK-47 em primeira pessoa, com viewmodel destro e em repouso. As imagens são quadros inteiros do vídeo, sem a interface do site. A revisão foi visual e usou títulos, capítulos ou o HUD para confirmar os rótulos.

| Pasta | Quadros | Conteúdo |
|---|---:|---|
| `gameplay/` | 14 | Partidas em andamento, incluindo POV de jogador e replay/espectador em primeira pessoa |
| `in_game_showcase/` | 6 | Demonstrações controladas gravadas no jogo |

Cada pasta tem um `labels.csv` com o caminho relativo da imagem, a URL, o instante de captura e o canal. O timestamp usa `HH:MM:SS.mmm`. O campo `visible_frac` registra uma estimativa visual aproximada e `occlusion` registra uma categoria visual de 0 a 2. O desgaste fica como `unknown` quando a fonte não o identifica. `skin_name_visible=1` indica que o HUD mostra parte ou todo o nome da skin.

## Uso na avaliação

```sh
python -m src.eval.real data/test_real/gameplay data/test_real/in_game_showcase --out reports/test_real
```

O módulo `src.embedding.prepare` lê as duas pastas automaticamente como `test`. Os modelos e parâmetros foram fixados na validação, e os resultados de partidas e showcases são apresentados em separado, além do total. Há uma imagem por classe e três quadros compartilham cenário, posição de câmera e URL na compilação BO3GG. Em 12 dos 14 quadros de partida, o nome completo ou parcial no HUD pode oferecer uma pista além da pintura em modelos com acesso ao quadro inteiro.

Os CSVs identificam as fontes originais.
