# Validação real (YouTube)

Dez quadros do CS2 extraídos de dez vídeos diferentes do YouTube, um por paint kit, todos de skins do protótipo (`configs/prototype_ak47.json`). Todos mostram a AK-47 em primeira pessoa, com viewmodel destro, ao menos cerca de 65% da arma visível e só o quadro do vídeo, sem a interface do site.

O conjunto é usado para ajustar parâmetros da cascata e escolher modelos, nunca para reportar resultados finais. O teste fica em `data/test_real/`, com vídeos e canais que não aparecem aqui.

A coluna `pose` marca o escopo da cascata: `repouso` (7 quadros, dentro do escopo), `inspecao` e `tiro` (3 quadros, fora do escopo). O `labels.csv` registra também a URL do vídeo, o instante de captura e a fração visível estimada da arma.

Os quadros pertencem aos respectivos vídeos e são usados apenas para avaliação acadêmica, com indicação da fonte.
