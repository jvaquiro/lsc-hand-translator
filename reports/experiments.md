| fuente | validacion | personas | muestras | modelo | augment | accuracy | f1_macro |
|---|---|---|---|---|---|---|---|
| propio | random-80/20 | 1 | 2473 | random_forest | 0 | 0.984 | 0.986 |
| publico | group-5-fold | 70 | 9968 | random_forest | 0 | 0.653 | 0.661 |
| combinado | group-5-fold | 71 | 12441 | random_forest | 0 | 0.600 | 0.609 |
| pub->propio | train público / test propio | 1 | 2473 | random_forest | 0 | 0.396 | 0.340 |
| pers. solo propio | test: 2ª mitad de videos propios | 1 | 1230 | random_forest | 0 | 0.774 | 0.795 |
| pers. publico | test: 2ª mitad de videos propios | 1 | 1230 | random_forest | 0 | 0.424 | 0.371 |
| pers. publico+propio | test: 2ª mitad de videos propios | 1 | 1230 | random_forest | 0 | 0.717 | 0.733 |
| pers. publico+propio x9 | test: 2ª mitad de videos propios | 1 | 1230 | random_forest | 0 | 0.816 | 0.814 |
