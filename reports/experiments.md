| fuente | validacion | personas | muestras | modelo | augment | accuracy | f1_macro |
|---|---|---|---|---|---|---|---|
| propio | random-80/20 | 1 | 2619 | random_forest | 0 | 0.981 | 0.982 |
| publico | group-5-fold | 70 | 9968 | random_forest | 0 | 0.653 | 0.661 |
| combinado | group-5-fold | 71 | 12587 | random_forest | 0 | 0.591 | 0.581 |
| pub->propio | train público / test propio | 1 | 2475 | random_forest | 0 | 0.396 | 0.345 |
| pers. solo propio | test: 2ª mitad de videos propios | 1 | 1303 | random_forest | 0 | 0.791 | 0.783 |
| pers. publico | test: 2ª mitad de videos propios | 1 | 1231 | random_forest | 0 | 0.423 | 0.371 |
| pers. publico+propio | test: 2ª mitad de videos propios | 1 | 1303 | random_forest | 0 | 0.705 | 0.718 |
| pers. publico+propio x9 | test: 2ª mitad de videos propios | 1 | 1303 | random_forest | 0 | 0.825 | 0.829 |
