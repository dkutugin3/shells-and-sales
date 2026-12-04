# Источники данных

- `crabs.csv` — Campbell, N. A., & Mahon, R. J. (1974). *A multivariate study of variation in two species of rock crab of genus Leptograpsus*. Australian Journal of Zoology, 22, 417–425. Датасет входит в R-пакет [MASS](https://cran.r-project.org/package=MASS), в работе использован его [CSV-экспорт Rdatasets](https://vincentarelbundock.github.io/Rdatasets/csv/MASS/crabs.csv). [Описание измерений](https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/crabs.html). Пол, номера образцов и строки исключены из признаков. Метки B и O переведены в 0 и 1.
- `saratoga_houses.csv` — *Houses in Saratoga County (2006)*. Данные округа Саратога из R-пакета [mosaicData](https://cran.r-project.org/package=mosaicData), в работе использован его [CSV-экспорт Rdatasets](https://vincentarelbundock.github.io/Rdatasets/csv/mosaicData/SaratogaHouses.csv). [Описание пакета](https://projectmosaic.r-universe.dev/mosaicData/doc/manual.html#SaratogaHouses). Из исходных переменных выбраны семь физически интерпретируемых характеристик. Цена из USD переведена в тыс. USD.

Оба CSV сохранены без редактирования. Условия распространения исходных пакетов и их исходные архивы доступны на страницах CRAN по ссылкам выше.

```text
d643a70456ee5bd8a10b434416f0941615ea5a0adf208263ca25a49407c24b60  crabs.csv
6bbdaa99a9428b83a5638a44db3c71e0a7035ce6dee39921cbc7a2f71e71e51a  saratoga_houses.csv
```
