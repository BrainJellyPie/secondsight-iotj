# SecondSight: reports on meter data and their test in later weeks

This archive contains the code of all experiments, tables, and figures of the article on SecondSight and of its supplementary material. A report consists of five sentences about a building, such as "Relative to its average use, it keeps a lower base load than three in four other buildings." In a later week, a program receives the data of 50 buildings, counts the true sentences for each of them, and picks the building with the highest count. The code writes the reports with SecondSight and with 17 other methods and calculates how often the right building is picked (identification rate).

The archive does not contain data, results, or trained models. All of them are obtained by the steps below.

## Contents

| Path | Content |
|---|---|
| `code/traits.py`, `code/wording.py` | 48 weekly traits, ranks among the reference buildings, 384 sentences and their wording |
| `code/core.py` | Random split of a population, forecast model, simulated later weeks, networks among the compared methods |
| `code/lineup.py` | Identification rate in closed form (Proposition 1), search for a set of sentences, test with a finite group of buildings |
| `code/writers.py` | SecondSight (`second_sight`) and the 17 compared methods (`write_all`) |
| `code/useful.py` | Selection of a tariff from five sentences |
| `code/prep.py` | Public archives to one array for each population |
| `code/run_main.py` | Main comparison |
| other files in `code/` | Further experiments, tables, and checks, as listed under "Experiments and tables" |
| `code/run_all.sh` | All steps in their order |
| `figures/` | One script for each figure and the font Inter with its license |

## Environment

Python 3.12 or later with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

`run_all.sh` needs a Unix shell with `xargs` and `realpath`. All computations run on a CPU. The stage `llm` (Supplementary Table S32) also needs the package `transformers`:

```
pip install transformers==5.27.1
```

It downloads two open language models from https://huggingface.co, whose licenses are stated on their pages. The results of the article were obtained with these revisions:

| Model | Revision |
|---|---|
| `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` |

## Input data

Download the following public files into one folder, called `RAW` below, and save them under the names in the first column. The licenses of the data sets are stated on their pages. The archives do not have to be unpacked.

| Name in `RAW` | File | Source |
|---|---|---|
| `uci.zip` | `electricityloaddiagrams20112014.zip` | https://doi.org/10.24432/C58C86 |
| `bdg2.zip` | `building-data-genome-project-2-v1.0.zip` | https://doi.org/10.5281/zenodo.3887306 |
| `london.zip` | `london_smart_meters_dataset_without_missing_values.zip` | https://doi.org/10.5281/zenodo.4656091 |
| `swiss.zip` | `dataset.zip` | https://doi.org/10.5281/zenodo.21398768 |
| `goi_pre.tzst` | `imp-pre.tzst` | https://doi.org/10.5281/zenodo.7362094 |
| `goi_meta.csv` | `metadata.csv` | https://doi.org/10.5281/zenodo.7362094 |
| `danish.zip` | `3_years_3021_smart_heat_meters_residential_denmark.zip` | https://doi.org/10.5281/zenodo.6563114 |

SHA-256 checksums of the files that were used:

```
f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1  uci.zip
50ef5178c5d4ce18b0d0480140e83349d1b058f10b4b1e59b9e8698a7b8e417b  bdg2.zip
a1bce05764a90fde8fb43d084fcddda1739bc6c3be70f44ef151b436a311d974  london.zip
002a063dcea0f6225498816308e458b3bb93f9eaefbdc79f3cfdc605a330fb6a  swiss.zip
23f6061bf3ef9e69687f23cc48aa27446155f5cac800ad0d87ceef284fc74cd7  goi_pre.tzst
dcb3792e6967317221976cc78ac02d15dd9463020f81aa5b97dd081235e88387  goi_meta.csv
2db920df7cd35f8f529cbaf917e97b41fec9f3562de800e4f021ca26afe8a958  danish.zip
```

The files need about 6 GB, and the intermediate results need about 2 GB.

`prep.py` applies the filters of Supplementary Section S3 and writes one file `NAME.npz` for each population. Its array `X` contains the hourly values as 32-bit numbers with the shape buildings x weeks x 168, where each week begins on Monday at 0:00. Other populations can be used in the same format.

## All steps

```
cd code
JOBS=4 bash run_all.sh RAW WORK
```

`WORK` is a folder for the intermediate results, and `JOBS` is the number of parallel processes. The paths must not contain spaces. The script performs the stages `data`, `main`, `more`, `extra`, `llm`, and `collect` in this order and does not repeat parts whose result file exists. Single stages can be given as further arguments, for example `bash run_all.sh RAW WORK data main`. Each stage needs the results of the stages before it.

| Stage | Result |
|---|---|
| `data` | `WORK/pop/`: hourly arrays of the eight populations |
| `main` | `WORK/main/`: reports and scores of 18 methods for eight populations and three random splits |
| `more`, `extra` | `WORK/more/`, `WORK/extra/`: further experiments |
| `llm` | `WORK/more/llm_*.jsonl`: selections of the language models |
| `collect` | `results/tables/table_*.csv`, `results/stated_values.txt`, `figures/*.pdf`, and the data files that the figure scripts read |

The CSV files contain the numbers of the tables in the article (I, III, IV, V) and in the supplementary material (S1, S5 to S33). The other tables contain definitions. Messages of the experiments are written to `WORK/log/`.

## Splits and averages

The scripts contain the following conditions as fixed values.

- **Split.** `Pop(path, seed)` in `core.py` randomly assigns one half of the buildings to the reference group and the other half to the test group. The three splits have the seeds 0, 1, and 2.
- **Weeks.** The first week serves only to compute weekly changes. The report weeks are the last 20 weeks (ten in London) for which a test after 26 weeks is possible. All models are trained only with reference buildings and with the weeks before the first report week.
- **Reports.** For each split, `P.reports(150, 2)` selects 150 test buildings, or all of them if there are fewer, and two report weeks for each building, which leads to 6,774 reports in total.
- **Test.** Each report is tested 1, 4, 12, and 26 weeks later among 50 buildings. The other 49 buildings are drawn from all other test buildings of the split, and the expectation over these draws and over random ties is computed exactly (`score` in `lineup.py`).
- **Averages.** The rate of a population is the mean of all reports of the three splits and of the four horizons. Means of several populations give the same weight to each population.
- **Significance.** The rates of a building are averaged before the Wilcoxon signed-rank test, and the p values are corrected with the method of Holm for 17 comparisons (`collect.py`).
- **Design decisions.** The settings were chosen with the populations `uci`, `bdg_electricity`, `bdg_chilledwater`, and `bdg_steam` (`settings.py`, `network_settings.py`) and with splits that are not part of the main comparison. The other four populations serve only for the evaluation.

## Experiments and tables

The first lines of each script contain its arguments. Table and section numbers with the letter S refer to the supplementary material. "All" stands for the reports of the three splits in the eight populations, "one quarter" for every fourth of these reports, and "first split" for all reports of the split with the seed 0.

| Script and part | Reports | Results |
|---|---|---|
| `run_main.py` | All | Tables I, IV, S6 to S11, S13, S14, S30, S33; Figs. 3, 4(b), 4(c), 6(c), 6(d), S1 |
| `further.py indep` | All | Table S12; Fig. 3(c) |
| `versions.py full` | All | Row "All 48 traits" of Table S7 |
| `defects.py` | First split | Table S15; Fig. 5(b) |
| `versions.py strong` | First split | Table S16 |
| `run_more.py ablate`, `further.py strongest` | One quarter | Table S17; Fig. 4(d) |
| `versions.py evidence` | One quarter | Table S17; Fig. 5(a) |
| `selection_details.py single`, `dependence.py` | One quarter | Table S18; search size in Table V |
| `readers.py` | All | Tables S19, S23, S24; Figs. 5(b), 5(d) |
| `run_more.py lookalike` | One quarter | Table S20; Fig. 5(b) |
| `groups.py similar`, `versions.py site` | First split | Table S21; Fig. 5(b) |
| `groups.py seasons` | First split | Table S22 |
| `reread.py` | All | Tables S24 (inverted judgments), S25, S29; Figs. 5(c), 6(a), 6(b) |
| `run_more.py length`, `versions.py length1` to `length10` | 100 in each of three populations | Table S26; Fig. 4(e) |
| `run_more.py history` and `library`, `panels.py` | 100 in each of three populations | Table S26; Figs. 5(e), 5(f) |
| `run_more.py transfer` | 60 in each population | Table S27 |
| `run_more.py nolevel`, `selection_details.py plain` | 100 in each population | Table S28 |
| `further.py tariff`, `selection_details.py tariff5` | All | Table S29 |
| `run_more.py dial`, `further.py cap`, `versions.py capsave`, `caps_and_new_customers.py` | 100 in each of three populations | Table S31; Fig. 6(e) |
| `run_llm.py` | 40 in each of three populations | Table S32 |
| `settings.py` | 200 in each of four populations and two other splits | Table S5 |
| `theory.py` | None | Table S1; Fig. 4(a) |
| `figdata.py`, `example.py` | 50 homes | Fig. 2; Table III |
| `gap_check.py` | First split | Section S3 |
| `further.py fresh` | First split | Section S7 |

The test group of `bdg_steam` contains 99 buildings. Therefore, the experiments with 100 or 200 reports use 99 or 198 reports in this population.

`collect.py`, `tables.py`, and `stated_values.py` gather these results in the tables and in the numbers of the text, and `thumbs.py` provides the small pictures of Fig. 1. `network_settings.py` examines the training of the compared networks and is not part of `run_all.sh`.

After the stage `data`, one population and split of the main comparison is computed with the following command, which also prints the rates of all methods:

```
cd code
python run_main.py WORK WORK/main bdg_steam 0
```

After the stage `main`, `python verify.py WORK` computes a sample of these scores with separate code.

## Constants that are not stated in the article

- The compared networks are trained with 64 pairs of weeks for each step and a weight decay of 0.01. The counts are multiplied by 2 in the cross-entropy, and the rate for 400 pairs of the third group is determined every 200 steps (400 steps in the training with 8,000 steps).
- In the experiment on the number of sentences (`run_more.py length`), the Selection network is trained for 2,500 steps. In all other experiments, its training has 4,000 steps, as stated in Supplementary Section S5.
- The classifier behind SHAP and LIME has a learning rate of 0.15, at least five examples in each leaf, and a feature fraction of 0.5. The weeks of the described building are repeated six times.
- The similar histories in Fig. 5(a) are selected from 6,000 pairs of weeks for each horizon. For the other buildings, eight histories are transferred to each of 150 reference buildings.
- In the first row of Table S20, 24 weeks are simulated for each similar reference building and horizon.

## Names

The code uses short names that differ from those of the article.

| Code | Article |
|---|---|
| `uci`, `bdg_electricity`, `bdg_chilledwater`, `bdg_steam`, `london`, `swiss`, `spain`, `denmark` | Portugal, Electricity, Cooling, Steam, London, Zurich, Spain, Denmark |
| `Weekly change` | Weekly changes |
| `Extreme x reliable` | Extreme and persistent |
| `Fixed questions` | Same traits for all |
| `Track record` | Rare and repeated |
| `LORE rule` | LORE |
| `Contrastive caption` | Contrastive selection |
| `Self-retrieval captioner` | Self-retrieval network |
| `Speaker network` | Selection network |
| `Querier network` | Sequential network |
| `Hindsight` | Report with hindsight (Supplementary Table S7) |
| seed | Random split |
| lag, `LAGS` | Horizon |
| line-up | Test with $M$ buildings |
| strangers, crowd | Other buildings, simulated later weeks of the other buildings |
| `dial` | Cap on the predicted identification rate |
| win rate, pick | Identification rate |
| `SecondVisit`, visit | Forecast model with simulated later weeks, one simulated week |

`code/names.py` contains the names of populations, methods, and traits for the tables and figures.

## Third-party material

The font Inter in `figures/fonts/` is distributed under the SIL Open Font License (`figures/fonts/LICENSE_Inter.txt`).
