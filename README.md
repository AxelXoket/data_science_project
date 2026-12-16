# Comeback Lab

**Can a professional League of Legends team win after trailing in gold at minute 15?**

Two teams in the 2025 Turkish league trailed by exactly 1,131 gold. Misa Esports recovered. Papara SuperMassive lost. Start in **Overview** to compare their scoreboards, then use **Predict** to change one input at a time. Both examples come from the training season.

| Project | Details |
| --- | --- |
| Course | Programming for Data Science |
| Name | |
| Student number | |
| Repository | [data_science_project](https://github.com/AxelXoket/data_science_project) |
| Streamlit app | Pending deployment |

## Run locally

Tested on Windows with Python 3.14.0 and the packages pinned in [requirements.txt](requirements.txt). The app reads a local CSV and trains the model on first use. No API key is required.

From the repository root in PowerShell, use the last command if the environment already exists. For a new installation, use all three commands with Python 3.14 and uv installed.

```powershell
uv venv --python C:/Python314/python.exe .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
& (Resolve-Path .venv/Scripts/python.exe).Path -B -m streamlit run app.py
```

Open the local URL printed by Streamlit. On Community Cloud, select the main branch, `app.py` and Python 3.14. Verify the public link in a private window.

## From scoreboard to label

[ChainCC's League of Legends esports match dataset](https://chaincc.lol/free/data) supplies two team rows per game. The [2025](https://chaincc.lol/data/chaincc-teams-2025.csv.gz) and [2026](https://chaincc.lol/data/chaincc-teams-2026.csv.gz) team exports were retrieved on 16 December 2026 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). ChainCC describes [its upstream sources](https://chaincc.lol/about/methodology), including Oracle's Elixir.

The two exports contained 40,038 rows for 20,019 games. I paired opposing sides by game ID and checked their results, gold totals and score differences. I excluded 991 games with entirely empty early snapshots stored as zeros, one missing the 10-minute reading, one ending before 15 minutes and two tied at that point. A zero kill count remains valid.

The [study CSV](data/comebacks_15m.csv) contains one row per trailing team, with 5,002 wins and 14,022 losses from 11 January 2025 through 6 December 2026. The target, `comeback_win`, is 1 if that team eventually won the game and 0 otherwise. The prediction concerns one game within a series.

| Input | Meaning |
| --- | --- |
| `side` | Blue or Red, encoded using the training set |
| `gold_deficit_15` | Opponent gold minus team gold at 15 minutes, strictly positive |
| `gold_swing_10_15` | Change in the team's signed gold difference from 10 to 15 minutes |
| `xp_diff_15` | Experience difference, team minus opponent |
| `cs_diff_15` | Creep score difference, team minus opponent |
| `kills_15`, `deaths_15` | Separate team counts at 15 minutes |

For a team leading by 166 at minute 10 and trailing by 1,131 at minute 15, the swing is `-1131 - 166 = -1297`. The same team stays the reference throughout. Game ID, date, competition and patch serve as metadata only. Game duration checks eligibility. The final result and endgame statistics never enter the feature matrix.

To recreate the CSV from matching local exports, put both downloaded files in a folder named `source` and choose a fresh destination. The live downloads can change.

```powershell
& (Resolve-Path .venv/Scripts/python.exe).Path -B -m services.comebacks.prepare source rebuilt.csv
Get-FileHash -LiteralPath rebuilt.csv,data/comebacks_15m.csv
```

The study CSV has SHA-256 `8ba36e8710e180e602d914f517a1f8050fb3b4afdded3f2ac6614bb33091cfe0`.

## Model and evaluation

**Charts** compares the gold deficit by outcome and relates it to experience. **Preparation** shows the eligibility filter, the map-side indicator, descriptive gold bands, training correlations and numeric ranges. The model uses exact gold amounts. Trees split one feature at a time, so different measurement units do not require scaling. **Importance** ranks all seven inputs using training-only reductions in impurity. Correlation between gold deficit and swing can divide importance between them.

I used the first nine months of 2025 for a chronological comparison. On the remaining 736 games of 2025, weighting the classes increased balanced accuracy from 54.14% to 64.31%. It caught 147 of 218 comebacks, up from 29, while false alarms rose from 26 to 201. I chose balanced accuracy because a model can get most games right by missing every comeback.

The final pipeline learned the side encoding and a balanced Random Forest on all 9,235 games of 2025. It uses 160 trees, a minimum of 25 observations per leaf and seed 42. The forest can capture interactions between gold, experience and farm. The same fitted pipeline processes the 9,789 games of 2026 and form entries. No game ID crosses the split.

| 2026 results | Accuracy | Error | Recall | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 68.92% | 31.08% | 59.85% | 65.94% |
| Always predict a loss | 74.48% | 25.52% | 0.00% | 50.00% |

The forest caught 1,495 comebacks, missed 1,003, raised 2,039 false alarms and correctly called 5,252 losses. Precision was 42.30%. A higher comeback score indicates stronger model support. Class weighting makes the score unsuitable as a calibrated win probability.

The model applies to historical professional games. Teams repeat and competition coverage changes. All 817 LPL games in the 2025 export lacked usable snapshots, while 553 LPL games entered the test set. **Model** shows that subset separately. Do not generalize these results to ranked solo play.

## Checks

Run the data tests, evaluation and Streamlit walkthrough from the repository root.

```powershell
& (Resolve-Path .venv/Scripts/python.exe).Path -B -m unittest -v services.comebacks.test_study services.comebacks.test_app
```

The walkthrough covers all six sections, the two historical examples, edited inputs, prediction scores and test metrics. The evaluation checks that replacing holdout observations leaves training importances unchanged.

## References

- ChainCC, [team records and license](https://chaincc.lol/free/data). Changes to these records are described above.
- [Streamlit tabs](https://docs.streamlit.io/develop/api-reference/layout/st.tabs), [Altair charts](https://docs.streamlit.io/develop/api-reference/charts/st.altair_chart) and [AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest).
- Scikit-learn, [data leakage](https://scikit-learn.org/stable/common_pitfalls.html), [Random Forest classifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) and [balanced accuracy](https://scikit-learn.org/stable/modules/model_evaluation.html#balanced-accuracy-score).
- TCL examples, [Misa Esports vs BBL Dark Passage](https://www.sheepesports.com/en/all/matches/TCL%2F2025%20Season%2FSpring%20Split_Week%205_4) and [Papara SuperMassive game history](https://stature.gg/lolesports/teams/Papara-SuperMassive?season=2025&teamName=Papara+SuperMassive).

## AI Use Statement

I used OpenAI Codex to research datasets, define the comeback cohort, prepare the CSV, write the Streamlit application, implement the model and tests, and draft this README. Automated checks compared the rebuilt CSV against the prepared file, recomputed the confusion counts, checked train/test isolation and exercised example predictions in Streamlit and a local browser. These checks do not establish independent authorship or personal understanding.

Comeback Lab is independent. Riot Games does not endorse or sponsor it. League of Legends and Riot Games are trademarks of Riot Games, Inc.
