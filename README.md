<h1 align="center">Comeback Lab</h1>

<p align="center"><strong>Predicting comebacks in professional League of Legends from the 15-minute scoreboard</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-801C40?style=flat-square&amp;labelColor=42213D" alt="Python 3.14">
  <img src="https://img.shields.io/badge/Streamlit-1.68.0-801C40?style=flat-square&amp;labelColor=42213D" alt="Streamlit 1.68.0">
  <img src="https://img.shields.io/badge/model-Random_Forest-801C40?style=flat-square&amp;labelColor=42213D" alt="Random Forest">
  <img src="https://img.shields.io/badge/pro_games-19%2C024-801C40?style=flat-square&amp;labelColor=42213D" alt="19,024 professional games">
  <img src="https://img.shields.io/badge/tests-22_passed-801C40?style=flat-square&amp;labelColor=42213D" alt="22 tests passed">
</p>

<p align="center">
  <img src="assets/banner.svg" alt="Seven games with a 1,121 gold deficit at 15:00. Four comebacks and three losses." width="820">
</p>

---

In **7 games**, one team trailed by exactly **1,121 gold** at 15 minutes.
Four of those teams came back to win. Three lost.

[Open Comeback Lab](https://comeback-lab.streamlit.app/) to see how experience,
farm and kills change the picture. On the [2026 test](#results),
the Random Forest caught 1,495 of 2,498 comebacks and raised 2,039 false alarms.

## Quick Start

I tested the app on Windows with **Python 3.14.0** and the versions in
[requirements.txt](requirements.txt). Run these commands in PowerShell
from the repository root.

**First run.** Install Python 3.14 and [uv](https://docs.astral.sh/uv/)
if needed. Adjust the Python path if your installation is elsewhere.

```powershell
uv venv --python C:/Python314/python.exe .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

**Start the app.** For an existing environment, start here.

```powershell
& (Resolve-Path .venv/Scripts/python.exe).Path -B -m streamlit run app.py
```

Open the local URL printed by Streamlit.

### Try a prediction

Compare two other scoreboards in **Overview**. In separate games in the
2025 Turkish league, Misa Esports and Papara SuperMassive both trailed by
**1,131 gold** at 15 minutes. Misa had **zero kills** and won. SuperMassive
had **seven** and lost. Both games come from the training season.

1. Open **Predict**, select **Misa Esports** and click **Predict outcome**.
   The model returns **Comeback win** with a score of **55.2%**.
2. Change only **Gold deficit at 15:00** from `1131` to `2000` and predict
   again. The call changes to **Loss** and the score falls to **47.8%**.
3. Select **Papara SuperMassive** and click **Predict outcome** again.
   The model returns **Loss** with a score of **41.9%**.

Changing the deficit also changes the gold swing calculated from the
10-minute reading. These scores measure support for a comeback in a
class-weighted forest. They are **not calibrated win probabilities**.

## Features

- **Overview** compares the two TCL games and shows how often teams recovered
  at each level of gold deficit in 2025.
- **Charts** plots the spread of gold deficits for wins and losses, then pairs
  each deficit with the difference in experience. In 2025, larger deficits
  tended to go with lower XP differences (Pearson r = -0.72). Among teams
  trailing by 1,001 to 2,000 gold, 153 of 400 with an XP lead won (38.25%).
  With XP tied or behind, 581 of 2,132 won (27.25%). Other differences
  between the teams could also explain this gap.
- **Preparation** shows which games qualified, how map side is encoded,
  and the training ranges and correlations of the six numeric inputs.
  Gold bands group games for display. The model sees the exact amounts.
- **Importance** ranks the seven inputs by how much their splits reduce
  impurity in the training data. Gold deficit and gold swing share information,
  so the forest can split their importance between them.
- **Model** compares the forest with a rule that always predicts a loss.
  Inspect the mistakes by outcome and the results for leagues new in 2026.
- **Predict** starts from either historical scoreboard or a custom one.
  The same fitted model handles all three. Test accuracy and error stay
  visible beside the prediction.

## Architecture

```text
       ChainCC exports
         2025 + 2026
              |
         prepare.py
      pair both sides
              |
      comebacks_15m.csv
      one row per game
              |
          study.py
      split by game date
        /          \
    2025 fit    2026 test
        \          /
        app.py + views.py
       six Streamlit tabs
```

Streamlit reads the bundled CSV and caches the fitted pipeline when a tab
first needs it. No API key or separate prediction server is required.

## Results

**How many comebacks did the model catch?** In 2026, the trailing team won
2,498 of 9,789 games. The forest caught **1,495** of those wins and missed
**1,003**. Calling every game a loss scored higher on accuracy and missed
every comeback.

| 2026 test | Forest | Always loss |
| --- | ---: | ---: |
| Accuracy | 68.92% | 74.48% |
| Error | 31.08% | 25.52% |
| Recall | 59.85% | 0.00% |
| Balanced accuracy | 65.94% | 50.00% |

| Actual | Win call | Loss call |
| --- | ---: | ---: |
| Comeback | 1,495 | 1,003 |
| Loss | 2,039 | 5,252 |

The forest raised **2,039 false alarms**. Only **42.30%** of its win calls
were right. I used balanced accuracy to give wins and losses equal weight
when comparing models.

### Why a Random Forest?

The same gold deficit can come with very different experience and farm.
Trees can learn these combinations without scaling the inputs. I compared
two forests using the first nine months of 2025 for training and the last
736 games of that year for validation. The first forest gives every game
equal weight. The second gives each outcome class equal total weight.

| 2025 validation | Equal | Balanced |
| --- | ---: | ---: |
| Wins caught out of 218 | 29 | 147 |
| False alarms | 26 | 201 |
| Balanced accuracy | 54.14% | 64.31% |

### Why split by date?

The question is whether last season's scoreboards help predict the next
season. A random split across both years could put later patches in training
and earlier games in the test. I kept the cutoff at **1 January 2026**,
without shuffling. The calendar fixes this split. Seed 42 controls the
randomness inside the forest.

For comparison, I also held out 736 games at random within 2025 using
`train_test_split` with `random_state=42` and stratification by outcome.
Each comparison fits a fresh encoder and forest on the other 8,499 games.
With balanced weights, balanced accuracy was **69.30%** on the random sample
and **64.31%** on the last quarter. The samples differ in patch coverage
and comeback counts (200 vs 218), so the gap cannot be attributed to
timing alone. Only the last-quarter comparison informed the weight choice.

I chose balanced class weights and fitted the side encoder and forest on
all **9,235 games from 2025**. I used 160 trees, at least 25 observations
per leaf. The 2026 test games share no game IDs with training.
The prediction form uses that same fitted pipeline.

## Known Limitations

Teams recur across seasons, patches change and league coverage shifts.
All 817 LPL games in the 2025 export lacked usable early readings. The
2026 test includes 553 LPL games. **Model** reports this group separately.
These results describe professional games and do not transfer directly to
ranked solo play.

## Dataset

I downloaded the [2025](https://chaincc.lol/data/chaincc-teams-2025.csv.gz)
and [2026](https://chaincc.lol/data/chaincc-teams-2026.csv.gz) team files from
[ChainCC's League of Legends esports match dataset](https://chaincc.lol/free/data)
on 16 December 2026 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
ChainCC lists Oracle's Elixir among its [upstream sources](https://chaincc.lol/about/methodology).

Each row in [comebacks_15m.csv](data/comebacks_15m.csv) represents the team
behind in gold at 15:00 in **one game** of a series. The target
`comeback_win` is `1` if that team won the game and `0` if it lost.
The file covers 11 January 2025 through 6 December 2026 and contains
**5,002 wins** and **14,022 losses**.

The 2026 games include **21 patch codes** absent from the 2025 training
data. This lets analysts check whether patterns from earlier games still
help on newer patches. Viewers can compare a 15-minute lead with recent
professional results. The bundled CSV is a snapshot through 6 December
2026. Later matches and patches are outside this evaluation.

### Which games count?

I paired the 40,038 team rows by game ID and checked that the two sides
agreed on the result, gold totals and score differences. A team can have
zero kills. Two teams with zero gold at minute 10 indicate missing data.

| Selection | Games |
| --- | ---: |
| Paired games from both seasons | 20,019 |
| Excluded because all early readings were zero | 991 |
| Excluded because the 10-minute reading was missing | 1 |
| Excluded because the game ended before 15:00 | 1 |
| Excluded because the teams were tied at 15:00 | 2 |
| **Games retained** | **19,024** |

### What the model sees

| Input | Meaning for the team behind at 15:00 |
| --- | --- |
| `side` | Blue or Red, encoded on the training set |
| `gold_deficit_15` | Opponent gold minus team gold, always positive |
| `gold_swing_10_15` | Signed gold difference at 15:00 minus the difference at 10:00 |
| `xp_diff_15` | Experience at 15:00, team minus opponent |
| `cs_diff_15` | Creep score at 15:00, team minus opponent |
| `kills_15` | Team kills at 15:00 |
| `deaths_15` | Team deaths at 15:00 |

Misa led by 166 gold at 10:00 and trailed by 1,131 at 15:00. Keeping Misa
as the reference team gives a swing of `-1131 - 166 = -1297`. Enter `166`
and `1131` in the form. The app computes the swing.

Game ID, date, competition and patch are metadata. Duration determines
eligibility. The final result supplies the label. None of these fields or
the endgame statistics enter the model.

## Project Structure

```text
app.py                     Streamlit entry point and cache
requirements.txt           Tested package versions
.streamlit/config.toml     App theme and runtime settings
assets/banner.svg          README artwork
data/comebacks_15m.csv     Prepared study data
services/comebacks/
    prepare.py             Team pairing, eligibility and target
    study.py               Feature construction, training and evaluation
    views.py               Charts, tables and prediction form
    style.css              Layout and colors
    offline.py             Network restrictions for local tests
    test_study.py          Data, model and evaluation checks
    test_app.py            Streamlit walkthrough
```

## Verification

Run the 22 tests from the repository root.

```powershell
& (Resolve-Path .venv/Scripts/python.exe).Path -B -m unittest -v services.comebacks.test_study services.comebacks.test_app
```

The walkthrough covers all six tabs, both historical examples, edited
inputs, prediction scores and test metrics. A separate check replaces
test observations and verifies that training feature importances stay
unchanged. The validation test checks the outcome counts for each split
and rejects any attempt to include the 2026 season.

<details>
<summary><strong>Rebuild the CSV from the two ChainCC exports</strong></summary>

Place `chaincc-teams-2025.csv.gz` and `chaincc-teams-2026.csv.gz` in
`source/`. Use a fresh output path. The preparation script refuses to
overwrite an existing file.

```powershell
& (Resolve-Path .venv/Scripts/python.exe).Path -B -m services.comebacks.prepare source rebuilt.csv
Get-FileHash -LiteralPath rebuilt.csv,data/comebacks_15m.csv
```

The exports can change. With the original downloads, the rebuilt file
and the bundled CSV share this SHA-256 digest.

```text
8ba36e8710e180e602d914f517a1f8050fb3b4afdded3f2ac6614bb33091cfe0
```

</details>

## Course Project

| Project | Details |
| --- | --- |
| Course | Programming for Data Science |
| Name | Mehmet Çağrı Akpınar |
| Student number | 0515240045 |
| Repository | [Comeback Lab on GitHub](https://github.com/AxelXoket/data_science_project) |
| Streamlit app | [Open Comeback Lab](https://comeback-lab.streamlit.app/) |

Streamlit Community Cloud runs `app.py` from the `main` branch on Python 3.14.

## References

- ChainCC, [team records and license](https://chaincc.lol/free/data). See [Dataset](#dataset) for the changes to these records.
- [Streamlit tabs](https://docs.streamlit.io/develop/api-reference/layout/st.tabs), [Altair charts](https://docs.streamlit.io/develop/api-reference/charts/st.altair_chart) and [AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest).
- Scikit-learn, [data leakage](https://scikit-learn.org/stable/common_pitfalls.html), [Random Forest classifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) and [balanced accuracy](https://scikit-learn.org/stable/modules/model_evaluation.html#balanced-accuracy-score).
- TCL, 30 April 2025. [Misa Esports vs BBL Dark Passage](https://gol.gg/game/stats/66818/page-game/) and the [Sheep Esports match record](https://www.sheepesports.com/en/all/matches/TCL%2F2025%20Season%2FSpring%20Split_Week%205_4).
- TCL, 31 August 2025. [Papara SuperMassive vs ULF Esports, game four](https://gol.gg/game/stats/71924/page-game/) and [Papara SuperMassive game history](https://stature.gg/lolesports/teams/Papara-SuperMassive?season=2025&teamName=Papara+SuperMassive).

## AI Use Statement

I used OpenAI Codex to research datasets, define the comeback cohort, prepare the CSV, write the Streamlit application, implement the model, validation comparisons and tests, draft this README and design the interface, charts and SVG banner. Automated checks compared the rebuilt CSV against the prepared file, recomputed the confusion counts, checked train/test isolation and exercised example predictions in Streamlit and a local browser. I also checked the layout at desktop and mobile widths. These checks do not establish independent authorship or personal understanding.

---

Comeback Lab is independent. Riot Games does not endorse or sponsor it. League of Legends and Riot Games are trademarks of Riot Games, Inc.
