"""Six views over the same time split and fitted classifier."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from . import study as s

WINE = "#801C40"
PLUM = "#42213D"
BLUE = "#465E89"
PAPER = "#F6F4F5"
SOURCE = "https://chaincc.lol/free/data"
EXAMPLES = {"Misa Esports": "LOLTMNT04_109365", "Papara SuperMassive": "LOLTMNT04_130103"}


def header():
    st.html(Path(__file__).with_name("style.css"))
    st.html("""
    <div class="lab-brand">
      <div class="lab-logo">
        <span class="lab-mark" aria-hidden="true"></span>
        Comeback Lab
      </div>
      <div class="lab-league">League of Legends</div>
      <div class="lab-time"><span>2025 / 2026</span><b>15:00</b></div>
    </div>""")


def footer():
    st.html(f"""<div class="lab-foot">
    Adapted from <a href="{SOURCE}">ChainCC team data</a> ·
    <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> ·
    Filtered games, one trailing side per game, derived gold changes.
    <br>Comeback Lab is independent and is not endorsed or sponsored by Riot Games.
    League of Legends and Riot Games are trademarks of Riot Games, Inc.</div>""")


def title(heading, detail):
    st.html(f'<h2 class="lab-title">{heading}</h2><p class="lab-sub">{detail}</p>')


def stats(items):
    tiles = "".join(f'<div class="lab-stat"><b>{value}</b><span>{name}</span></div>'
                    for name, value in items)
    st.html(f'<div class="lab-stats">{tiles}</div>')


def curve(train):
    # Bands are categorical here, so each bar gets equal width.
    marks = []
    for label, row in s.band_stats(train).iterrows():
        marks.append(f"""
          <div class="lab-band" title="{int(row['sum']):,} wins in {int(row['size']):,} games">
            <b>{row['mean']:.1%}</b>
            <div style="height:{row['mean']*160:.3f}%"></div>
            <small>{label}</small>
          </div>""")
    return '<div class="lab-bars">' + "".join(marks) + '</div>'


def overview(games, train):
    st.html(f"""
    <div class="lab-hero">
      <div>
        <div class="lab-kicker">Professional play &nbsp; / &nbsp; Minute 15</div>
        <h1>Down in gold.<br><span class="lab-accent">Still in it?</span></h1>
        <p>How often does the team behind at 15 minutes win?
        Compare two seasons of pro League of Legends.</p>
      </div>
      <figure><div class="lab-tag">Win rate by gold deficit <span>2025</span></div>
        {curve(train)}
        <figcaption>Each band includes its upper limit. Wins become rarer as the deficit grows.</figcaption>
      </figure>
    </div>""")
    wins = games[s.TARGET].sum()
    stats([("Games", f"{len(games):,}"), ("Losses", f"{len(games) - wins:,}"),
           ("Comebacks", f"{wins:,}"), ("Comeback rate", f"{wins/len(games):.2%}")])

    title("Same deficit, different ending", "Both teams trailed by 1,131 gold. Which one recovered?")
    examples = games.set_index("game_id")
    for column, (name, game_id) in zip(st.columns(2), EXAMPLES.items()):
        row = examples.loc[game_id]
        tint = BLUE if row.side == "Blue" else WINE
        with column:
            st.html(f"""<div class="lab-match" style="--team:{tint}">
              <header><span>{row.side} side</span><span>TCL · {row.date:%d %b %Y}</span></header>
              <strong>{name}</strong>
              <div class="lab-chips">
                <div><small>Gold</small><b>-{row.gold_deficit_15:,}</b></div>
                <div><small>XP</small><b>{row.xp_diff_15:+,}</b></div>
                <div><small>CS</small><b>{row.cs_diff_15:+,}</b></div>
                <div><small>Kills / deaths</small><b>{row.kills_15} / {row.deaths_15}</b></div>
              </div></div>""")
    if st.checkbox("Reveal both results"):
        st.write("Misa Esports came back. Papara SuperMassive lost the fourth game.")
        st.caption("Try either example in Predict. Both belong to training.")
    title("Inside the dataset", "Each row follows one trailing team through one professional game.")
    st.markdown(f"[ChainCC's League of Legends esports match dataset]({SOURCE}) · "
                f"{games.patch.nunique()} patch codes · {games.league.nunique()} competition codes")
    st.write(f"**{len(games):,} rows × {games.shape[1]} columns** · "
             f"{games.date.min():%d %b %Y} to {games.date.max():%d %b %Y}")
    new_patches = set(games.patch) - set(train.patch)
    st.write(f"The 2026 season includes {len(new_patches)} patch codes absent from training. "
             "Analysts can check whether earlier patterns survive patch changes. "
             "Viewers can judge a gold lead against recent professional games.")
    st.markdown("**Target** · `comeback_win` records a win (1) or loss (0).  \n"
                "**Predictors** · " + ", ".join(s.LABELS.values()) + ".")
    st.caption("Game ID, date, league and patch stay outside the model.")
    st.dataframe(games.head(12), hide_index=True, height=255)
    with st.expander("Inspect data types and summary statistics"):
        st.dataframe(pd.DataFrame({"Type": games.dtypes.astype(str),
                                  "Missing": games.isna().sum()}))
        st.dataframe(games.describe().T)
        st.caption("XP means experience. CS counts minion and jungle monster farm.")


def chart(plot, alt_text, height=310):
    styled = (plot.properties(height=height, background=PAPER)
              .configure_view(stroke=None)
              .configure_axis(labelColor=PLUM, titleColor=PLUM, gridColor="#D8CED6",
                              tickColor="#927E8F", domain=False, titlePadding=12,
                              labelPadding=6, labelFontSize=12, titleFontSize=12)
              .configure_legend(labelColor=PLUM, orient="top", title=None,
                                symbolType="square", symbolOpacity=1, labelFontSize=13))
    st.altair_chart(styled, width="stretch", theme=None, alt=alt_text)


def charts(train):
    title("What separates a comeback?", "Explore 2025 games. The 2026 test season stays separate.")
    data = train.assign(Outcome=train[s.TARGET].map({0: "Loss", 1: "Comeback"}))
    color = alt.Color("Outcome:N", scale=alt.Scale(domain=["Comeback", "Loss"], range=[WINE, BLUE]))
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Gold deficit by outcome")
        box = alt.Chart(data).mark_boxplot(size=50, extent=1.5, median={"color": PAPER},
                                           outliers={"shape": "square", "size": 14, "opacity": .6}).encode(
            x=alt.X("Outcome:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("gold_deficit_15:Q", title="Gold behind at 15:00"), color=color)
        chart(box, "Gold deficits for wins and losses")
        med = data.groupby(s.TARGET).gold_deficit_15.median()
        st.write("Boxes compare the middle half of each class. "
                 f"Median deficits were {med[1]:,.0f} for wins and {med[0]:,.0f} for losses. "
                 "Overlap makes gold alone unreliable for individual calls.")
    with right:
        st.subheader("Gold deficit and experience")
        points = alt.Chart(data).mark_square(size=18, opacity=.42).encode(
            x=alt.X("gold_deficit_15:Q", title="Gold behind at 15:00"),
            y=alt.Y("xp_diff_15:Q", title="XP difference at 15:00"),
            color=color, tooltip=["Outcome", "gold_deficit_15", "xp_diff_15", "league"])
        chart(points, "Gold deficit against experience difference", 310)
        cohort = data[data.gold_deficit_15.between(1001, 2000)]
        rates = cohort.groupby(cohort.xp_diff_15 > 0)[s.TARGET].mean()
        correlation = data.gold_deficit_15.corr(data.xp_diff_15)
        st.write("Each square pairs gold deficit with XP difference (team minus opponent). "
                 f"Larger gold deficits tend to accompany lower XP differences (r = {correlation:.2f}). "
                 "XP may help distinguish wins at similar gold deficits.")
        st.caption("Win rate when 1,001 to 2,000 gold behind, by XP position")
        st.markdown(f"**Ahead {rates[True]:.2%}** · **Tied or behind {rates[False]:.2%}**")
    st.caption("Neither chart establishes causation.")


def preparation(train, model):
    title("From two teams to one observation", "Choose the trailing side before looking at the winner.")
    st.markdown("**01 &nbsp; Check the snapshots**")
    st.write("Both teams need real gold readings at each checkpoint. "
             "Zero kills are possible. Zero total gold signals missing measurements.")
    st.dataframe(pd.DataFrame({
        "Raw games": [20019], "Empty snapshots": [991], "Missing minute 10": [1],
        "Too short": [1], "Tied at 15": [2], "Retained": [19024]
    }), hide_index=True)
    st.caption("No missing cells remain. Imputing entire scoreboards would invent game states.")
    left, right = st.columns(2, gap="large")
    example = train.groupby("side", sort=True).head(2)
    with left:
        st.markdown("**02 &nbsp; Encode map side**")
        encoded = model.named_steps["prepare"].transform(example[s.FEATURES])
        st.dataframe(pd.DataFrame({"Before": example.side, "After · Red": encoded[:, 0].astype(int)}),
                     hide_index=True)
        st.write("The forest needs numeric input. Training learns one binary indicator. "
                 "The test set and form reuse it unchanged.")
    with right:
        st.markdown("**03 &nbsp; Group gold deficits**")
        st.dataframe(pd.DataFrame({"Before · gold": example.gold_deficit_15,
                                   "After · range": s.bands(example)}), hide_index=True)
        st.write("Fixed bands include the upper limit. "
                 "They make win rates comparable in Overview. "
                 "The model keeps exact gold amounts to preserve detail.")
    title("Do the inputs overlap?", "Pearson correlations between numeric inputs, training season only.")
    corr = train[s.NUMERIC].corr()
    long = corr.rename_axis("row").reset_index().melt(id_vars="row", var_name="col", value_name="r")
    short = dict(zip(s.NUMERIC, ["Gold", "Swing", "XP", "CS", "Kills", "Deaths"]))
    long["row"] = long.row.map(short)
    long["col"] = long.col.map(short)
    left, right = st.columns(2, gap="large")
    with left:
        order = list(short.values())
        base = alt.Chart(long).encode(x=alt.X("col:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                                      y=alt.Y("row:N", sort=order, title=None))
        heat = base.mark_rect(stroke=PAPER, strokeWidth=1).encode(color=alt.Color(
            "r:Q", legend=None, scale=alt.Scale(
                type="threshold", domain=[-.65, -.4, -.15, .15, .4, .65],
                range=[BLUE, "#A4B5D2", "#D1D8E6", PAPER, "#E4CDD6", "#CFA0B2", WINE])))
        text = base.mark_text(fontSize=12).encode(
            text=alt.Text("r:Q", format=".2f"),
            color=alt.condition((alt.datum.r < -.65) | (alt.datum.r >= .65),
                                alt.value(PAPER), alt.value(PLUM)))
        chart(heat + text, "Training correlations among six numeric fields", 266)
        st.write("The heatmap identifies related inputs. "
                 f"Gold deficit and swing correlate at {corr.iloc[0,1]:.2f}. "
                 "Both use minute 15, so they can share importance.")
    with right:
        st.markdown("**Scale check · 2025**")
        ranges = train[s.NUMERIC].agg(["min", "max"]).T.rename(index=s.LABELS)
        st.dataframe(ranges)
        st.write("Gold spans thousands. Kills span tens. "
                 "Trees split individual fields at thresholds without comparing distances. "
                 "These inputs therefore stay in their original units.")


def ranking(model):
    title("Which signals matter most?", "The ranking uses only splits learned from 2025 games.")
    ranks = s.importance(model).rename(index=s.LABELS).rename_axis("Feature").reset_index(name="Share")
    st.write("Random Forest captures interactions between scores and map side. "
             "Importance measures each field’s share of reductions in class impurity.")
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        bars = alt.Chart(ranks).mark_bar(color=WINE, size=22).encode(
            x=alt.X("Share:Q", axis=alt.Axis(format=".0%", tickCount=6), title="Share of impurity reduction"),
            y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=["Feature", alt.Tooltip("Share:Q", format=".2%")])
        chart(bars, "Feature importance ranked by the fitted forest", 280)
    with right:
        st.dataframe(ranks.assign(Share=ranks.Share.map("{:.2%}".format)), hide_index=True)
    st.write(f"**{ranks.Feature.iloc[0]}** ranks first. The box plot shows smaller median deficits in wins. "
             f"**{ranks.Feature.iloc[-1]}** contributes least. "
             "Impurity scores can favor continuous inputs over a binary map side. "
             "Correlated inputs may share credit, so all seven remain.")


@st.cache_data(show_spinner="Comparing 2025 validation splits...")
def validation_table(train):
    results = s.validation_scores(train)
    rates = ["Accuracy", "Error", "Balanced accuracy"]
    results[rates] = results[rates].map("{:.2%}".format)
    return results[["Split", "Weights", "Games", "Wins", "Caught", "False alarms", *rates]]


def performance(train, test, predicted, scores):
    title("How well did the model predict 2026?", f"Train on {len(train):,} games from 2025. "
          f"Test on {len(test):,} later games from 2026.")
    stats([(key, f"{scores[key]:.2%}") for key in ["Accuracy", "Error", "Precision", "Recall"]])
    st.markdown("**Why split by date?**")
    st.write("The test asks how well past games predict a new season. "
             "Splitting by date keeps future patches out of training. "
             f"The cutoff is {pd.Timestamp(s.CUTOFF):%d %b %Y}, with no shuffling. "
             f"Seed {s.SEED} makes the forest repeatable. "
             "See the 2025 validation table below for a fixed-seed random split.")
    st.write("The encoder and forest learn only from 2025 games. "
             "The forest combines 160 trees to capture interactions between scores. "
             "As shown in Preparation, tree thresholds need no scaling. "
             "Class weights give rare comebacks more influence during training.")
    baseline = s.evaluate(test[s.TARGET], [0] * len(test))
    st.subheader("Against always predicting a loss")
    comparison = pd.DataFrame([scores, baseline], index=["Random Forest", "Always loss"])
    rates = ["Accuracy", "Error", "Balanced accuracy", "Recall"]
    st.dataframe(comparison[rates].map("{:.2%}".format))
    st.write(f"The simple rule misses all {baseline['Missed']:,} comebacks. "
             "The forest catches more but raises false alarms. "
             "Its overall accuracy is lower. "
             "Balanced accuracy gives each class equal weight.")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Actual outcomes vs predictions**")
        st.dataframe(pd.DataFrame({
            "Predicted win": [scores["Caught"], scores["False alarms"]],
            "Predicted loss": [scores["Missed"], scores["Correct losses"]]
        }, index=["Actual win", "Actual loss"]))
        st.caption("Recall is the share of actual comebacks the model caught. "
                   "Precision measures how often win calls succeed.")
    with right:
        st.markdown("**Coverage across competitions**")
        lpl = test.league.eq("LPL").to_numpy()
        known = test.league.isin(train.league).to_numpy()
        groups = []
        for label, mask in [("LPL", lpl), ("Known codes", known), ("New codes", ~known)]:
            metrics = s.evaluate(test.loc[mask, s.TARGET], predicted[mask])
            groups.append([label, int(mask.sum()), f"{metrics['Accuracy']:.2%}", f"{metrics['Recall']:.2%}"])
        st.dataframe(pd.DataFrame(groups, columns=["Group", "Games", "Accuracy", "Recall"]), hide_index=True)
        st.caption("LPL is part of new codes. Its 2025 snapshots were empty.")
    details = st.expander("Compare 2025 validation splits and model limits",
                          key="validation", on_change="rerun")
    if details.open:
        with details:
            table = validation_table(train)
            st.write("Each row uses a fresh encoder and forest. "
                     "The first two train through September and predict October through December. "
                     "Balanced weights catch more wins but raise more false alarms.")
            st.dataframe(table, hide_index=True)
            st.caption(f"The random check holds out {table.Games.iloc[-1]:,} games within 2025. "
                       f"It preserves class proportions with random_state={s.SEED}. "
                       "The groups differ in patch mix and win counts.")
            st.write("The random split mixes early and late games. "
                     "Only the chronological comparison informed the weighting choice. "
                     "Each leaf needs 25 examples to limit small-sample noise. "
                     "The 2026 test never determines weights or features.")
            st.write("Teams recur across seasons. Patches and league coverage change. "
                     "Results describe professional games and may differ in ranked play.")


def forecast(train, model, scores):
    title("Call the comeback", "Enter the trailing team’s scoreboard. Keep the same side at both timestamps.")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        choice = st.segmented_control("Starting scoreboard", ["Custom", *EXAMPLES],
                                      default="Custom", required=True)
        if choice in EXAMPLES:
            ref = train.loc[train.game_id == EXAMPLES[choice]].iloc[0]
            initial = (ref.side, int(ref.gold_deficit_15), int(-ref.gold_deficit_15-ref.gold_swing_10_15),
                       int(ref.xp_diff_15), int(ref.cs_diff_15), int(ref.kills_15), int(ref.deaths_15))
            st.caption("Training example. Change any field to try another scenario.")
        else:
            initial = ("Blue", 1500, -300, -600, -15, 3, 5)

        def number(label, position, minimum=None):
            return st.number_input(label, value=initial[position], min_value=minimum, step=1,
                                   key=f"{choice}_{position}")

        side = st.selectbox("Trailing side", s.SIDES, index=s.SIDES.index(initial[0]), key=f"{choice}_side")
        one, two = st.columns(2)
        with one:
            diff10 = number("Gold difference at 10:00", 2)
            xp = number("XP difference at 15:00", 3)
            kills = number("Kills at 15:00", 5, 0)
        with two:
            deficit = number("Gold deficit at 15:00", 1, 1)
            cs = number("CS difference at 15:00", 4)
            deaths = number("Deaths at 15:00", 6, 0)
        st.caption("Enter deficits as positive amounts. Other differences use team minus opponent.")
        submit = st.button("Predict outcome", type="primary", width="stretch")
    with right:
        st.markdown("**2026 test performance**")
        acc, error = st.columns(2)
        acc.metric("Accuracy", f"{scores['Accuracy']:.2%}")
        error.metric("Error rate", f"{scores['Error']:.2%}")
        try:
            row = s.scenario(side, deficit, diff10, xp, cs, kills, deaths)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.caption(f"Gold swing from 10:00 to 15:00 · {row.gold_swing_10_15.item():+,}")
        outside = row[s.NUMERIC].iloc[0]
        if ((outside < train[s.NUMERIC].min()) | (outside > train[s.NUMERIC].max())).any():
            st.warning("Check your inputs. Some values exceed the training range.")
        if submit:
            outcome, score = s.predict(model, row)
            st.html(f"""<div class="lab-result"><div class="lab-kicker">{side} side · Forecast</div>
                <b>{'Comeback win' if outcome else 'Loss'}</b>
                <span>Comeback score &nbsp; {score:.1%}</span></div>""")
            st.write("The score reflects weighted tree estimates. "
                     "It is not a calibrated win probability.")
            if choice in EXAMPLES and (side, deficit, diff10, xp, cs, kills, deaths) == initial:
                actual = "Won" if ref[s.TARGET] else "Lost"
                st.info(f"Actual training result · {choice} · {actual}")
        else:
            st.info("Choose a scoreboard, then select Predict outcome.")
        st.caption("These results describe historical professional games only.")
