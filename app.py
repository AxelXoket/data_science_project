"""Streamlit entry point for the comeback study."""

import streamlit as st

from services.comebacks import study, views

st.set_page_config(page_title="Comeback Lab | League of Legends", layout="wide")


@st.cache_data
def dataset(version):
    return study.load_games()


@st.cache_resource
def analysis(training, testing):
    model = study.fit(training)
    predictions = model.predict(testing[study.FEATURES])
    return model, predictions, study.evaluate(testing[study.TARGET], predictions)


def main():
    views.header()
    try:
        games = dataset(study.DATA.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError):
        st.error("Restore data/comebacks_15m.csv from the project and refresh.")
        return

    train, test = study.split(games)
    tabs = st.tabs(["Overview", "Charts", "Preparation", "Importance", "Model", "Predict"],
                   key="section", on_change="rerun")
    if tabs[0].open:
        with tabs[0]:
            views.overview(games, train)
    elif tabs[1].open:
        with tabs[1]:
            views.charts(train)
    else:
        model, predicted, scores = analysis(train, test)
        if tabs[2].open:
            with tabs[2]:
                views.preparation(train, model)
        elif tabs[3].open:
            with tabs[3]:
                views.ranking(model)
        elif tabs[4].open:
            with tabs[4]:
                views.performance(train, test, predicted, scores)
        elif tabs[5].open:
            with tabs[5]:
                views.forecast(train, model, scores)
    views.footer()


if __name__ == "__main__":
    main()
