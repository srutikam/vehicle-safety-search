import streamlit as st
from data_loader import load_all_complaints
from preprocessing import preprocess_complaints
from search_engine import ComplaintSearchEngine

st.set_page_config(page_title="NHTSA Complaint Search", layout="wide")

if "page" not in st.session_state:
    st.session_state.page = "loading"
if "engine" not in st.session_state:
    st.session_state.engine = None
if "search_payload" not in st.session_state:
    st.session_state.search_payload = {}


def build_engine():
    complaints = load_all_complaints()
    complaints = preprocess_complaints(complaints)
    return ComplaintSearchEngine(complaints)


# Loading Screen
if st.session_state.page == "loading":
    st.title("NHTSA Vehicle Safety Complaint Search")
    with st.spinner("Loading NHTSA complaints..."):
        st.session_state.engine = build_engine()
    st.session_state.page = "search"
    st.rerun()


# Search & Filters Screen
elif st.session_state.page == "search":
    engine = st.session_state.engine
    if engine is None:
        st.session_state.page = "loading"
        st.rerun()

    df = engine.complaints
    st.title("NHTSA Vehicle Safety Complaint Search")

    if df.empty:
        st.warning("No complaints were processed")
        st.stop()

    query = st.text_input(
        "Describe the safety issue:",
        placeholder="e.g., steering wheel heating up",
    )

    cleaned_makes = set()
    for value in df["MAKETXT"].dropna():
        make = str(value).strip().upper()
        if make:
            cleaned_makes.add(make)
    makes = ["All"] + sorted(cleaned_makes)

    cleaned_years = set()
    for value in df["YEARTXT"].dropna():
        year = str(value).strip()
        if year:
            cleaned_years.add(year)
    years = ["All"] + sorted(cleaned_years, reverse=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        algo = st.selectbox("Ranking Algorithm", ["BM25", "TF-IDF"])
    with col2:
        top_k = st.number_input("Number of Results", min_value=1, max_value=50, value=5)
    with col3:
        make_filter = st.selectbox("Make", makes)
    with col4:
        year_filter = st.selectbox("Year", years)

    if st.button("Search Complaints", type="primary"):
        if not query.strip():
            st.warning("Please enter a description of the safety issue.")
        else:
            st.session_state.search_payload = {
                "query": query.strip(),
                "algo": algo,
                "top_k": int(top_k),
                "make": make_filter,
                "year": year_filter,
            }
            st.session_state.page = "results"
            st.rerun()


# Results Screen
elif st.session_state.page == "results":
    engine = st.session_state.engine
    if engine is None:
        st.session_state.page = "loading"
        st.rerun()

    if st.button("Back to Search", type="primary"):
        st.session_state.page = "search"
        st.rerun()

    payload = st.session_state.search_payload
    query = payload.get("query")
    algo = payload.get("algo")
    top_k = payload.get("top_k")
    make_filter = payload.get("make")
    year_filter = payload.get("year")

    if algo == "TF-IDF":
        results = engine.search_tfidf(query, top_k=top_k)
    else:
        results = engine.search_bm25(query, top_k=top_k)

    if not results.empty:
        if make_filter != "All":
            results = results[
                results["MAKETXT"].str.strip().str.upper() == make_filter
            ]
        if year_filter != "All":
            results = results[results["YEARTXT"].str.strip() == year_filter]

    st.subheader(f'Results for "{query}"')
    st.caption(
        f"Algorithm: {algo} | Make: {make_filter} | Year: {year_filter} | Complaints Shown: {len(results)}"
    )

    if results.empty:
        st.info("No matching complaints found for the given query and filters.")
    else:
        rank = 1
        for index, row in results.iterrows():
            with st.container(border=True):
                st.markdown(
                    f"**{rank}. {row['YEARTXT']} {row['MAKETXT']} {row['MODELTXT']}** "
                    f"| Component: `{row['COMPDESC']}` "
                    f"| Relevance Score: `{row['score']:.4f}` | ODI: `{row['ODINO']}`"
                )
                st.write(row["CDESCR"].strip())
                rank += 1
