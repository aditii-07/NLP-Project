
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    CountVectorizer
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import LatentDirichletAllocation


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Tribune NLP News Explorer",
    page_icon="📰",
    layout="wide"
)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():
    data = pd.read_csv("tribune_articles_2026.csv")
    data["publication_date"] = pd.to_datetime(
        data["publication_date"]
    )
    return data


df = load_data()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("📰 Tribune News Explorer")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Article Search",
        "News Topic Explorer",
        "Data Analysis"
    ]
)

st.title("Newspaper Article Search and Topic Analysis")
st.caption("The Tribune | October 1 – December 1, 2026")


# --------------------------------------------------
# HOME
# --------------------------------------------------

if page == "Home":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Articles", len(df))
    col2.metric("Newspaper", "The Tribune")
    col3.metric("LDA Topics", 5)

    st.write("""
    This project applies Natural Language Processing (NLP)
    techniques to newspaper articles from The Tribune.

    **Main Features**

    - Article search using TF-IDF and cosine similarity
    - Automatic topic discovery using Latent Dirichlet Allocation
    - Exploration of related newspaper articles
    - Newspaper category and monthly data analysis
    """)

    st.subheader("Recent Articles")

    st.dataframe(
        df.sort_values(
            "publication_date",
            ascending=False
        )[
            ["headline", "publication_date", "category"]
        ].head(10),
        use_container_width=True
    )


# --------------------------------------------------
# ARTICLE SEARCH
# --------------------------------------------------

elif page == "Article Search":

    st.header("Search Newspaper Articles")

    query = st.text_input(
        "Enter keywords or a search query"
    )

    @st.cache_resource
    def create_search_model(texts):

        vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2)
        )

        matrix = vectorizer.fit_transform(texts)

        return vectorizer, matrix

    if query:

        vectorizer, matrix = create_search_model(
            tuple(df["cleaned_text"].fillna(""))
        )

        query_clean = re.sub(
            r"[^a-z\s]",
            " ",
            query.lower()
        )

        query_vector = vectorizer.transform(
            [query_clean]
        )

        scores = cosine_similarity(
            query_vector,
            matrix
        ).flatten()

        top_indices = scores.argsort()[::-1][:5]

        if scores[top_indices[0]] == 0:

            st.info("No relevant articles found.")

        else:

            for index in top_indices:

                if scores[index] <= 0:
                    continue

                article = df.iloc[index]

                st.subheader(article["headline"])

                st.write(
                    "Date:",
                    article["publication_date"].date()
                )

                st.write(
                    "Category:",
                    article["category"]
                )

                st.write(
                    "Similarity Score:",
                    round(scores[index], 3)
                )

                st.write(
                    str(article["article_text"])[:500] + "..."
                )

                st.markdown(
                    f"[Read Original Article]({article['url']})"
                )

                st.divider()


# --------------------------------------------------
# NEWS TOPIC EXPLORER — LDA
# --------------------------------------------------

elif page == "News Topic Explorer":

    st.header("News Topic Explorer")

    st.write(
        "Explore related news stories through themes "
        "automatically discovered using Latent Dirichlet Allocation (LDA)."
    )

    # Train LDA model

    @st.cache_resource
    def create_lda_model(texts):

        vectorizer = CountVectorizer(
            max_features=3000,
            max_df=0.95,
            min_df=2,
            stop_words="english"
        )

        matrix = vectorizer.fit_transform(texts)

        model = LatentDirichletAllocation(
            n_components=5,
            random_state=42,
            max_iter=10,
            learning_method="batch"
        )

        model.fit(matrix)

        distributions = model.transform(matrix)

        return vectorizer, model, distributions

    vectorizer, model, distributions = create_lda_model(
        tuple(df["cleaned_text"].fillna(""))
    )

    # Human-readable interpretations of LDA topics

    topic_labels = {
        1: "Culture, Education & Society",
        2: "Health & Research",
        3: "Politics & Governance",
        4: "Punjab & Regional Affairs",
        5: "Crime & Public Safety"
    }

    topic_descriptions = {
        1: (
            "Stories involving culture, education, books, "
            "entertainment and social life."
        ),
        2: (
            "Stories involving health, scientific studies, "
            "research and medical developments."
        ),
        3: (
            "Stories involving political parties, government, "
            "public administration and elections."
        ),
        4: (
            "Stories involving Punjab, regional affairs, "
            "Punjabi culture and public issues."
        ),
        5: (
            "Stories involving policing, crime, families "
            "and local incidents."
        )
    }

    # Overview metrics

    col1, col2 = st.columns(2)

    col1.metric("Articles Analysed", len(df))
    col2.metric("Discovered Topics", 5)

    st.divider()

    # Topic selection

    selected_topic = st.selectbox(
        "Explore a news theme",
        options=list(range(1, 6)),
        format_func=lambda x: topic_labels[x]
    )

    st.subheader(topic_labels[selected_topic])

    st.caption(
        f"Automatically discovered LDA Topic {selected_topic}"
    )

    st.write(topic_descriptions[selected_topic])

    # Topic keywords

    feature_names = vectorizer.get_feature_names_out()

    top_indices = model.components_[
        selected_topic - 1
    ].argsort()[-10:][::-1]

    keywords = [
        feature_names[i]
        for i in top_indices
    ]

    st.markdown("**Keywords associated with this theme**")

    st.write(" · ".join(keywords))

    st.divider()

    # Category filtering

    st.subheader("Explore Related Articles")

    category_options = (
        ["All Categories"]
        + sorted(df["category"].dropna().unique().tolist())
    )

    selected_category = st.selectbox(
        "Filter by newspaper category",
        category_options
    )

    # Get association weights for selected topic

    results = df.copy()

    results["topic_weight"] = distributions[
        :, selected_topic - 1
    ]

    if selected_category != "All Categories":

        results = results[
            results["category"] == selected_category
        ]

    results = results.sort_values(
        "topic_weight",
        ascending=False
    )

    st.write(
        f"**{len(results)} articles available for this filter**"
    )

    if results.empty:

        st.info(
            "No articles match the selected category."
        )

    else:

        for _, article in results.head(10).iterrows():

            with st.container(border=True):

                st.markdown(
                    f"**{article['headline']}**"
                )

                st.caption(
                    f"{article['publication_date'].date()} "
                    f"· {article['category']}"
                )

                st.write(
                    "Topic association:",
                    f"{article['topic_weight']:.1%}"
                )

                st.write(
                    str(article["article_text"])[:350] + "..."
                )

                st.markdown(
                    f"[Read Original Article]({article['url']})"
                )

    st.divider()

    st.caption(
        "Methodology: LDA identifies word patterns across articles. "
        "Displayed theme names are human interpretations of the "
        "model keywords. Topic association scores represent the "
        "model's estimated topic proportions, not verified categories."
    )


# --------------------------------------------------
# DATA ANALYSIS
# --------------------------------------------------

elif page == "Data Analysis":

    st.header("Newspaper Data Analysis")

    # Category distribution

    st.subheader("Articles by Newspaper Category")

    category_counts = df["category"].value_counts()

    fig, ax = plt.subplots(figsize=(9, 5))

    category_counts.plot(
        kind="bar",
        ax=ax,
        edgecolor="black"
    )

    ax.set_xlabel("Category")
    ax.set_ylabel("Number of Articles")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # Monthly distribution

    st.subheader("Monthly Article Distribution")

    monthly = (
        df.set_index("publication_date")
        .resample("ME")
        .size()
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    monthly.plot(
        kind="bar",
        ax=ax,
        edgecolor="black"
    )

    ax.set_xlabel("Month")
    ax.set_ylabel("Number of Articles")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # LDA topic distribution

    st.subheader("LDA Topic Distribution")

    topic_counts = (
        df["dominant_topic"]
        .value_counts()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    topic_counts.plot(
        kind="bar",
        ax=ax,
        edgecolor="black"
    )

    ax.set_xlabel("LDA Topic")
    ax.set_ylabel("Number of Articles")

    ax.set_xticklabels(
        [
            topic_labels if False else f"Topic {i}"
            for i in topic_counts.index
        ],
        rotation=0
    )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # Dataset preview

    st.subheader("Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True
    )


# --------------------------------------------------
# SIDEBAR FOOTER
# --------------------------------------------------

st.sidebar.caption(
    "NLP Mini Project | The Tribune"
)
