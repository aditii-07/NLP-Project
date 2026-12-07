
import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from collections import Counter

# -------------------------
# PAGE CONFIGURATION
# -------------------------
st.set_page_config(
    page_title="Tribune News NLP Analysis",
    page_icon="📰",
    layout="wide"
)

st.title("📰 Tribune Newspaper Article Search and Topic Analysis")
st.caption("An NLP-based analysis of 2026 newspaper articles")

# -------------------------
# LOAD DATASET
# -------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("tribune_articles_2026.csv")

    required = [
        "headline", "publication_date", "category",
        "article_text", "url", "cleaned_text"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    df = df.dropna(subset=["headline", "article_text"])
    df["cleaned_text"] = df["cleaned_text"].fillna("")
    df["category"] = df["category"].fillna("Other")
    df["publication_date"] = pd.to_datetime(
        df["publication_date"], errors="coerce"
    )

    df = df.dropna(subset=["publication_date"])
    return df.reset_index(drop=True)


try:
    df = load_data()
except Exception as e:
    st.error(f"Could not load dataset: {e}")
    st.stop()

# -------------------------
# SIDEBAR
# -------------------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    ["Home", "Article Search", "Topic Analysis", "Data Analysis"]
)

# -------------------------
# HOME PAGE
# -------------------------
if page == "Home":

    st.header("Project Overview")

    st.write(
        "This project uses Natural Language Processing (NLP) "
        "to search and analyse newspaper articles published by "
        "The Tribune during 2026."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Articles", len(df))
    col2.metric("Categories", df["category"].nunique())
    col3.metric(
        "Word Count",
        int(df["cleaned_text"].str.split().str.len().sum())
    )

    st.subheader("Recently Collected Articles")

    display_df = df[
        ["headline", "publication_date", "category", "url"]
    ].sort_values("publication_date", ascending=False)

    st.dataframe(display_df, use_container_width=True)

# -------------------------
# ARTICLE SEARCH
# -------------------------
elif page == "Article Search":

    st.header("Search Newspaper Articles")

    query = st.text_input(
        "Enter a topic, event or keyword",
        placeholder="Example: Indian cricket"
    )

    if st.button("Search Articles"):

        if query.strip():

            vectorizer = TfidfVectorizer(max_features=5000)

            documents = df["cleaned_text"].fillna("").tolist()
            tfidf_matrix = vectorizer.fit_transform(documents)

            query_vector = vectorizer.transform([query.lower()])

            scores = cosine_similarity(
                query_vector, tfidf_matrix
            ).flatten()

            result_indices = np.argsort(scores)[::-1]
            result_indices = [
                i for i in result_indices if scores[i] > 0
            ][:5]

            if result_indices:

                st.subheader("Relevant Articles")

                for i in result_indices:

                    article = df.iloc[i]

                    st.markdown(f"### {article['headline']}")

                    st.write(
                        "Date:",
                        article["publication_date"].strftime("%d-%m-%Y")
                    )

                    st.write("Category:", article["category"])

                    st.write(
                        "Similarity Score:",
                        round(float(scores[i]), 3)
                    )

                    st.write(article["article_text"][:700] + "...")

                    st.markdown(
                        f"[Read Original Article]({article['url']})"
                    )

                    st.divider()

            else:
                st.warning("No relevant articles found.")

        else:
            st.warning("Please enter a search query.")

# -------------------------
# TOPIC ANALYSIS
# -------------------------
elif page == "Topic Analysis":

    st.header("Topic Modelling")

    documents = df["cleaned_text"].fillna("").tolist()

    count_vectorizer = CountVectorizer(
        stop_words="english",
        max_features=1000
    )

    try:
        count_matrix = count_vectorizer.fit_transform(documents)
        terms = count_vectorizer.get_feature_names_out()

        if count_matrix.shape[0] >= 2 and count_matrix.shape[1] >= 2:

            st.subheader("LDA - Latent Dirichlet Allocation")

            lda = LatentDirichletAllocation(
                n_components=min(3, len(df)),
                random_state=42,
                max_iter=10
            )

            lda.fit(count_matrix)

            for topic_id, topic in enumerate(lda.components_):
                top_words = [
                    terms[i] for i in topic.argsort()[-8:][::-1]
                ]

                st.write(
                    f"**Topic {topic_id + 1}:** "
                    + ", ".join(top_words)
                )

            st.divider()

            st.subheader("LSA - Latent Semantic Analysis")

            tfidf = TfidfVectorizer(
                max_features=1000,
                stop_words="english"
            )

            tfidf_matrix = tfidf.fit_transform(documents)

            n_components = min(
                3,
                tfidf_matrix.shape[0] - 1,
                tfidf_matrix.shape[1] - 1
            )

            if n_components >= 1:

                lsa = TruncatedSVD(
                    n_components=n_components,
                    random_state=42
                )

                lsa.fit(tfidf_matrix)

                lsa_terms = tfidf.get_feature_names_out()

                for topic_id, component in enumerate(lsa.components_):

                    top_indices = component.argsort()[-8:][::-1]

                    top_words = [
                        lsa_terms[i] for i in top_indices
                    ]

                    st.write(
                        f"**Topic {topic_id + 1}:** "
                        + ", ".join(top_words)
                    )

            else:
                st.info("Not enough data for LSA.")

        else:
            st.warning("Not enough text data for topic modelling.")

    except ValueError:
        st.warning("Topic modelling could not be calculated for this dataset.")

# -------------------------
# DATA ANALYSIS
# -------------------------
elif page == "Data Analysis":

    st.header("Newspaper Data Analysis")

    st.subheader("Articles by Category")

    category_counts = df["category"].value_counts()
    st.bar_chart(category_counts)

    st.subheader("Articles by Month")

    monthly_counts = (
        df.set_index("publication_date")
        .resample("ME")
        .size()
    )

    st.bar_chart(monthly_counts)

    st.subheader("Most Frequently Used Words")

    all_words = " ".join(df["cleaned_text"].fillna("")).split()

    word_counts = Counter(all_words)

    common_words = pd.DataFrame(
        word_counts.most_common(15),
        columns=["Word", "Frequency"]
    )

    st.bar_chart(
        common_words.set_index("Word")
    )

    st.dataframe(common_words, use_container_width=True)

# -------------------------
# FOOTER
# -------------------------
st.sidebar.divider()
st.sidebar.caption("College Mini Project | 2026")
st.sidebar.caption("Developed using Python and NLP")
