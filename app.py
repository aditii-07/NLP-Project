
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
import re

st.set_page_config(
    page_title="Tribune NLP News Explorer",
    page_icon="📰",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv("tribune_articles_2026.csv")

df = load_data()
df["publication_date"] = pd.to_datetime(df["publication_date"])

st.sidebar.title("📰 Tribune News Explorer")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Article Search", "LDA Topic Explorer", "Data Analysis"]
)

st.title("Newspaper Article Search and Topic Analysis")
st.caption("The Tribune | October 1 – December 1, 2026")

if page == "Home":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Articles", len(df))
    col2.metric("Newspaper", "The Tribune")
    col3.metric("LDA Topics", 5)

    st.write("""
    This project uses Natural Language Processing (NLP)
    to collect, preprocess, search and analyse newspaper articles.

    **Main features:**
    - Article search using TF-IDF and cosine similarity
    - Topic discovery using Latent Dirichlet Allocation (LDA)
    - Newspaper category analysis
    - Monthly article distribution
    """)

    st.subheader("Recent Articles")
    st.dataframe(
        df.sort_values("publication_date", ascending=False)[
            ["headline", "publication_date", "category"]
        ].head(10),
        use_container_width=True
    )

elif page == "Article Search":

    st.header("Search Newspaper Articles")

    query = st.text_input("Enter keywords or a search query")

    if query:

        @st.cache_resource
        def create_search_model(texts):
            vectorizer = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2)
            )
            matrix = vectorizer.fit_transform(texts)
            return vectorizer, matrix

        vectorizer, matrix = create_search_model(
            tuple(df["cleaned_text"].fillna(""))
        )

        query_clean = re.sub(r"[^a-z\s]", " ", query.lower())
        query_vector = vectorizer.transform([query_clean])

        scores = cosine_similarity(query_vector, matrix).flatten()
        top_indices = scores.argsort()[::-1][:5]

        for index in top_indices:
            st.subheader(df.iloc[index]["headline"])
            st.write("Date:", df.iloc[index]["publication_date"].date())
            st.write("Category:", df.iloc[index]["category"])
            st.write("Similarity:", round(scores[index], 3))
            st.write("Article:", df.iloc[index]["article_text"][:500] + "...")
            st.markdown(f"[Read Original Article]({df.iloc[index]['url']})")
            st.divider()

elif page == "LDA Topic Explorer":

    st.header("LDA Topic Explorer")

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

    topic_number = st.selectbox(
        "Select an LDA topic",
        options=list(range(1, 6)),
        format_func=lambda x: f"Topic {x}"
    )

    category_options = ["All Categories"] + sorted(
        df["category"].dropna().unique().tolist()
    )

    selected_category = st.selectbox(
        "Filter by newspaper category",
        category_options
    )

    keywords = vectorizer.get_feature_names_out()
    topic_words = model.components_[topic_number - 1].argsort()[-10:][::-1]

    st.subheader("Topic Keywords")
    st.write(", ".join(keywords[i] for i in topic_words))

    topic_scores = distributions[:, topic_number - 1]

    results = df.copy()
    results["topic_probability"] = topic_scores

    if selected_category != "All Categories":
        results = results[results["category"] == selected_category]

    results = results.sort_values(
        "topic_probability", ascending=False
    ).head(10)

    st.subheader("Articles Associated with This Topic")

    for _, article in results.iterrows():
        st.write("**" + article["headline"] + "**")
        st.write("Date:", article["publication_date"].date())
        st.write("Category:", article["category"])
        st.write("Topic probability:", round(article["topic_probability"], 3))
        st.markdown(f"[Read Original Article]({article['url']})")
        st.divider()

elif page == "Data Analysis":

    st.header("Newspaper Data Analysis")

    st.subheader("Articles by Category")

    category_counts = df["category"].value_counts()

    fig, ax = plt.subplots(figsize=(9, 5))
    category_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Category")
    ax.set_ylabel("Number of Articles")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Monthly Article Distribution")

    monthly = df.set_index("publication_date").resample("ME").size()

    fig, ax = plt.subplots(figsize=(8, 5))
    monthly.plot(kind="bar", ax=ax)
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of Articles")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("LDA Topic Distribution")

    topic_counts = df["dominant_topic"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    topic_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("LDA Topic")
    ax.set_ylabel("Number of Articles")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Dataset Preview")
    st.dataframe(df, use_container_width=True)

st.sidebar.caption("NLP Mini Project | The Tribune")
