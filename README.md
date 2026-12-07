# 📰 Newspaper Article Search and Topic Analysis System

An NLP-based system for searching, exploring, and analysing newspaper articles from **The Tribune (India)** using Python and Machine Learning.

## 🌐 Live Application

**[Launch the Newspaper Analysis App](https://nlp-projectgit-j5putvx5wdjxebghafsmun.streamlit.app/)**

## 📌 Project Overview

This project develops a Natural Language Processing (NLP)-based system to collect and analyse newspaper articles published by *The Tribune*. It provides an interactive platform where users can search for articles, explore topics discovered using Latent Dirichlet Allocation (LDA), and view visual summaries of the collected news data.

The project demonstrates how NLP and machine learning techniques can be applied to newspaper content to make information easier to search, explore, and understand.

## 🎯 Objectives

- Collect and organise newspaper articles from The Tribune.
- Preprocess article text using NLP techniques.
- Store article information in a structured MySQL database.
- Implement article search using TF-IDF and cosine similarity.
- Discover common themes using Latent Dirichlet Allocation (LDA).
- Present article insights through an interactive Streamlit dashboard.

## 📅 Dataset

| Detail | Description |
|---|---|
| Newspaper | The Tribune (India) |
| Collection period | October 1 – December 1, 2026 |
| Verified articles | 306 |
| Target collection | 5 articles per day |
| Format | CSV |
| Dataset file | `tribune_articles_2026.csv` |

The dataset contains article headlines, publication dates, categories, article text, URLs, and NLP-related information.

## ✨ Features

### 1. Home
Provides an overview of the project and key dataset statistics.

### 2. Article Search
- Search for articles using a text query.
- Uses TF-IDF vectorisation to represent article content.
- Uses cosine similarity to retrieve relevant articles.
- Displays the most relevant search results.

### 3. News Topic Explorer
- Uses Latent Dirichlet Allocation (LDA) to discover topics.
- Displays the keywords associated with each topic.
- Allows users to select a topic and explore related articles.
- Shows estimated topic association scores.

### 4. Data Analysis
- Visualises newspaper article category distribution.
- Displays monthly article distribution.
- Presents topic distribution and dataset information.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Google Colab | Development and experimentation |
| Pandas & NumPy | Data processing |
| BeautifulSoup & Trafilatura | Article extraction |
| NLTK | Text preprocessing |
| Scikit-learn | TF-IDF, cosine similarity and LDA |
| Gensim | Topic modelling experimentation |
| Matplotlib | Data visualisation |
| MySQL | Structured data storage |
| MySQL Workbench | Database management |
| Streamlit | Interactive web application |
| GitHub | Version control and project hosting |
| Streamlit Community Cloud | Application deployment |

## ⚙️ Methodology

The project follows these main stages:

1. **Data Collection:** Identify and extract newspaper article webpages from The Tribune.
2. **Text Extraction:** Extract article headlines, dates, categories, URLs, and content.
3. **Preprocessing:** Clean and prepare article text for NLP analysis.
4. **Database Management:** Organise article records in MySQL.
5. **Article Retrieval:** Apply TF-IDF and cosine similarity for content-based search.
6. **Topic Modelling:** Apply LDA to identify recurring themes in the articles.
7. **Visualisation:** Generate charts and interactive views using Streamlit.
8. **Deployment:** Publish the application using Streamlit Community Cloud.

## 📂 Project Structure

```text
NLP-Project/
│
├── app.py
├── requirements.txt
├── tribune_articles_2026.csv
└── README.md
```

## 🚀 Run the Project Locally

**1. Clone the repository**

```bash
git clone https://github.com/aditii-07/NLP-Project.git
```

**2. Navigate to the project folder**

```bash
cd NLP-Project
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 Machine Learning Techniques

**TF-IDF (Term Frequency–Inverse Document Frequency):** Converts article text into numerical representations for content-based searching.

**Cosine Similarity:** Measures similarity between the user's search query and available newspaper articles to retrieve relevant results.

**Latent Dirichlet Allocation (LDA):** An unsupervised topic modelling technique used to discover groups of frequently co-occurring words and explore underlying themes in the newspaper collection.

## ⚠️ Limitations

- The analysis is limited to the collected articles published between October 1 and December 1, 2026.
- The dataset contains 306 verified articles; the target collection of 310 was not fully achieved.
- LDA topics are exploratory and their descriptive labels are human interpretations of the discovered keywords.
- Search and topic results depend on the quality and coverage of the collected dataset.
- The deployed Streamlit application reads the CSV dataset directly; MySQL is used as a separate database component of the project.

## 🎓 Academic Project

**Project Title:** Development of an NLP-Based Newspaper Article Search and Topic Analysis System Using 2026 News Data.

This project was developed as a college mini-project to demonstrate the practical application of Natural Language Processing, information retrieval, topic modelling, database management, and interactive data visualisation.

---

**Developed using Python, NLP, Machine Learning, MySQL, and Streamlit.**
