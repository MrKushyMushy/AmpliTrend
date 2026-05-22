import streamlit as st
import requests
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import plotly.express as px

# 1. Custom CSS for a sleek, modern UI
st.set_page_config(page_title="AmpliTrend | Enterprise Analytics", page_icon="🌍", layout="wide")

st.markdown("""
    <style>
    .metric-card {
        background-color: #1e222b;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #636efa;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px;
        color: #888;
        font-size: 16px;
    }
    .stTabs [aria-selected="true"] {
        color: #fff !important;
        border-bottom-color: #636efa !important;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Setup the AI Brain
nltk.download('vader_lexicon', quiet=True)
analyzer = SentimentIntensityAnalyzer()
```python
   API_KEY = st.secrets["NEWS_API_KEY"]

# 3. Sidebar Control Panel using a isolated Form (Fixes input glitching)
with st.sidebar:
    st.image("https://img.icons8.com/nolan/64/globe.png", width=60)
    st.title("AmpliTrend Pro")
    st.caption("Enterprise Sentiment Intelligence v2.0")
    st.markdown("---")
    
    with st.form(key='analyzer_form'):
        st.subheader("Target Parameters")
        topic = st.text_input("Search Query / Keyword:", "Artificial Intelligence")
        
        st.markdown("### Filters")
        sort_by = st.selectbox(
            "Ranking Strategy:", 
            ["relevancy", "publishedAt", "popularity"], 
            format_func=lambda x: "Most Relevant" if x=="relevancy" else "Most Recent" if x=="publishedAt" else "Highest Popularity"
        )
        
        num_articles = st.slider("Sample Size (Headlines):", min_value=20, max_value=100, value=50, step=10)
        
        # Submit button for the form
        submit_button = st.form_submit_button(label="Execute Global Scan", use_container_width=True)

# 4. Global State Data Management
if "df" not in st.session_state:
    st.session_state.df = None
if "current_topic" not in st.session_state:
    st.session_state.current_topic = None

# 5. Logic execution when button is clicked
if submit_button:
    with st.spinner("Connecting to global news APIs and running NLP scoring matrices..."):
        url = f"https://newsapi.org/v2/everything?q={topic}&language=en&sortBy={sort_by}&pageSize={num_articles}&apiKey={API_KEY}"
        response = requests.get(url)
        data = response.json()
        
        if data["status"] == "ok" and len(data.get("articles", [])) > 0:
            articles = data["articles"]
            titles, sources, scores, categories, urls, dates = [], [], [], [], [], []
            
            for article in articles:
                title = str(article["title"])
                source = str(article["source"]["name"])
                url_link = str(article["url"])
                date = str(article["publishedAt"])[:10] # Grab just YYYY-MM-DD
                
                score = analyzer.polarity_scores(title)["compound"]
                
                if score > 0.05: category = "Positive"
                elif score < -0.05: category = "Negative"
                else: category = "Neutral"
                    
                titles.append(title)
                sources.append(source)
                scores.append(score)
                categories.append(category)
                urls.append(url_link)
                dates.append(date)
                
            st.session_state.df = pd.DataFrame({
                "Date": dates, "Source": sources, "Headline": titles, 
                "Score": scores, "Sentiment": categories, "URL": urls
            })
            st.session_state.current_topic = topic
        else:
            st.error("API Fetch Error. Check your rate limits, API key, or your query phrasing.")

# 6. Main UI Presentation
if st.session_state.df is not None:
    df = st.session_state.df
    
    # Executive Summary Cards
    avg_score = df["Score"].mean()
    status_color = "🟢" if avg_score > 0.05 else "🔴" if avg_score < -0.05 else "⚪"
    
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f"<div class='metric-card'><h4>Total Intelligence Tracked</h4><h2>{len(df)} Outlets</h2></div>", unsafe_allow_html=True)
    with m2:
        st.markdown(f"<div class='metric-card'><h4>Net Global Sentiment</h4><h2>{status_color} {df['Sentiment'].mode()[0]}</h2></div>", unsafe_allow_html=True)
    with m3:
        st.markdown(f"<div class='metric-card'><h4>Mean NLP Sentiment Index</h4><h2>{avg_score:.3f} / 1.0</h2></div>", unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Navigation Tabs for clean layout
    tab1, tab2, tab3 = st.tabs(["📊 Macro Insights Dashboard", "📰 Interactive Intelligence Feed", "🛠️ Raw Matrix"])
    
    with tab1:
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.subheader("Global Media Position Distribution")
            fig_pie = px.pie(df, names='Sentiment', color='Sentiment', hole=0.4,
                             color_discrete_map={'Positive':'#00cc96', 'Negative':'#ef553b', 'Neutral':'#636efa'})
            fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#fff")
            st.plotly_chart(fig_pie, use_container_width=True)
        with c2:
            st.subheader("Top Contributing Outlets")
            source_counts = df["Source"].value_counts().reset_index().head(8)
            fig_bar = px.bar(source_counts, x='count', y='Source', orientation='h', labels={'count':'Articles Spoken'},
                             color_discrete_sequence=['#636efa'])
            fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#fff", yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig_bar, use_container_width=True)
            
    with tab2:
        st.subheader("Live Interactive Intelligence Feed")
        
        # Micro filter inside the feed page
        filter_sentiment = st.multiselect("Filter Feed by Vibe:", ["Positive", "Neutral", "Negative"], default=["Positive", "Neutral", "Negative"])
        filtered_df = df[df["Sentiment"].isin(filter_sentiment)]
        
        with st.container(height=500):
            for idx, row in filtered_df.iterrows():
                badge = "🟢 POSITIVE" if row['Sentiment']=='Positive' else "🔴 NEGATIVE" if row['Sentiment']=='Negative' else "⚪ NEUTRAL"
                st.markdown(f"**{row['Source']}** | <span style='color:#888;'>{row['Date']}</span>", unsafe_allow_html=True)
                st.markdown(f"#### [{row['Headline']}]({row['URL']})")
                st.markdown(f"`{badge}` Sentiment Math Score: `{row['Score']:.2f}`")
                st.divider()
                
    with tab3:
        st.subheader("Structured Data Matrix")
        st.dataframe(df, use_container_width=True)

else:
    # Beautiful Welcome Splash Screen
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.info("👋 **Welcome to AmpliTrend Pro Engine.** Enter a tracking query in the control panel on the left and select 'Execute Global Scan' to compute global market sentiment.")
