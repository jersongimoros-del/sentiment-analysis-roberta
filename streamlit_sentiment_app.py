import streamlit as st
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from tqdm import tqdm
import plotly.graph_objects as go
import plotly.express as px
from io import StringIO
import warnings

warnings.filterwarnings('ignore')

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="Sentiment Analysis Processor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🎯 Sentiment & Emotion Analysis Dashboard")
st.markdown("Upload a CSV file with comment data to analyze sentiment and emotions")

# ----------------------------
# Load Model (with caching)
# ----------------------------
@st.cache_resource
def load_sentiment_model():
    """Load sentiment analysis model"""
    model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return tokenizer, model

# ----------------------------
# Sentiment Prediction Function
# ----------------------------
def predict_sentiment(text, tokenizer, model):
    """
    Returns sentiment probabilities and label
    Labels: negative, neutral, positive
    """
    try:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=1)[0]
        
        # Model outputs: [negative, neutral, positive]
        sentiments = {
            'negative': float(probs[0]),
            'neutral': float(probs[1]),
            'positive': float(probs[2])
        }
        
        # Get the label with highest probability
        label = max(sentiments, key=sentiments.get)
        
        return sentiments, label
    except:
        return {'negative': 0.0, 'neutral': 1.0, 'positive': 0.0}, 'neutral'

# ----------------------------
# Sidebar Configuration
# ----------------------------
st.sidebar.header("⚙️ Configuration")

# Column selection
text_column_options = ["Auto-detect", "Custom"]
column_mode = st.sidebar.radio("Select how to specify text column:", text_column_options)

text_column = None
if column_mode == "Custom":
    text_column = st.sidebar.text_input("Enter the name of your text column:", value="Context_Text")

# Processing options
progress_bar_enabled = st.sidebar.checkbox("Show progress bar", value=True)
sample_size = st.sidebar.radio(
    "Process samples:", 
    ["All data", "First 100", "First 500"],
    help="For testing: process a sample first"
)

# ----------------------------
# File Upload
# ----------------------------
st.header("📁 Step 1: Upload Your Data")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    try:
        # Read the CSV file
        df = pd.read_csv(uploaded_file)
        
        st.success(f"✅ Loaded {len(df)} rows")
        st.write(f"**Columns available:** {', '.join(df.columns.tolist())}")
        
        # Auto-detect or get custom column
        if column_mode == "Auto-detect":
            # Try to find a suitable text column
            text_cols = [col for col in df.columns if col.lower() in 
                        ['context_text', 'cleaned_comment', 'comment_text', 'text', 'comment', 'body']]
            if text_cols:
                text_column = text_cols[0]
                st.info(f"📝 Auto-detected text column: **{text_column}**")
            else:
                st.warning("Could not auto-detect text column. Please specify in sidebar.")
        
        if text_column and text_column not in df.columns:
            st.error(f"❌ Column '{text_column}' not found in CSV")
        elif text_column:
            # Preview data
            st.subheader("📋 Data Preview")
            preview_cols = [text_column] + [col for col in df.columns if col != text_column][:3]
            st.dataframe(df[preview_cols].head(10), use_container_width=True)
            
            # ----------------------------
            # Processing
            # ----------------------------
            st.header("⚡ Step 2: Analyze Sentiment")
            
            # Apply sample size
            if sample_size == "First 100":
                df_process = df.head(100)
                st.warning(f"Processing first 100 rows out of {len(df)}")
            elif sample_size == "First 500":
                df_process = df.head(500)
                st.warning(f"Processing first 500 rows out of {len(df)}")
            else:
                df_process = df.copy()
            
            if st.button("🚀 Start Sentiment Analysis", key="analyze_btn"):
                # Load model
                with st.spinner("Loading sentiment model..."):
                    tokenizer, model = load_sentiment_model()
                
                # Process sentiment
                sentiment_results = []
                
                if progress_bar_enabled:
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                
                for idx, context_text in enumerate(df_process[text_column]):
                    sentiments, label = predict_sentiment(str(context_text), tokenizer, model)
                    result = {
                        'Sentiment_Negative': sentiments['negative'],
                        'Sentiment_Neutral': sentiments['neutral'],
                        'Sentiment_Positive': sentiments['positive'],
                        'Sentiment_Label': label
                    }
                    sentiment_results.append(result)
                    
                    if progress_bar_enabled:
                        progress = (idx + 1) / len(df_process)
                        progress_bar.progress(progress)
                        status_text.text(f"Processing: {idx + 1}/{len(df_process)} rows")
                
                # Combine results
                sentiment_df = pd.DataFrame(sentiment_results)
                df_result = pd.concat([df_process.reset_index(drop=True), sentiment_df], axis=1)
                
                st.success(f"✅ Sentiment analysis complete!")
                
                # ----------------------------
                # Visualizations
                # ----------------------------
                st.header("📊 Step 3: Visualizations")
                
                col1, col2 = st.columns(2)
                
                # Sentiment Distribution
                with col1:
                    st.subheader("Sentiment Distribution")
                    sentiment_counts = df_result['Sentiment_Label'].value_counts()
                    fig_pie = px.pie(
                        values=sentiment_counts.values,
                        names=sentiment_counts.index,
                        color_discrete_map={
                            'positive': '#28a745',
                            'neutral': '#ffc107',
                            'negative': '#dc3545'
                        },
                        title="Distribution of Sentiments"
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                # Sentiment Scores Distribution
                with col2:
                    st.subheader("Average Sentiment Scores")
                    avg_scores = {
                        'Negative': df_result['Sentiment_Negative'].mean(),
                        'Neutral': df_result['Sentiment_Neutral'].mean(),
                        'Positive': df_result['Sentiment_Positive'].mean()
                    }
                    fig_bar = px.bar(
                        x=list(avg_scores.keys()),
                        y=list(avg_scores.values()),
                        color=['#dc3545', '#ffc107', '#28a745'],
                        title="Average Sentiment Scores",
                        labels={'x': 'Sentiment', 'y': 'Average Score'}
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)
                
                # Sentiment Score Distribution
                col3, col4 = st.columns(2)
                
                with col3:
                    st.subheader("Score Distribution - Positive")
                    fig_hist_pos = px.histogram(
                        df_result,
                        x='Sentiment_Positive',
                        nbins=30,
                        title="Distribution of Positive Scores",
                        labels={'Sentiment_Positive': 'Positive Score'}
                    )
                    st.plotly_chart(fig_hist_pos, use_container_width=True)
                
                with col4:
                    st.subheader("Score Distribution - Negative")
                    fig_hist_neg = px.histogram(
                        df_result,
                        x='Sentiment_Negative',
                        nbins=30,
                        title="Distribution of Negative Scores",
                        labels={'Sentiment_Negative': 'Negative Score'}
                    )
                    st.plotly_chart(fig_hist_neg, use_container_width=True)
                
                # Sentiment vs Top Emotions (if available)
                if 'Top_Emotion' in df_result.columns:
                    st.subheader("Sentiment by Top Emotions")
                    top_emotions = df_result['Top_Emotion'].value_counts().head(10).index
                    
                    emotion_sentiment_data = []
                    for emotion in top_emotions:
                        emotion_df = df_result[df_result['Top_Emotion'] == emotion]
                        sentiment_dist = emotion_df['Sentiment_Label'].value_counts()
                        
                        emotion_sentiment_data.append({
                            'Emotion': emotion,
                            'Negative': sentiment_dist.get('negative', 0),
                            'Neutral': sentiment_dist.get('neutral', 0),
                            'Positive': sentiment_dist.get('positive', 0)
                        })
                    
                    emotion_sentiment_df = pd.DataFrame(emotion_sentiment_data)
                    fig_emotion_sentiment = px.bar(
                        emotion_sentiment_df,
                        x='Emotion',
                        y=['Negative', 'Neutral', 'Positive'],
                        title="Sentiment Distribution by Top Emotions",
                        barmode='group',
                        color_discrete_map={
                            'Negative': '#dc3545',
                            'Neutral': '#ffc107',
                            'Positive': '#28a745'
                        }
                    )
                    st.plotly_chart(fig_emotion_sentiment, use_container_width=True)
                
                # Statistics Summary
                st.subheader("📈 Summary Statistics")
                
                stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)
                
                with stats_col1:
                    pos_count = (df_result['Sentiment_Label'] == 'positive').sum()
                    pos_pct = (pos_count / len(df_result)) * 100
                    st.metric("Positive", f"{pos_count}", f"{pos_pct:.1f}%")
                
                with stats_col2:
                    neu_count = (df_result['Sentiment_Label'] == 'neutral').sum()
                    neu_pct = (neu_count / len(df_result)) * 100
                    st.metric("Neutral", f"{neu_count}", f"{neu_pct:.1f}%")
                
                with stats_col3:
                    neg_count = (df_result['Sentiment_Label'] == 'negative').sum()
                    neg_pct = (neg_count / len(df_result)) * 100
                    st.metric("Negative", f"{neg_count}", f"{neg_pct:.1f}%")
                
                with stats_col4:
                    st.metric("Total Processed", len(df_result), "rows")
                
                # ----------------------------
                # Download Results
                # ----------------------------
                st.header("💾 Step 4: Download Results")
                
                # Convert to CSV
                csv_data = df_result.to_csv(index=False)
                
                st.download_button(
                    label="📥 Download Full Results CSV",
                    data=csv_data,
                    file_name="sentiment_analysis_results.csv",
                    mime="text/csv",
                    key="download_full"
                )
                
                # Summary CSV
                summary_data = {
                    'Metric': [
                        'Total Comments',
                        'Positive Count',
                        'Neutral Count',
                        'Negative Count',
                        'Positive %',
                        'Neutral %',
                        'Negative %',
                        'Avg Negative Score',
                        'Avg Neutral Score',
                        'Avg Positive Score'
                    ],
                    'Value': [
                        len(df_result),
                        (df_result['Sentiment_Label'] == 'positive').sum(),
                        (df_result['Sentiment_Label'] == 'neutral').sum(),
                        (df_result['Sentiment_Label'] == 'negative').sum(),
                        f"{(df_result['Sentiment_Label'] == 'positive').sum() / len(df_result) * 100:.2f}%",
                        f"{(df_result['Sentiment_Label'] == 'neutral').sum() / len(df_result) * 100:.2f}%",
                        f"{(df_result['Sentiment_Label'] == 'negative').sum() / len(df_result) * 100:.2f}%",
                        f"{df_result['Sentiment_Negative'].mean():.3f}",
                        f"{df_result['Sentiment_Neutral'].mean():.3f}",
                        f"{df_result['Sentiment_Positive'].mean():.3f}"
                    ]
                }
                
                summary_df = pd.DataFrame(summary_data)
                summary_csv = summary_df.to_csv(index=False)
                
                st.download_button(
                    label="📊 Download Summary CSV",
                    data=summary_csv,
                    file_name="sentiment_analysis_summary.csv",
                    mime="text/csv",
                    key="download_summary"
                )
                
                # Show sample of results
                st.subheader("👀 Results Preview")
                display_cols = [text_column, 'Sentiment_Label', 'Sentiment_Negative', 'Sentiment_Neutral', 'Sentiment_Positive']
                available_cols = [col for col in display_cols if col in df_result.columns]
                st.dataframe(df_result[available_cols].head(20), use_container_width=True)
                
    except Exception as e:
        st.error(f"❌ Error processing file: {str(e)}")

else:
    st.info("👆 Upload a CSV file to get started!")
    st.markdown("""
    ### 📋 Expected CSV Format
    Your CSV should contain:
    - A **text column** with comment/review text (e.g., `Context_Text`, `Cleaned_Comment`, `Comment_Text`, etc.)
    - Optional columns: `Top_Emotion`, `Post_Title` for enhanced analysis
    
    ### 🎯 What This App Does
    1. Loads your CSV file
    2. Analyzes sentiment for each text entry (negative/neutral/positive)
    3. Generates visualizations and statistics
    4. Allows you to download results as CSV
    
    ### 📊 Output CSV will include
    - All original columns
    - `Sentiment_Negative`: probability score
    - `Sentiment_Neutral`: probability score
    - `Sentiment_Positive`: probability score
    - `Sentiment_Label`: final label (negative/neutral/positive)
    """)

# Footer
st.markdown("---")
st.markdown("Built with Streamlit | Sentiment Analysis Model: cardiffnlp/twitter-roberta-base-sentiment-latest")
