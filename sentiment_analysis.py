# ----------------------------
# Sentiment Polarity Analysis
# ----------------------------
# Purpose: Add positive/negative/neutral sentiment scores
# This complements the emotion classification

import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from tqdm import tqdm

# ----------------------------
# 1. Load your classified data
# ----------------------------
input_csv = r"C:\Users\deoki\Downloads\data_scrape\reddit_comments_goemotions_clean.csv"
df = pd.read_csv(input_csv)
print(f"✅ Loaded {len(df)} comments with emotion classifications.")

# ----------------------------
# 2. Load sentiment analysis model
# ----------------------------
# Using cardiffnlp/twitter-roberta-base-sentiment-latest
# Trained on social media text, good for Reddit
model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
model.eval()

print(f"✅ Sentiment model loaded: {model_name}")

# ----------------------------
# 3. Define sentiment prediction function
# ----------------------------
def predict_sentiment(text):
    """
    Returns sentiment probabilities and label
    Labels: negative, neutral, positive
    """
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

# ----------------------------
# 4. Run sentiment analysis on Context_Text
# ----------------------------
# Use the same contextual text as emotion analysis
if 'Context_Text' not in df.columns:
    df['Context_Text'] = df['Post_Title'].fillna('') + " [SEP] " + df['Cleaned_Comment'].fillna('')

sentiment_results = []
for context_text in tqdm(df['Context_Text'], desc="Analyzing sentiment"):
    sentiments, label = predict_sentiment(context_text)
    result = {
        'Sentiment_Negative': sentiments['negative'],
        'Sentiment_Neutral': sentiments['neutral'],
        'Sentiment_Positive': sentiments['positive'],
        'Sentiment_Label': label
    }
    sentiment_results.append(result)

# ----------------------------
# 5. Add sentiment columns to dataframe
# ----------------------------
sentiment_df = pd.DataFrame(sentiment_results)
df = pd.concat([df, sentiment_df], axis=1)

print(f"\n✅ Sentiment analysis complete!")

# ----------------------------
# 6. Show sentiment distribution
# ----------------------------
print("\n📊 Sentiment Distribution:")
sentiment_counts = df['Sentiment_Label'].value_counts()
for sentiment, count in sentiment_counts.items():
    percentage = (count / len(df)) * 100
    print(f"  {sentiment.capitalize()}: {count} ({percentage:.1f}%)")

# ----------------------------
# 7. Show average sentiment scores
# ----------------------------
print("\n📊 Average Sentiment Scores:")
print(f"  Negative: {df['Sentiment_Negative'].mean():.3f}")
print(f"  Neutral:  {df['Sentiment_Neutral'].mean():.3f}")
print(f"  Positive: {df['Sentiment_Positive'].mean():.3f}")

# ----------------------------
# 8. Cross-analysis: Sentiment vs Top Emotions
# ----------------------------
print("\n📊 Sentiment by Top Emotion (Top 10 emotions):")
top_emotions = df['Top_Emotion'].value_counts().head(10).index
for emotion in top_emotions:
    emotion_df = df[df['Top_Emotion'] == emotion]
    sentiment_dist = emotion_df['Sentiment_Label'].value_counts()
    total = len(emotion_df)
    
    neg = sentiment_dist.get('negative', 0)
    neu = sentiment_dist.get('neutral', 0)
    pos = sentiment_dist.get('positive', 0)
    
    print(f"\n  {emotion.capitalize()} ({total} comments):")
    print(f"    Negative: {neg} ({neg/total*100:.0f}%)")
    print(f"    Neutral:  {neu} ({neu/total*100:.0f}%)")
    print(f"    Positive: {pos} ({pos/total*100:.0f}%)")

# ----------------------------
# 9. Save updated CSV with sentiment
# ----------------------------
output_csv = r"C:\Users\deoki\Downloads\data_scrape\reddit_comments_with_sentiment.csv"
df.to_csv(output_csv, index=False, encoding="utf-8-sig")
print(f"\n✅ Results saved to: reddit_comments_with_sentiment.csv")

# ----------------------------
# 10. Create sentiment summary CSV
# ----------------------------
summary_data = {
    'Metric': [
        'Total Comments',
        'Negative Count',
        'Neutral Count', 
        'Positive Count',
        'Negative %',
        'Neutral %',
        'Positive %',
        'Avg Negative Score',
        'Avg Neutral Score',
        'Avg Positive Score'
    ],
    'Value': [
        len(df),
        sentiment_counts.get('negative', 0),
        sentiment_counts.get('neutral', 0),
        sentiment_counts.get('positive', 0),
        f"{sentiment_counts.get('negative', 0)/len(df)*100:.2f}%",
        f"{sentiment_counts.get('neutral', 0)/len(df)*100:.2f}%",
        f"{sentiment_counts.get('positive', 0)/len(df)*100:.2f}%",
        f"{df['Sentiment_Negative'].mean():.3f}",
        f"{df['Sentiment_Neutral'].mean():.3f}",
        f"{df['Sentiment_Positive'].mean():.3f}"
    ]
}

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv(r"C:\Users\deoki\Downloads\data_scrape\sentiment_summary.csv", index=False)
print("✅ Summary saved to: sentiment_summary.csv")
