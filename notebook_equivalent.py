"""
Employee Sentiment Analysis - notebook equivalent script
Run this script inside a virtualenv after installing requirements.txt
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Sentiment: try TextBlob then fallback to VADER
try:
    from textblob import TextBlob
    def get_sentiment_textblob(text):
        blob = TextBlob(str(text))
        return blob.sentiment.polarity
    SENTIMENT_ENGINE = "textblob"
except Exception as e:
    # fallback to vader
    try:
        import nltk
        nltk.download('vader_lexicon', quiet=True)
        from nltk.sentiment import SentimentIntensityAnalyzer
        sia = SentimentIntensityAnalyzer()
        def get_sentiment_textblob(text):
            return sia.polarity_scores(str(text))['compound']
        SENTIMENT_ENGINE = "vader"
    except Exception as e2:
        def get_sentiment_textblob(text):
            return 0.0
        SENTIMENT_ENGINE = "none"

print("Sentiment engine:", SENTIMENT_ENGINE)

DATA = "/mnt/data/test(in).csv"
df = pd.read_csv(DATA)

# Basic cleanup: ensure a text column exists -- common names: 'feedback','comment','text','review'
text_cols = [c for c in df.columns if c.lower() in ('feedback','comment','text','review','employee_feedback')]
if len(text_cols)==0:
    # pick a column with object dtype
    obj_cols = df.select_dtypes(include='object').columns.tolist()
    if len(obj_cols)>0:
        text_col = obj_cols[0]
    else:
        text_col = df.columns[0]
else:
    text_col = text_cols[0]

print("Using text column:", text_col)

# Normalize date column if exists
date_cols = [c for c in df.columns if 'date' in c.lower()]
if len(date_cols)>0:
    date_col = date_cols[0]
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
else:
    date_col = None

# Sentiment scoring
df['sentiment_score'] = df[text_col].apply(get_sentiment_textblob)

# Labeling: thresholds
def label_from_score(x):
    if x >= 0.2:
        return 'Positive'
    elif x <= -0.2:
        return 'Negative'
    else:
        return 'Neutral'
df['sentiment_label'] = df['sentiment_score'].apply(label_from_score)

# EDA: basic stats
eda_report = df['sentiment_label'].value_counts(normalize=True).rename('proportion').reset_index()

# Monthly sentiment scoring (requires date)
if date_col:
    df['month'] = df[date_col].dt.to_period('M').astype(str)
    monthly = df.groupby('month')['sentiment_score'].mean().reset_index()
else:
    monthly = pd.DataFrame({'month':[], 'sentiment_score':[]})

# Employee ranking (requires employee id/name column)
employee_cols = [c for c in df.columns if c.lower() in ('employee','employee_id','name','employee_name')]
if len(employee_cols)>0:
    emp_col = employee_cols[0]
    ranking = df.groupby(emp_col)['sentiment_score'].mean().sort_values(ascending=False).reset_index()
else:
    emp_col = None
    ranking = pd.DataFrame()

# Flight risk identification heuristic:
# flag employees with 3 consecutive months of decreasing sentiment or low average
if emp_col and date_col:
    # compute monthly sentiment per employee
    tmp = df.groupby([emp_col, 'month'])['sentiment_score'].mean().reset_index()
    # simple heuristic: avg sentiment < 0 and last month's sentiment < previous month by > 0.2
    latest = tmp.sort_values(['month']).groupby(emp_col).tail(1).set_index(emp_col)
    prev = tmp.sort_values(['month']).groupby(emp_col).nth(-2).set_index(emp_col)
    fr = []
    for emp in latest.index:
        try:
            last = latest.loc[emp,'sentiment_score']
            previous = prev.loc[emp,'sentiment_score']
            if last < 0 and (previous - last) > 0.15:
                fr.append(emp)
        except Exception:
            continue
    flight_risk = fr
else:
    flight_risk = []

# Linear Regression: model monthly sentiment trend
if not monthly.empty:
    try:
        monthly['month_numeric'] = pd.to_datetime(monthly['month']).astype(int) // 10**9
        X = monthly[['month_numeric']].values
        y = monthly['sentiment_score'].values
        if len(monthly) >= 2:
            model = LinearRegression()
            model.fit(X,y)
            monthly['trend_pred'] = model.predict(X)
            coef = model.coef_[0]
        else:
            model = None
            coef = None
    except Exception:
        model = None
        coef = None
else:
    model = None
    coef = None

# Save artifacts
os.makedirs('artifacts', exist_ok=True)
df.to_csv('artifacts/processed_data.csv', index=False)
monthly.to_csv('artifacts/monthly_sentiment.csv', index=False)
if not ranking.empty:
    ranking.to_csv('artifacts/employee_ranking.csv', index=False)

print("Done. Artifacts saved in ./artifacts")
