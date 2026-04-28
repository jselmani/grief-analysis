"""
Five NLP techniques applied to the cleaned r/GriefSupport corpus:
sentiment (VADER), lexicon-based emotion classification, LIWC-style
linguistic features, LDA topic modeling, and temporal patterns.
"""

import json
import os
import re
import warnings

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_FILE = os.path.join(PROJECT_DIR, "data", "processed", "grief_posts_clean.csv")
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.1)
PALETTE = sns.color_palette("muted")

print("Loading data...")
df = pd.read_csv(DATA_FILE)
print(f"Dataset: {len(df)} posts")
print(f"Date range: {df['created_date'].min()} to {df['created_date'].max()}")


# Sentiment (VADER, Hutto & Gilbert 2014)
print("\n[1] Sentiment analysis (VADER)")

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sid = SentimentIntensityAnalyzer()

def vader_sentiment(text):
    scores = sid.polarity_scores(str(text))
    return scores['compound'], scores['pos'], scores['neg'], scores['neu']

print("Running VADER sentiment analysis...")
sentiment_results = df['full_text'].apply(vader_sentiment)
df['vader_compound'] = sentiment_results.apply(lambda x: x[0])
df['vader_positive'] = sentiment_results.apply(lambda x: x[1])
df['vader_negative'] = sentiment_results.apply(lambda x: x[2])
df['vader_neutral'] = sentiment_results.apply(lambda x: x[3])

# Classify sentiment
df['vader_label'] = pd.cut(df['vader_compound'],
                           bins=[-1.01, -0.05, 0.05, 1.01],
                           labels=['Negative', 'Neutral', 'Positive'])

print(f"\nSentiment Distribution:")
print(df['vader_label'].value_counts(normalize=True).round(3))

# Figure 1: sentiment overall and by loss category
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 1a: Overall distribution
sentiment_counts = df['vader_label'].value_counts()
colors_sent = ['#e74c3c', '#95a5a6', '#2ecc71']
axes[0].bar(sentiment_counts.index, sentiment_counts.values, color=colors_sent)
axes[0].set_title('Overall Sentiment Distribution in Grief Posts')
axes[0].set_ylabel('Number of Posts')
for i, (label, val) in enumerate(zip(sentiment_counts.index, sentiment_counts.values)):
    axes[0].text(i, val + 20, f'{val}\n({val/len(df)*100:.1f}%)', ha='center', fontsize=10)

# 1b: Sentiment by loss category
loss_cats = df[df['loss_category'] != 'General/Other']['loss_category'].value_counts()
top_categories = loss_cats.head(8).index.tolist()
cat_df = df[df['loss_category'].isin(top_categories)]

sentiment_by_cat = cat_df.groupby('loss_category')['vader_compound'].mean().sort_values()
colors_bar = ['#e74c3c' if v < -0.1 else '#2ecc71' if v > 0.1 else '#95a5a6'
              for v in sentiment_by_cat.values]
axes[1].barh(sentiment_by_cat.index, sentiment_by_cat.values, color=colors_bar)
axes[1].set_title('Average Sentiment by Loss Category')
axes[1].set_xlabel('VADER Compound Score')
axes[1].axvline(x=0, color='black', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig1_sentiment_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig1_sentiment_analysis.png")


# Emotion classification (NRC-derived lexicon, Mohammad & Turney 2013,
# extended with grief-specific vocabulary)
print("\n[2] Emotion classification (lexicon)")
EMOTION_LEXICON = {
    'sadness': [
        'sad', 'sadness', 'sorrow', 'sorrowful', 'unhappy', 'depressed', 'depression',
        'miserable', 'heartbroken', 'heartbreak', 'devastated', 'devastation',
        'grief', 'grieve', 'grieving', 'mourn', 'mourning', 'bereaved', 'bereavement',
        'cry', 'crying', 'cried', 'tears', 'weep', 'weeping', 'sob', 'sobbing',
        'lonely', 'loneliness', 'alone', 'isolated', 'isolation', 'empty', 'emptiness',
        'hollow', 'numb', 'numbness', 'pain', 'painful', 'suffering', 'suffer',
        'hurt', 'hurting', 'ache', 'aching', 'broken', 'shattered', 'crushed',
        'miss', 'missing', 'yearn', 'yearning', 'longing', 'lost', 'loss',
        'despair', 'hopeless', 'helpless', 'melancholy', 'gloomy', 'bleak',
        'tragic', 'tragedy', 'somber', 'morose', 'desolate', 'forlorn',
    ],
    'anger': [
        'angry', 'anger', 'mad', 'furious', 'rage', 'raging', 'enraged',
        'hate', 'hatred', 'loathe', 'despise', 'bitter', 'bitterness',
        'resentment', 'resent', 'resentful', 'frustrated', 'frustration',
        'irritated', 'irritation', 'annoyed', 'outraged', 'outrage',
        'unfair', 'injustice', 'unjust', 'hostile', 'hostility',
        'furiously', 'livid', 'infuriated', 'aggravated', 'irate',
        'vindictive', 'vengeful', 'scream', 'screaming', 'yell', 'yelling',
    ],
    'fear': [
        'fear', 'afraid', 'scared', 'frightened', 'terrified', 'terror',
        'anxiety', 'anxious', 'worry', 'worried', 'worrying', 'panic',
        'panicking', 'dread', 'dreading', 'nervous', 'uneasy', 'apprehensive',
        'overwhelmed', 'overwhelming', 'helpless', 'vulnerable', 'threat',
        'threatened', 'alarmed', 'horrified', 'horror', 'nightmare',
        'phobia', 'paranoid', 'paranoia', 'trembling', 'shaking',
    ],
    'joy': [
        'happy', 'happiness', 'joy', 'joyful', 'glad', 'grateful', 'gratitude',
        'thankful', 'blessed', 'love', 'loved', 'loving', 'cherish', 'cherished',
        'beautiful', 'wonderful', 'amazing', 'smile', 'smiling', 'smiled',
        'laugh', 'laughing', 'laughed', 'hope', 'hopeful', 'optimistic',
        'peace', 'peaceful', 'comfort', 'comforted', 'comforting',
        'celebrate', 'celebration', 'treasure', 'treasured', 'precious',
        'delight', 'delighted', 'pleasure', 'bliss', 'content', 'satisfied',
        'warm', 'warmth', 'fond', 'fondly', 'memories', 'remember',
    ],
    'disgust': [
        'disgust', 'disgusted', 'disgusting', 'revolting', 'repulsive',
        'gross', 'nasty', 'vile', 'sick', 'sickening', 'appalling',
        'abhorrent', 'repugnant', 'offensive', 'contempt', 'contemptuous',
        'distasteful', 'foul', 'horrible', 'horrendous', 'atrocious',
    ],
    'surprise': [
        'surprise', 'surprised', 'surprising', 'shocked', 'shock', 'shocking',
        'unexpected', 'unexpectedly', 'sudden', 'suddenly', 'disbelief',
        'unbelievable', 'incredible', 'astonished', 'astonishing', 'stunned',
        'speechless', 'bewildered', 'baffled', 'startled', 'amazed',
        'unprepared', 'unreal', 'surreal',
    ],
    'guilt': [
        'guilt', 'guilty', 'blame', 'blamed', 'blaming', 'fault',
        'regret', 'regretful', 'regretting', 'sorry', 'apologize',
        'ashamed', 'shame', 'shameful', 'remorse', 'remorseful',
        'responsible', 'responsibility', 'failed', 'failure', 'failing',
        'selfish', 'selfishness', 'unworthy', 'inadequate',
    ],
    'acceptance': [
        'accept', 'acceptance', 'accepting', 'peace', 'peaceful',
        'heal', 'healing', 'healed', 'recover', 'recovery', 'recovering',
        'cope', 'coping', 'adapt', 'adapting', 'adjust', 'adjusting',
        'move on', 'moving on', 'forward', 'strength', 'strong', 'stronger',
        'resilient', 'resilience', 'growth', 'growing', 'learn', 'learned',
        'understand', 'understanding', 'wisdom', 'grateful', 'gratitude',
    ],
}


def classify_emotions_lexicon(text):
    words = re.findall(r"\b[a-z]+\b", str(text).lower())
    total = len(words) if words else 1
    return {
        emotion: sum(1 for w in words if w in set(lexicon)) / total
        for emotion, lexicon in EMOTION_LEXICON.items()
    }


emotion_scores = df["full_text"].apply(classify_emotions_lexicon)
emotion_labels = list(EMOTION_LEXICON.keys())
for label in emotion_labels:
    df[f"emotion_{label}"] = emotion_scores.apply(lambda x, l=label: x.get(l, 0))
df["dominant_emotion"] = df[[f"emotion_{e}" for e in emotion_labels]].idxmax(axis=1)
df["dominant_emotion"] = df["dominant_emotion"].str.replace("emotion_", "")

print("\nDominant emotion distribution:")
print(df["dominant_emotion"].value_counts(normalize=True).round(3))

# Figure 2: emotion distribution and per-category profile
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 2a: Overall emotion distribution
emotion_means = df[[f'emotion_{e}' for e in emotion_labels]].mean().sort_values(ascending=True)
emotion_means.index = [e.replace('emotion_', '').title() for e in emotion_means.index]
emotion_colors = {
    'Sadness': '#3498db', 'Anger': '#e74c3c', 'Fear': '#9b59b6',
    'Disgust': '#27ae60', 'Joy': '#f1c40f', 'Surprise': '#e67e22',
    'Guilt': '#e67e22', 'Acceptance': '#2ecc71'
}
colors_em = [emotion_colors.get(e, '#95a5a6') for e in emotion_means.index]
axes[0].barh(emotion_means.index, emotion_means.values, color=colors_em)
axes[0].set_title('Average Emotion Scores Across All Grief Posts')
axes[0].set_xlabel('Mean Score')

# 2b: Emotion profile by loss category (heatmap)
emotion_by_cat = df[df['loss_category'].isin(top_categories)].groupby('loss_category')[
    [f'emotion_{e}' for e in emotion_labels]
].mean()
emotion_by_cat.columns = [c.replace('emotion_', '').title() for c in emotion_by_cat.columns]

sns.heatmap(emotion_by_cat, annot=True, fmt='.3f', cmap='YlOrRd',
            ax=axes[1], cbar_kws={'label': 'Score'})
axes[1].set_title('Emotion Profiles by Loss Category')
axes[1].set_ylabel('')

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig2_emotion_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig2_emotion_analysis.png")


# Linguistic features (LIWC-style word category proportions plus
# sentence-level descriptors)
print("\n[3] Linguistic feature extraction")
GRIEF_LEXICONS = {
    'first_person_singular': ['i', 'me', 'my', 'mine', 'myself'],
    'first_person_plural': ['we', 'us', 'our', 'ours', 'ourselves'],
    'past_tense_markers': ['was', 'were', 'had', 'did', 'went', 'said', 'told',
                           'knew', 'thought', 'felt', 'came', 'got', 'made',
                           'took', 'found', 'gave', 'used', 'loved'],
    'present_tense_markers': ['is', 'am', 'are', 'do', 'does', 'have', 'has',
                              'feel', 'think', 'know', 'want', 'need', 'try',
                              'go', 'come', 'see', 'say', 'make', 'get'],
    'future_markers': ['will', 'gonna', 'going to', 'shall', 'plan to',
                       'hope to', 'want to', 'need to', 'someday', 'eventually'],
    'death_words': ['died', 'death', 'dead', 'dying', 'passed', 'gone',
                    'lost', 'loss', 'funeral', 'burial', 'cremation',
                    'hospice', 'terminal', 'cancer', 'suicide', 'overdose',
                    'accident', 'murder', 'killed'],
    'grief_emotions': ['grief', 'grieve', 'grieving', 'mourn', 'mourning',
                       'heartbreak', 'heartbroken', 'devastated', 'shattered',
                       'numb', 'numbness', 'hollow', 'empty', 'ache', 'aching',
                       'yearning', 'longing', 'miss', 'missing'],
    'anger_words': ['angry', 'anger', 'mad', 'furious', 'rage', 'hate',
                    'unfair', 'injustice', 'bitter', 'resentment', 'resent',
                    'frustrated', 'frustrating'],
    'guilt_words': ['guilt', 'guilty', 'blame', 'fault', 'should have',
                    'could have', 'regret', 'sorry', 'ashamed', 'shame',
                    'failed', 'failure', 'wish i had', 'if only'],
    'coping_words': ['cope', 'coping', 'heal', 'healing', 'therapy',
                     'therapist', 'counselor', 'support', 'help', 'helping',
                     'grateful', 'gratitude', 'strength', 'strong',
                     'breathing', 'meditation', 'journal', 'exercise'],
    'cognitive_processing': ['understand', 'realize', 'think', 'thought',
                             'know', 'believe', 'wonder', 'question',
                             'why', 'how', 'reason', 'sense', 'meaning',
                             'purpose', 'accept', 'acceptance'],
    'social_words': ['friend', 'friends', 'family', 'people', 'someone',
                     'everyone', 'nobody', 'alone', 'lonely', 'isolated',
                     'together', 'community', 'support group'],
}


def tokenize_simple(text):
    return re.findall(r"\b[a-z]+\b", str(text).lower())


def compute_linguistic_features(text):
    words = tokenize_simple(text)
    total = len(words) if words else 1
    features = {
        f"liwc_{cat}": sum(1 for w in words if w in lex) / total
        for cat, lex in GRIEF_LEXICONS.items()
    }
    sentences = [s.strip() for s in re.split(r"[.!?]+", str(text)) if s.strip()]
    features["avg_sentence_length"] = (
        np.mean([len(s.split()) for s in sentences]) if sentences else 0
    )
    features["question_ratio"] = str(text).count("?") / max(len(sentences), 1)
    features["exclamation_ratio"] = str(text).count("!") / max(len(sentences), 1)
    features["type_token_ratio"] = len(set(words)) / total if total > 0 else 0
    features["avg_word_length"] = np.mean([len(w) for w in words]) if words else 0
    return features


ling_df = pd.DataFrame(df["full_text"].apply(compute_linguistic_features).tolist())
df = pd.concat([df, ling_df], axis=1)

# Figure 3: temporal orientation, self-reference, grief categories
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 3a: Temporal orientation (past vs present vs future)
temporal = df[df['loss_category'].isin(top_categories)].groupby('loss_category')[
    ['liwc_past_tense_markers', 'liwc_present_tense_markers', 'liwc_future_markers']
].mean()
temporal.columns = ['Past', 'Present', 'Future']
temporal.plot(kind='bar', ax=axes[0,0], color=['#3498db', '#2ecc71', '#e67e22'])
axes[0,0].set_title('Temporal Orientation by Loss Category')
axes[0,0].set_ylabel('Proportion of Words')
axes[0,0].set_xticklabels(axes[0,0].get_xticklabels(), rotation=45, ha='right')
axes[0,0].legend(title='Tense')

# 3b: Self-reference patterns
self_ref = df[df['loss_category'].isin(top_categories)].groupby('loss_category')[
    ['liwc_first_person_singular', 'liwc_first_person_plural']
].mean()
self_ref.columns = ['I/Me/My', 'We/Us/Our']
self_ref.plot(kind='bar', ax=axes[0,1], color=['#e74c3c', '#3498db'])
axes[0,1].set_title('Self-Reference Patterns by Loss Category')
axes[0,1].set_ylabel('Proportion of Words')
axes[0,1].set_xticklabels(axes[0,1].get_xticklabels(), rotation=45, ha='right')

# 3c: Grief-specific word categories
grief_cats = ['liwc_death_words', 'liwc_grief_emotions', 'liwc_anger_words',
              'liwc_guilt_words', 'liwc_coping_words', 'liwc_cognitive_processing']
grief_means = df[grief_cats].mean().sort_values(ascending=True)
grief_means.index = [i.replace('liwc_', '').replace('_', ' ').title() for i in grief_means.index]
axes[1,0].barh(grief_means.index, grief_means.values, color=PALETTE[:len(grief_means)])
axes[1,0].set_title('Grief-Specific Linguistic Categories (Overall)')
axes[1,0].set_xlabel('Mean Proportion of Words')

# 3d: Grief word categories by loss type (heatmap)
grief_by_cat = df[df['loss_category'].isin(top_categories)].groupby('loss_category')[grief_cats].mean()
grief_by_cat.columns = [c.replace('liwc_', '').replace('_', ' ').title() for c in grief_by_cat.columns]
sns.heatmap(grief_by_cat, annot=True, fmt='.4f', cmap='Blues', ax=axes[1,1])
axes[1,1].set_title('Grief Language by Loss Category')
axes[1,1].set_ylabel('')

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig3_linguistic_features.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig3_linguistic_features.png")


# Figure 4: word clouds per loss category
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Stop words for word cloud
STOP_WORDS = set(['the', 'and', 'to', 'of', 'a', 'in', 'is', 'it', 'that',
                  'was', 'for', 'on', 'are', 'with', 'as', 'at', 'be', 'this',
                  'have', 'from', 'or', 'an', 'but', 'not', 'by', 'they',
                  'she', 'he', 'her', 'his', 'him', 'we', 'you', 'my', 'me',
                  'your', 'our', 'their', 'its', 'been', 'had', 'has', 'would',
                  'could', 'should', 'will', 'can', 'do', 'did', 'does', 'just',
                  'so', 'than', 'too', 'very', 'also', 'about', 'up', 'out',
                  'if', 'when', 'what', 'which', 'who', 'how', 'all', 'each',
                  'every', 'both', 'few', 'more', 'most', 'other', 'some',
                  'such', 'no', 'nor', 'only', 'own', 'same', 'there',
                  'then', 'now', 'here', 'where', 'why', 'while', 'after',
                  'before', 'because', 'until', 'during', 'through', 'into',
                  'over', 'under', 'between', 'those', 'these', 'them',
                  'don', 'didn', 'doesn', 'wasn', 'weren', 'won', 'wouldn',
                  'couldn', 'shouldn', 'haven', 'hasn', 'aren', 'isn',
                  'like', 'get', 'got', 'going', 'go', 'know', 'really',
                  'even', 'still', 'back', 'much', 'one', 'want', 'make',
                  'think', 'say', 'said', 'told', 'tell', 'see', 'come',
                  'came', 'take', 'took', 'give', 'gave', 'let', 'put',
                  'thing', 'things', 'way', 'something', 'anything',
                  'everything', 'nothing', 'someone', 'anyone', 'everyone'])

wc_categories = {
    'Parent Loss': df[df['loss_category'] == 'Parent Loss']['full_text'],
    'Partner Loss': df[df['loss_category'] == 'Partner Loss']['full_text'],
    'Child/Pregnancy Loss': df[df['loss_category'] == 'Child/Pregnancy Loss']['full_text'],
    'Friend Loss': df[df['loss_category'] == 'Friend Loss']['full_text'],
}

for idx, (cat, texts) in enumerate(wc_categories.items()):
    ax = axes[idx // 2][idx % 2]
    combined = ' '.join(texts.astype(str))
    wc = WordCloud(width=800, height=400, background_color='white',
                   stopwords=STOP_WORDS, max_words=80,
                   colormap='viridis', min_font_size=10)
    wc.generate(combined)
    ax.imshow(wc, interpolation='bilinear')
    ax.set_title(f'{cat}', fontsize=14, fontweight='bold')
    ax.axis('off')

plt.suptitle('Most Frequent Words by Loss Category', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig4_wordclouds.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig4_wordclouds.png")


# Topic modeling with LDA (Blei, Ng & Jordan 2003)
print("\n[4] Topic modeling (LDA)")

from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

N_TOPICS = 10

# Generic conversational fillers added to the English stop list to keep
# topic words substantive rather than dominated by common verbs.
EXTRA_STOPS = [
    'just', 'like', 'know', 'don', 'feel', 'really', 'get', 'got', 'go',
    'going', 'want', 'would', 'could', 'time', 'day', 'life', 'one',
    'even', 'still', 'much', 'thing', 'things', 'way', 'back', 'make',
    'year', 'years', 'said', 'told', 'tell', 'say', 'think', 'thought',
    'people', 'person', 'didn', 'doesn', 'wasn', 'isn', 'aren', 'won',
    've', 'll', 're', 'let', 'lot', 'right', 'good', 'new', 'long',
    'come', 'came', 'take', 'took', 'never', 'always', 'something',
    'anything', 'everything', 'everyone', 'someone', 'nothing',
]

count_vec = CountVectorizer(
    max_features=3000,
    stop_words=list(set(EXTRA_STOPS + list(CountVectorizer(stop_words='english').get_stop_words()))),
    min_df=8,
    max_df=0.80,
)

docs = df['full_text'].tolist()
count_matrix = count_vec.fit_transform(docs)

# Fit LDA
lda = LatentDirichletAllocation(
    n_components=N_TOPICS,
    random_state=42,
    max_iter=30,
    learning_method="online",
    doc_topic_prior=0.1,
    topic_word_prior=0.01,
    n_jobs=-1,
)
topic_distributions = lda.fit_transform(count_matrix)
df["topic"] = topic_distributions.argmax(axis=1)
df["topic_confidence"] = topic_distributions.max(axis=1)

feature_names = count_vec.get_feature_names_out()
topic_words = {}
for topic_idx, topic in enumerate(lda.components_):
    top_word_indices = topic.argsort()[:-11:-1]
    top_words = [feature_names[i] for i in top_word_indices]
    topic_words[topic_idx] = top_words
    print(f"  Topic {topic_idx}: {', '.join(top_words[:6])}")
topic_info_records = []
for topic_idx, words in topic_words.items():
    count = (df['topic'] == topic_idx).sum()
    topic_info_records.append({
        'Topic': topic_idx,
        'Name': ', '.join(words[:5]),
        'Count': count,
        'Top_Words': ', '.join(words),
    })
topic_info = pd.DataFrame(topic_info_records)
topic_info.to_csv(os.path.join(RESULTS_DIR, 'topics.csv'), index=False)

print(f"Topics discovered: {N_TOPICS}")

# Figure 5: topic sizes and topic-level sentiment
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# 5a: Top topics by size
topic_info_sorted = topic_info.sort_values('Count', ascending=True)
topic_names = [name[:40] + '...' if len(name) > 40 else name for name in topic_info_sorted['Name']]
axes[0].barh(range(len(topic_info_sorted)), topic_info_sorted['Count'].values,
             color=PALETTE[:len(topic_info_sorted)])
axes[0].set_yticks(range(len(topic_info_sorted)))
axes[0].set_yticklabels(topic_names, fontsize=9)
axes[0].set_title('Topics by Number of Posts (LDA)')
axes[0].set_xlabel('Number of Posts')

# 5b: Topic sentiment comparison
topic_sentiment = df.groupby('topic').agg(
    mean_sentiment=('vader_compound', 'mean'),
    count=('id', 'count')
).sort_values('mean_sentiment')

colors_ts = ['#e74c3c' if v < -0.1 else '#2ecc71' if v > 0.1 else '#95a5a6'
             for v in topic_sentiment['mean_sentiment']]
axes[1].barh(range(len(topic_sentiment)), topic_sentiment['mean_sentiment'].values, color=colors_ts)
axes[1].set_yticks(range(len(topic_sentiment)))
topic_labels = [', '.join(topic_words[t][:3]) for t in topic_sentiment.index]
axes[1].set_yticklabels(topic_labels, fontsize=9)
axes[1].set_title('Topic Sentiment (Negative ← → Positive)')
axes[1].set_xlabel('Mean VADER Compound Score')
axes[1].axvline(x=0, color='black', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig5_topic_modeling.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig5_topic_modeling.png")


# Temporal patterns: posting time, day-of-week effects, hourly emotion drift
print("\n[5] Temporal analysis")

# Figure 6: posting volume and sentiment by day/hour
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 6a: Posting patterns by day of week
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_counts = df['day_of_week'].value_counts().reindex(day_order)
axes[0,0].bar(range(7), day_counts.values, color=PALETTE[:7])
axes[0,0].set_xticks(range(7))
axes[0,0].set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
axes[0,0].set_title('Grief Posts by Day of Week')
axes[0,0].set_ylabel('Number of Posts')

# 6b: Posting patterns by hour
hour_counts = df['hour_of_day'].value_counts().sort_index()
axes[0,1].plot(hour_counts.index, hour_counts.values, 'o-', color='#3498db', linewidth=2)
axes[0,1].fill_between(hour_counts.index, hour_counts.values, alpha=0.2, color='#3498db')
axes[0,1].set_title('Grief Posts by Hour of Day (UTC)')
axes[0,1].set_xlabel('Hour')
axes[0,1].set_ylabel('Number of Posts')
axes[0,1].set_xticks(range(0, 24, 2))

# 6c: Sentiment by day of week
day_sentiment = df.groupby('day_of_week')['vader_compound'].mean().reindex(day_order)
colors_day = ['#e74c3c' if v < day_sentiment.mean() else '#2ecc71'
              for v in day_sentiment.values]
axes[1,0].bar(range(7), day_sentiment.values, color=colors_day)
axes[1,0].set_xticks(range(7))
axes[1,0].set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
axes[1,0].set_title('Average Sentiment by Day of Week')
axes[1,0].set_ylabel('Mean VADER Compound Score')
axes[1,0].axhline(y=day_sentiment.mean(), color='black', linestyle='--', alpha=0.3,
                  label=f'Overall mean: {day_sentiment.mean():.3f}')
axes[1,0].legend()

# 6d: Emotion intensity by time of day
hour_emotions = df.groupby('hour_of_day')[
    ['emotion_sadness', 'emotion_anger', 'emotion_guilt', 'emotion_acceptance']
].mean()
axes[1,1].plot(hour_emotions.index, hour_emotions['emotion_sadness'], 'o-',
               label='Sadness', color='#3498db', linewidth=2)
axes[1,1].plot(hour_emotions.index, hour_emotions['emotion_anger'], 's-',
               label='Anger', color='#e74c3c', linewidth=2)
axes[1,1].plot(hour_emotions.index, hour_emotions['emotion_guilt'], '^-',
               label='Guilt', color='#e67e22', linewidth=2)
axes[1,1].plot(hour_emotions.index, hour_emotions['emotion_acceptance'], 'D-',
               label='Acceptance', color='#2ecc71', linewidth=2)
axes[1,1].set_title('Emotion Intensity by Hour of Day')
axes[1,1].set_xlabel('Hour (UTC)')
axes[1,1].set_ylabel('Mean Emotion Score')
axes[1,1].legend()
axes[1,1].set_xticks(range(0, 24, 2))

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig6_temporal_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig6_temporal_analysis.png")


# Persist enriched dataset and summary statistics
print("\nSaving results")
df.to_csv(os.path.join(RESULTS_DIR, "grief_posts_analyzed.csv"), index=False)
print("Saved grief_posts_analyzed.csv")

# Summary statistics
summary = {
    'dataset': {
        'total_posts': len(df),
        'date_range': f"{df['created_date'].min()} to {df['created_date'].max()}",
        'avg_word_count': round(df['word_count'].mean(), 1),
        'median_word_count': int(df['word_count'].median()),
        'unique_authors': df['author'].nunique(),
    },
    'sentiment': {
        'mean_compound': round(df['vader_compound'].mean(), 4),
        'pct_negative': round((df['vader_label'] == 'Negative').mean() * 100, 1),
        'pct_neutral': round((df['vader_label'] == 'Neutral').mean() * 100, 1),
        'pct_positive': round((df['vader_label'] == 'Positive').mean() * 100, 1),
        'most_negative_category': df.groupby('loss_category')['vader_compound'].mean().idxmin(),
        'most_positive_category': df.groupby('loss_category')['vader_compound'].mean().idxmax(),
    },
    'emotions': {
        'dominant_emotion_overall': df['dominant_emotion'].mode()[0],
        'emotion_means': {e: round(df[f'emotion_{e}'].mean(), 4) for e in emotion_labels},
    },
    'linguistic': {
        'avg_first_person_singular_pct': round(df['liwc_first_person_singular'].mean() * 100, 2),
        'avg_past_tense_pct': round(df['liwc_past_tense_markers'].mean() * 100, 2),
        'avg_present_tense_pct': round(df['liwc_present_tense_markers'].mean() * 100, 2),
        'avg_question_ratio': round(df['question_ratio'].mean(), 3),
    },
    'topics': {
        'num_topics': len(topic_info) - 1,
        'top_topics': topic_info[topic_info['Topic'] != -1].head(5)[['Topic', 'Name', 'Count']].to_dict('records'),
    }
}

with open(os.path.join(RESULTS_DIR, "analysis_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=str)
print("Saved analysis_summary.json")

print(f"\nAnalysis complete. {len(df)} posts, 6 figures generated.")
print(f"  Mean VADER compound: {df['vader_compound'].mean():.4f}")
print(f"  Modal dominant emotion: {df['dominant_emotion'].mode()[0]}")
print(f"  Lowest mean sentiment: "
      f"{df.groupby('loss_category')['vader_compound'].mean().idxmin()}")
print(f"  First-person singular share: "
      f"{df['liwc_first_person_singular'].mean()*100:.1f}% of tokens")
