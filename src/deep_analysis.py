"""
Four follow-on analyses on the enriched corpus:
cross-loss linguistic fingerprinting, complicated-grief signal detection,
repeat-poster linguistic trajectories, and community response patterns.
"""

import json
import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_FILE = os.path.join(PROJECT_DIR, "results", "grief_posts_analyzed.csv")
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

sns.set_theme(style="whitegrid", font_scale=1.1)
PALETTE = sns.color_palette("muted")

print("Loading analyzed data...")
df = pd.read_csv(DATA_FILE)
print(f"Dataset: {len(df)} posts")


# Cross-loss linguistic fingerprinting
print("\n[1] Cross-loss linguistic fingerprinting")

COMPARE_CATS = ["Parent Loss", "Partner Loss", "Child/Pregnancy Loss",
                "Sibling Loss", "Friend Loss", "Pet Loss"]
compare_df = df[df["loss_category"].isin(COMPARE_CATS)].copy()
print(f"Posts in comparison categories: {len(compare_df)}")

emotion_cols = [c for c in df.columns
                if c.startswith("emotion_") and c != "emotion_neutral"]


def emotional_complexity(row):
    # Count emotions present above the row's own mean intensity.
    scores = [row[c] for c in emotion_cols if c in row.index]
    if not scores:
        return 0
    threshold = np.mean(scores)
    return sum(1 for s in scores if s > threshold)


def emotional_entropy(row):
    # Shannon entropy of the normalized emotion vector.
    scores = np.array([row[c] for c in emotion_cols if c in row.index])
    scores = scores + 1e-10
    scores = scores / scores.sum()
    return -np.sum(scores * np.log2(scores))

compare_df['emotional_complexity'] = compare_df.apply(emotional_complexity, axis=1)
compare_df['emotional_entropy'] = compare_df.apply(emotional_entropy, axis=1)

# Inexpressibility markers: phrases indicating that the writer cannot put
# the experience into words.
INEXPRESSIBILITY_MARKERS = [
    'words', 'describe', 'explain', 'express', 'articulate',
    'can\'t', 'cannot', 'unable', 'impossible', 'beyond',
    'no words', 'hard to', 'difficult to', 'struggle', 'struggling',
    'indescribable', 'unimaginable', 'incomprehensible', 'surreal',
    'don\'t know how', 'don\'t know what', 'can\'t explain',
    'can\'t describe', 'no way to', 'how do you', 'how do i',
]

def inexpressibility_score(text):
    text_lower = str(text).lower()
    count = sum(1 for marker in INEXPRESSIBILITY_MARKERS if marker in text_lower)
    word_count = len(text_lower.split())
    return count / max(word_count, 1) * 100


compare_df["inexpressibility"] = compare_df["full_text"].apply(inexpressibility_score)


# Temporal disorientation: entropy across past, present, future tense markers.
# High entropy indicates the writer alternates between tenses frequently.
def temporal_disorientation(row):
    vals = np.array([
        row.get("liwc_past_tense_markers", 0),
        row.get("liwc_present_tense_markers", 0),
        row.get("liwc_future_markers", 0),
    ])
    if vals.sum() == 0:
        return 0
    vals = vals / vals.sum()
    return -np.sum(vals * np.log2(vals + 1e-10))


compare_df["temporal_disorientation"] = compare_df.apply(temporal_disorientation, axis=1)

# Identity disruption: phrases indicating loss of self
IDENTITY_MARKERS = [
    'who am i', 'don\'t know who', 'lost myself', 'losing myself',
    'not the same', 'changed person', 'different person', 'half of me',
    'part of me died', 'part of me is gone', 'don\'t recognize',
    'stranger', 'shell', 'empty shell', 'going through the motions',
    'autopilot', 'identity', 'purpose', 'meaning', 'meaningless',
    'pointless', 'what\'s the point', 'why bother', 'why go on',
    'who i was', 'used to be', 'old self', 'former self',
    'my whole world', 'my everything', 'my reason', 'my anchor',
]

def identity_disruption_score(text):
    text_lower = str(text).lower()
    count = sum(1 for m in IDENTITY_MARKERS if m in text_lower)
    word_count = len(text_lower.split())
    return count / max(word_count, 1) * 100

compare_df["identity_disruption"] = compare_df["full_text"].apply(identity_disruption_score)

# Somatic markers: bodily expressions of grief
SOMATIC_MARKERS = [
    'chest', 'heart', 'stomach', 'nausea', 'nauseous', 'sick',
    'can\'t breathe', 'can\'t eat', 'can\'t sleep', 'insomnia',
    'exhausted', 'exhaustion', 'fatigue', 'tired', 'drained',
    'weight', 'lost weight', 'gained weight', 'appetite',
    'headache', 'body', 'physical', 'pain', 'ache', 'aching',
    'shaking', 'trembling', 'vomit', 'panic attack', 'panic attacks',
    'heart racing', 'chest tight', 'knot', 'hollow', 'heavy',
    'weak', 'collapsed', 'faint', 'dizzy', 'numbness',
]

def somatic_score(text):
    text_lower = str(text).lower()
    count = sum(1 for m in SOMATIC_MARKERS if m in text_lower)
    word_count = len(text_lower.split())
    return count / max(word_count, 1) * 100

compare_df["somatic_grief"] = compare_df["full_text"].apply(somatic_score)

# Figure 7: per-category fingerprints across the five constructs above
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 7a: Emotional Complexity by Loss Type
complexity_by_cat = compare_df.groupby('loss_category')['emotional_entropy'].mean().sort_values()
colors = sns.color_palette("deep", len(complexity_by_cat))
axes[0,0].barh(complexity_by_cat.index, complexity_by_cat.values, color=colors)
axes[0,0].set_title('Emotional Complexity\n(Shannon Entropy of Emotion Distribution)')
axes[0,0].set_xlabel('Entropy (higher = more mixed emotions)')

# 7b: Inexpressibility by Loss Type
inexpr_by_cat = compare_df.groupby('loss_category')['inexpressibility'].mean().sort_values()
axes[0,1].barh(inexpr_by_cat.index, inexpr_by_cat.values, color=colors)
axes[0,1].set_title('Language of Inexpressibility\n("I can\'t put this into words")')
axes[0,1].set_xlabel('Inexpressibility Score')

# 7c: Temporal Disorientation
temp_dis_by_cat = compare_df.groupby('loss_category')['temporal_disorientation'].mean().sort_values()
axes[0,2].barh(temp_dis_by_cat.index, temp_dis_by_cat.values, color=colors)
axes[0,2].set_title('Temporal Disorientation\n(Mixing Past/Present/Future Tenses)')
axes[0,2].set_xlabel('Temporal Entropy')

# 7d: Identity Disruption
id_by_cat = compare_df.groupby('loss_category')['identity_disruption'].mean().sort_values()
axes[1,0].barh(id_by_cat.index, id_by_cat.values, color=colors)
axes[1,0].set_title('Identity Disruption Language\n("I don\'t know who I am anymore")')
axes[1,0].set_xlabel('Identity Disruption Score')

# 7e: Somatic Grief
somatic_by_cat = compare_df.groupby('loss_category')['somatic_grief'].mean().sort_values()
axes[1,1].barh(somatic_by_cat.index, somatic_by_cat.values, color=colors)
axes[1,1].set_title('Somatic/Physical Grief Language\n(Grief Felt in the Body)')
axes[1,1].set_xlabel('Somatic Grief Score')

# 7f: Radar-style comparison (using grouped bar chart)
metrics = ['emotional_entropy', 'inexpressibility', 'temporal_disorientation',
           'identity_disruption', 'somatic_grief']
metric_labels = ['Emotional\nComplexity', 'Inexpres-\nsibility', 'Temporal\nDisorient.',
                 'Identity\nDisruption', 'Somatic\nGrief']

# Normalize each metric to 0-1 for comparison
radar_data = compare_df.groupby('loss_category')[metrics].mean()
radar_norm = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min())

# Select key categories for clarity
key_cats = ['Child/Pregnancy Loss', 'Partner Loss', 'Parent Loss', 'Pet Loss']
radar_sub = radar_norm.loc[radar_norm.index.isin(key_cats)]

x = np.arange(len(metrics))
width = 0.2
cat_colors = {'Child/Pregnancy Loss': '#e74c3c', 'Partner Loss': '#3498db',
              'Parent Loss': '#2ecc71', 'Pet Loss': '#9b59b6'}

for i, (cat, row) in enumerate(radar_sub.iterrows()):
    axes[1,2].bar(x + i*width, row.values, width, label=cat,
                  color=cat_colors.get(cat, PALETTE[i]), alpha=0.85)

axes[1,2].set_xticks(x + width * 1.5)
axes[1,2].set_xticklabels(metric_labels, fontsize=9)
axes[1,2].set_title('Grief Fingerprint Comparison\n(Normalized 0-1)')
axes[1,2].legend(fontsize=8, loc='upper right')
axes[1,2].set_ylabel('Normalized Score')

plt.suptitle('How Grief Looks Different Across Loss Types',
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig7_cross_loss_fingerprints.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig7_cross_loss_fingerprints.png")

# Print key findings
print("\nKey Cross-Loss Findings:")
for metric, label in zip(metrics, ['Emotional Complexity', 'Inexpressibility',
                                    'Temporal Disorientation', 'Identity Disruption',
                                    'Somatic Grief']):
    by_cat = compare_df.groupby('loss_category')[metric].mean()
    highest = by_cat.idxmax()
    lowest = by_cat.idxmin()
    print(f"  {label}: highest in {highest}, lowest in {lowest}")


# Complicated-grief signal detection using PG-13 dimensions
# (Prigerson et al. 2021) and ICD-11 prolonged grief criteria.
print("\n[2] Complicated grief signal detection")
PGD_DIMENSIONS = {
    'yearning_preoccupation': {
        'markers': [
            'can\'t stop thinking', 'constant', 'constantly', 'all the time',
            'every day', 'every moment', 'obsess', 'obsessing', 'obsessed',
            'preoccupied', 'consumed', 'consuming', 'overwhelming',
            'yearning', 'longing', 'aching', 'craving', 'desperate',
            'need them', 'need him', 'need her', 'want them back',
            'want him back', 'want her back', 'come back',
        ],
        'description': 'Persistent yearning/preoccupation with the deceased',
    },
    'emotional_numbness': {
        'markers': [
            'numb', 'numbness', 'nothing', 'feel nothing', 'empty', 'emptiness',
            'void', 'hollow', 'blank', 'detached', 'disconnected',
            'going through the motions', 'autopilot', 'robot', 'robotic',
            'can\'t feel', 'don\'t feel', 'stopped feeling', 'flat',
            'dead inside', 'emotionless',
        ],
        'description': 'Emotional numbness/detachment',
    },
    'disbelief_denial': {
        'markers': [
            'can\'t believe', 'don\'t believe', 'disbelief', 'denial',
            'surreal', 'unreal', 'dream', 'nightmare', 'wake up',
            'not real', 'doesn\'t feel real', 'can\'t be', 'impossible',
            'refuse to believe', 'keep expecting', 'waiting for',
            'pick up the phone', 'walk through the door',
            'feels like yesterday', 'still expect',
        ],
        'description': 'Difficulty accepting the reality of the loss',
    },
    'identity_confusion': {
        'markers': [
            'who am i', 'lost myself', 'don\'t know who', 'identity',
            'purpose', 'meaningless', 'pointless', 'what\'s the point',
            'no reason', 'no purpose', 'lost my way', 'don\'t belong',
            'part of me died', 'half of me', 'my other half',
            'defined by', 'without them', 'alone in the world',
        ],
        'description': 'Confusion about identity/role/sense of self',
    },
    'avoidance_withdrawal': {
        'markers': [
            'avoid', 'avoiding', 'avoidance', 'can\'t face', 'hide',
            'hiding', 'withdrawn', 'withdrawal', 'isolate', 'isolating',
            'isolation', 'shut down', 'shut out', 'push away',
            'don\'t want to see', 'can\'t go', 'can\'t look',
            'stay in bed', 'don\'t leave', 'stopped going',
            'cancelled', 'quit', 'gave up',
        ],
        'description': 'Avoidance of reminders / social withdrawal',
    },
    'bitterness_anger': {
        'markers': [
            'bitter', 'bitterness', 'angry', 'anger', 'furious', 'rage',
            'unfair', 'unjust', 'injustice', 'why me', 'why us',
            'hate the world', 'hate god', 'hate everything',
            'jealous', 'jealousy', 'envious', 'resentment', 'resent',
            'punished', 'punishment', 'deserve',
        ],
        'description': 'Bitterness or anger about the loss',
    },
    'functional_impairment': {
        'markers': [
            'can\'t work', 'can\'t function', 'can\'t concentrate',
            'can\'t focus', 'struggling at work', 'called in sick',
            'quit my job', 'failing', 'falling apart', 'barely functioning',
            'can\'t get out of bed', 'can\'t eat', 'can\'t sleep',
            'lost weight', 'gained weight', 'drinking', 'medication',
            'hospitalized', 'emergency', 'break down', 'breakdown',
        ],
        'description': 'Difficulty functioning in daily life',
    },
}


def score_pgd_dimensions(text):
    text_lower = str(text).lower()
    word_count = len(text_lower.split())
    return {
        dim: sum(1 for m in info["markers"] if m in text_lower) / max(word_count, 1) * 100
        for dim, info in PGD_DIMENSIONS.items()
    }


pgd_scores = df["full_text"].apply(score_pgd_dimensions)
pgd_df = pd.DataFrame(pgd_scores.tolist())
for col in pgd_df.columns:
    df[f"pgd_{col}"] = pgd_df[col]

pgd_cols = [f"pgd_{dim}" for dim in PGD_DIMENSIONS.keys()]
df["pgd_composite"] = df[pgd_cols].mean(axis=1)
df["pgd_risk"] = pd.qcut(df["pgd_composite"], q=[0, 0.5, 0.85, 1.0],
                          labels=["Low", "Moderate", "High"])

print("\nPGD risk distribution:")
print(df["pgd_risk"].value_counts(normalize=True).round(3))

# Figure 8: PGD dimension prevalence and per-category risk
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 8a: PGD dimension scores (overall)
dim_means = df[pgd_cols].mean().sort_values(ascending=True)
dim_means.index = [d.replace('pgd_', '').replace('_', ' ').title() for d in dim_means.index]
colors_pgd = sns.color_palette("Reds_r", len(dim_means))
axes[0,0].barh(dim_means.index, dim_means.values, color=colors_pgd)
axes[0,0].set_title('Prevalence of PGD Symptom Dimensions\nAcross All Posts')
axes[0,0].set_xlabel('Mean Score (markers per 100 words)')

# 8b: PGD dimensions by loss type
pgd_by_loss = df[df['loss_category'].isin(COMPARE_CATS)].groupby('loss_category')[pgd_cols].mean()
pgd_by_loss.columns = [c.replace('pgd_', '').replace('_', '\n') for c in pgd_by_loss.columns]
sns.heatmap(pgd_by_loss, annot=True, fmt='.3f', cmap='YlOrRd',
            ax=axes[0,1], cbar_kws={'label': 'Score'})
axes[0,1].set_title('PGD Dimensions by Loss Category')
axes[0,1].set_ylabel('')

# 8c: Risk level distribution by loss category
risk_by_cat = df[df['loss_category'].isin(COMPARE_CATS)].groupby(
    ['loss_category', 'pgd_risk']).size().unstack(fill_value=0)
risk_pct = risk_by_cat.div(risk_by_cat.sum(axis=1), axis=0)
risk_pct.plot(kind='bar', stacked=True, ax=axes[1,0],
              color=['#2ecc71', '#f39c12', '#e74c3c'])
axes[1,0].set_title('PGD Risk Distribution by Loss Category')
axes[1,0].set_ylabel('Proportion of Posts')
axes[1,0].set_xticklabels(axes[1,0].get_xticklabels(), rotation=45, ha='right')
axes[1,0].legend(title='Risk Level')

# Compare emotion profiles between high- and low-risk posts
high_risk = df[df['pgd_risk'] == 'High']
low_risk = df[df['pgd_risk'] == 'Low']
emotion_cols_clean = [c for c in df.columns if c.startswith('emotion_')]

high_emotions = high_risk[emotion_cols_clean].mean()
low_emotions = low_risk[emotion_cols_clean].mean()

comparison = pd.DataFrame({
    'High PGD Risk': high_emotions,
    'Low PGD Risk': low_emotions
})
comparison.index = [c.replace('emotion_', '').title() for c in comparison.index]
comparison.plot(kind='bar', ax=axes[1,1], color=['#e74c3c', '#3498db'])
axes[1,1].set_title('Emotion Profile: High vs Low PGD Risk')
axes[1,1].set_ylabel('Mean Emotion Score')
axes[1,1].set_xticklabels(axes[1,1].get_xticklabels(), rotation=45, ha='right')

plt.suptitle('Complicated Grief Signal Detection\n(Based on PG-13 Clinical Criteria)',
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig8_complicated_grief.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig8_complicated_grief.png")

print(f"\nHigh-risk posts: {len(high_risk)} ({len(high_risk)/len(df)*100:.1f}%)")
high_cat = df[df["pgd_risk"] == "High"]["loss_category"].value_counts(normalize=True).head(3)
print("High-risk loss categories:")
for cat, pct in high_cat.items():
    print(f"  {cat}: {pct*100:.1f}%")

print("\nMost elevated PGD dimension per loss category:")
for cat in COMPARE_CATS:
    cat_data = df[df["loss_category"] == cat][pgd_cols].mean()
    top_dim = cat_data.idxmax().replace("pgd_", "").replace("_", " ")
    print(f"  {cat}: {top_dim} ({cat_data.max():.4f})")


# Repeat-poster linguistic trajectories
print("\n[3] Repeat-poster trajectories")

author_counts = df[df["author"] != "[deleted]"]["author"].value_counts()
repeat_authors = author_counts[author_counts >= 3].index.tolist()
print(f"Authors with 3+ posts: {len(repeat_authors)} "
      f"(total posts: {df[df['author'].isin(repeat_authors)].shape[0]})")

if len(repeat_authors) > 0:
    repeat_df = df[df['author'].isin(repeat_authors)].sort_values(['author', 'created_utc'])

    # For each repeat author, compute trajectory metrics
    trajectories = []
    for author in repeat_authors:
        author_posts = repeat_df[repeat_df['author'] == author].sort_values('created_utc')
        n_posts = len(author_posts)

        # Split into first half and second half of their posting history
        mid = n_posts // 2
        early = author_posts.iloc[:max(mid, 1)]
        late = author_posts.iloc[max(mid, 1):]

        if len(early) == 0 or len(late) == 0:
            continue

        trajectory = {
            'author': author,
            'n_posts': n_posts,
            'days_active': (author_posts['created_utc'].max() - author_posts['created_utc'].min()) / 86400,
            # Sentiment trajectory
            'early_sentiment': early['vader_compound'].mean(),
            'late_sentiment': late['vader_compound'].mean(),
            'sentiment_change': late['vader_compound'].mean() - early['vader_compound'].mean(),
            # Emotion trajectories
            'early_sadness': early['emotion_sadness'].mean(),
            'late_sadness': late['emotion_sadness'].mean(),
            'sadness_change': late['emotion_sadness'].mean() - early['emotion_sadness'].mean(),
            'early_anger': early['emotion_anger'].mean(),
            'late_anger': late['emotion_anger'].mean(),
            'anger_change': late['emotion_anger'].mean() - early['emotion_anger'].mean(),
            'early_acceptance': early['emotion_acceptance'].mean(),
            'late_acceptance': late['emotion_acceptance'].mean(),
            'acceptance_change': late['emotion_acceptance'].mean() - early['emotion_acceptance'].mean(),
            # Linguistic trajectory
            'early_word_count': early['word_count'].mean(),
            'late_word_count': late['word_count'].mean(),
            'word_count_change': late['word_count'].mean() - early['word_count'].mean(),
            # PGD trajectory
            'early_pgd': early['pgd_composite'].mean(),
            'late_pgd': late['pgd_composite'].mean(),
            'pgd_change': late['pgd_composite'].mean() - early['pgd_composite'].mean(),
        }
        trajectories.append(trajectory)

    traj_df = pd.DataFrame(trajectories)

    # Figure 9: trajectories of sentiment, emotion, and PGD scores
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 9a: Sentiment change distribution
    axes[0,0].hist(traj_df['sentiment_change'], bins=30, color='#3498db',
                   edgecolor='white', alpha=0.8)
    axes[0,0].axvline(x=0, color='red', linestyle='--', linewidth=2,
                      label='No change')
    axes[0,0].axvline(x=traj_df['sentiment_change'].mean(), color='green',
                      linestyle='-', linewidth=2,
                      label=f'Mean: {traj_df["sentiment_change"].mean():.3f}')
    axes[0,0].set_title('Sentiment Change Over Time\n(Later Posts vs Earlier Posts)')
    axes[0,0].set_xlabel('Change in VADER Compound Score')
    axes[0,0].set_ylabel('Number of Users')
    axes[0,0].legend()

    # Count improvers vs decliners
    improvers = (traj_df['sentiment_change'] > 0.05).sum()
    decliners = (traj_df['sentiment_change'] < -0.05).sum()
    stable = len(traj_df) - improvers - decliners
    pct_imp = improvers / len(traj_df) * 100
    pct_dec = decliners / len(traj_df) * 100
    axes[0,0].text(0.95, 0.95, f'Improved: {pct_imp:.0f}%\nDeclined: {pct_dec:.0f}%\nStable: {100-pct_imp-pct_dec:.0f}%',
                   transform=axes[0,0].transAxes, ha='right', va='top',
                   fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 9b: Emotion evolution (early vs late)
    emotion_changes = {
        'Sadness': traj_df['sadness_change'].mean(),
        'Anger': traj_df['anger_change'].mean(),
        'Acceptance': traj_df['acceptance_change'].mean(),
    }
    colors_change = ['#e74c3c' if v < 0 else '#2ecc71' for v in emotion_changes.values()]
    axes[0,1].bar(emotion_changes.keys(), emotion_changes.values(), color=colors_change)
    axes[0,1].set_title('Average Emotion Change Over Time\n(Repeat Posters)')
    axes[0,1].set_ylabel('Change in Score (positive = increase)')
    axes[0,1].axhline(y=0, color='black', linestyle='-', alpha=0.3)

    # 9c: PGD score change
    axes[1,0].scatter(traj_df['early_pgd'], traj_df['late_pgd'],
                      alpha=0.5, c=traj_df['pgd_change'], cmap='RdYlGn_r',
                      edgecolors='gray', linewidth=0.5)
    max_val = max(traj_df['early_pgd'].max(), traj_df['late_pgd'].max())
    axes[1,0].plot([0, max_val], [0, max_val], 'k--', alpha=0.3, label='No change line')
    axes[1,0].set_title('PGD Risk: Early vs Late Posts\n(Below diagonal = improving)')
    axes[1,0].set_xlabel('Early PGD Composite Score')
    axes[1,0].set_ylabel('Late PGD Composite Score')
    axes[1,0].legend()

    # 9d: Post length change (are people writing more or less?)
    axes[1,1].scatter(traj_df['early_word_count'], traj_df['late_word_count'],
                      alpha=0.5, c='#3498db', edgecolors='gray', linewidth=0.5)
    max_wc = max(traj_df['early_word_count'].max(), traj_df['late_word_count'].max())
    axes[1,1].plot([0, max_wc], [0, max_wc], 'k--', alpha=0.3)
    axes[1,1].set_title('Post Length: Early vs Late\n(Above diagonal = writing more)')
    axes[1,1].set_xlabel('Early Avg Word Count')
    axes[1,1].set_ylabel('Late Avg Word Count')

    plt.suptitle('How Grief Language Evolves Over Time\n(Repeat Posters with 3+ Posts)',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fig9_trajectories.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: fig9_trajectories.png")

    print(f"\nKey Trajectory Findings:")
    print(f"  Mean sentiment change: {traj_df['sentiment_change'].mean():.4f}")
    print(f"  Users who improved: {pct_imp:.1f}%")
    print(f"  Users who declined: {pct_dec:.1f}%")
    print(f"  Mean PGD change: {traj_df['pgd_change'].mean():.4f}")
    print(f"  Mean acceptance change: {traj_df['acceptance_change'].mean():.4f}")
else:
    print("Not enough repeat posters for trajectory analysis.")


# Community response: which grief patterns attract more engagement
print("\n[4] Community response patterns")

# Figure 10: engagement vs emotion, risk, intensity, and length
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 10a: Engagement by dominant emotion
emotion_engagement = df.groupby('dominant_emotion').agg(
    mean_comments=('num_comments', 'mean'),
    mean_score=('score', 'mean'),
    count=('id', 'count')
).sort_values('mean_comments', ascending=True)

# Only show emotions with enough posts
emotion_engagement = emotion_engagement[emotion_engagement['count'] >= 20]

axes[0,0].barh(emotion_engagement.index, emotion_engagement['mean_comments'],
               color='#3498db', alpha=0.7, label='Avg Comments')
axes[0,0].set_title('Community Response by Dominant Emotion')
axes[0,0].set_xlabel('Average Number of Comments')
axes[0,0].legend()

# 10b: Engagement by PGD risk level
risk_engagement = df.groupby('pgd_risk').agg(
    mean_comments=('num_comments', 'mean'),
    mean_score=('score', 'mean'),
    median_comments=('num_comments', 'median'),
).reindex(['Low', 'Moderate', 'High'])

x_risk = np.arange(3)
axes[0,1].bar(x_risk - 0.15, risk_engagement['mean_comments'], 0.3,
              label='Mean Comments', color='#3498db')
axes[0,1].bar(x_risk + 0.15, risk_engagement['mean_score'], 0.3,
              label='Mean Score', color='#e74c3c')
axes[0,1].set_xticks(x_risk)
axes[0,1].set_xticklabels(['Low Risk', 'Moderate', 'High Risk'])
axes[0,1].set_title('Community Engagement by PGD Risk Level')
axes[0,1].legend()

# 10c: Does emotional intensity predict engagement?
df['emotional_intensity'] = df[emotion_cols_clean].sum(axis=1)
intensity_bins = pd.qcut(df['emotional_intensity'], q=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
intensity_engagement = df.groupby(intensity_bins, observed=True)['num_comments'].mean()
axes[1,0].bar(range(len(intensity_engagement)), intensity_engagement.values,
              color=sns.color_palette("YlOrRd", 5))
axes[1,0].set_xticks(range(len(intensity_engagement)))
axes[1,0].set_xticklabels(intensity_engagement.index, fontsize=9)
axes[1,0].set_title('Does Emotional Intensity Attract More Support?')
axes[1,0].set_xlabel('Emotional Intensity Level')
axes[1,0].set_ylabel('Average Comments')

# 10d: Post length vs engagement (with diminishing returns?)
length_bins = pd.qcut(df['word_count'], q=10, duplicates='drop')
length_engagement = df.groupby(length_bins, observed=True)['num_comments'].mean()
bin_centers = [interval.mid for interval in length_engagement.index]
axes[1,1].plot(bin_centers, length_engagement.values, 'o-', color='#3498db', linewidth=2)
axes[1,1].set_title('Post Length vs Community Response\n(Do Longer Posts Get More Support?)')
axes[1,1].set_xlabel('Word Count')
axes[1,1].set_ylabel('Average Comments')

# Add correlation annotation
corr, pval = stats.spearmanr(df['word_count'], df['num_comments'])
axes[1,1].text(0.95, 0.95, f'Spearman ρ = {corr:.3f}\np = {pval:.2e}',
               transform=axes[1,1].transAxes, ha='right', va='top',
               fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle('How the Community Responds to Different Kinds of Grief',
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'fig10_community_response.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print("Saved: fig10_community_response.png")

# Statistical tests
print("\nKey Community Response Findings:")
for emotion in ['sadness', 'anger', 'guilt', 'joy']:
    dom_posts = df[df['dominant_emotion'] == emotion]
    if len(dom_posts) >= 10:
        print(f"  {emotion.title()} posts: mean {dom_posts['num_comments'].mean():.1f} comments, "
              f"mean score {dom_posts['score'].mean():.1f}")

print(f"\n  Post length ↔ comments correlation: ρ={corr:.3f} (p={pval:.2e})")

# Does the community respond differently to anger vs sadness?
anger_comments = df[df['dominant_emotion'] == 'anger']['num_comments']
sadness_comments = df[df['dominant_emotion'] == 'sadness']['num_comments']
if len(anger_comments) >= 10 and len(sadness_comments) >= 10:
    u_stat, u_pval = stats.mannwhitneyu(anger_comments, sadness_comments, alternative='two-sided')
    print(f"\n  Anger vs Sadness engagement (Mann-Whitney U):")
    print(f"    Anger mean comments: {anger_comments.mean():.1f}")
    print(f"    Sadness mean comments: {sadness_comments.mean():.1f}")
    print(f"    p-value: {u_pval:.4f}")


# Persist the deep-analysis dataset and summary
print("\nSaving results")
df.to_csv(os.path.join(RESULTS_DIR, "grief_posts_deep_analysis.csv"), index=False)
print("Saved grief_posts_deep_analysis.csv")

if len(repeat_authors) > 0:
    traj_df.to_csv(os.path.join(RESULTS_DIR, "trajectories.csv"), index=False)
    print("Saved trajectories.csv")

# Summary of deep analysis
deep_summary = {
    'cross_loss': {
        'categories_compared': COMPARE_CATS,
        'posts_compared': len(compare_df),
        'highest_emotional_complexity': compare_df.groupby('loss_category')['emotional_entropy'].mean().idxmax(),
        'highest_inexpressibility': compare_df.groupby('loss_category')['inexpressibility'].mean().idxmax(),
        'highest_identity_disruption': compare_df.groupby('loss_category')['identity_disruption'].mean().idxmax(),
        'highest_somatic': compare_df.groupby('loss_category')['somatic_grief'].mean().idxmax(),
    },
    'complicated_grief': {
        'high_risk_posts': int(len(high_risk)),
        'high_risk_pct': round(len(high_risk) / len(df) * 100, 1),
        'most_elevated_dimension': df[pgd_cols].mean().idxmax().replace('pgd_', ''),
        'dimension_scores': {d.replace('pgd_', ''): round(v, 4) for d, v in df[pgd_cols].mean().items()},
    },
    'trajectories': {
        'repeat_authors': len(repeat_authors),
        'mean_sentiment_change': round(traj_df['sentiment_change'].mean(), 4) if len(repeat_authors) > 0 else None,
        'pct_improved': round(pct_imp, 1) if len(repeat_authors) > 0 else None,
        'pct_declined': round(pct_dec, 1) if len(repeat_authors) > 0 else None,
    },
    'community': {
        'length_engagement_corr': round(corr, 3),
        'length_engagement_pval': float(f"{pval:.2e}"),
    },
}

with open(os.path.join(RESULTS_DIR, "deep_analysis_summary.json"), "w") as f:
    json.dump(deep_summary, f, indent=2, default=str)
print("Saved deep_analysis_summary.json")

print("\nDeep analysis complete (figures 7–10).")
