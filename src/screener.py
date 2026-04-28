"""
Two-stage screening prototype for prolonged grief disorder indicators.

Stage 1 extracts NLP features from a free-text reflection:
VADER sentiment (Hutto & Gilbert 2014), an NRC-derived emotion lexicon
(Mohammad & Turney 2013), LIWC-style linguistic categories
(Pennebaker et al. 2015), and per-dimension scoring against the PG-13-R
framework (Prigerson et al. 2021). Stage 2 forwards the text and Stage 1
scores to a large language model for narrative interpretation.

This is a research prototype for AI380S26 and is not a diagnostic tool.

Modes:
    python screener.py --demo                    Stage 1 on three sample texts
    python screener.py --demo --api-key sk-...   Full pipeline on samples
    python screener.py --interactive             Interactive paste-and-screen
    python screener.py --evaluate                Stage 1 against the corpus
"""

import argparse
import json
import os
import re
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
DATA_FILE = os.path.join(RESULTS_DIR, "grief_posts_deep_analysis.csv")

sns.set_theme(style="whitegrid", font_scale=1.1)


# Stage 1: NLP feature extraction

vader = SentimentIntensityAnalyzer()

# NRC-derived emotion lexicon (Mohammad & Turney 2013), extended with
# grief-specific vocabulary observed in the corpus.
EMOTION_LEXICON = {
    'sadness': [
        'sad', 'sadness', 'sorrow', 'unhappy', 'depressed', 'depression',
        'miserable', 'heartbroken', 'heartbreak', 'devastated', 'devastation',
        'grief', 'grieve', 'grieving', 'mourn', 'mourning', 'bereaved',
        'cry', 'crying', 'cried', 'tears', 'weep', 'weeping', 'sob',
        'lonely', 'loneliness', 'alone', 'isolated', 'empty', 'emptiness',
        'hollow', 'numb', 'numbness', 'pain', 'painful', 'suffering',
        'hurt', 'hurting', 'ache', 'aching', 'broken', 'shattered',
        'miss', 'missing', 'yearn', 'yearning', 'longing', 'lost', 'loss',
        'despair', 'hopeless', 'helpless', 'melancholy', 'desolate',
    ],
    'anger': [
        'angry', 'anger', 'mad', 'furious', 'rage', 'enraged',
        'hate', 'hatred', 'loathe', 'bitter', 'bitterness',
        'resentment', 'resent', 'resentful', 'frustrated', 'frustration',
        'irritated', 'outraged', 'unfair', 'injustice', 'unjust',
        'livid', 'infuriated', 'scream', 'screaming',
    ],
    'fear': [
        'fear', 'afraid', 'scared', 'frightened', 'terrified', 'terror',
        'anxiety', 'anxious', 'worry', 'worried', 'panic',
        'dread', 'dreading', 'nervous', 'uneasy', 'apprehensive',
        'overwhelmed', 'overwhelming', 'vulnerable', 'nightmare',
        'horrified', 'horror', 'trembling', 'shaking',
    ],
    'joy': [
        'happy', 'happiness', 'joy', 'joyful', 'glad', 'grateful', 'gratitude',
        'thankful', 'blessed', 'love', 'loved', 'loving', 'cherish',
        'beautiful', 'wonderful', 'smile', 'smiling', 'smiled',
        'laugh', 'laughing', 'hope', 'hopeful', 'optimistic',
        'peace', 'peaceful', 'comfort', 'comforted', 'comforting',
        'treasure', 'treasured', 'precious', 'warm', 'warmth',
        'fond', 'fondly', 'memories', 'remember',
    ],
    'disgust': [
        'disgust', 'disgusted', 'disgusting', 'revolting', 'repulsive',
        'gross', 'nasty', 'sick', 'sickening', 'appalling', 'horrible',
    ],
    'surprise': [
        'surprise', 'surprised', 'shocking', 'shocked', 'shock',
        'unexpected', 'sudden', 'suddenly', 'disbelief',
        'unbelievable', 'stunned', 'speechless', 'bewildered',
        'unprepared', 'unreal', 'surreal',
    ],
    'guilt': [
        'guilt', 'guilty', 'blame', 'blamed', 'fault',
        'regret', 'regretful', 'sorry', 'ashamed', 'shame',
        'remorse', 'responsible', 'failed', 'failure',
        'selfish', 'inadequate',
    ],
    'acceptance': [
        'accept', 'acceptance', 'accepting', 'peace', 'peaceful',
        'heal', 'healing', 'recover', 'recovery', 'cope', 'coping',
        'adapt', 'adjust', 'forward', 'strength', 'strong', 'stronger',
        'resilient', 'resilience', 'growth', 'growing', 'grateful',
    ],
}

# LIWC-style word categories (Pennebaker et al. 2015), trimmed and adapted
# for grief language.
GRIEF_LEXICONS = {
    'first_person_singular': ['i', 'me', 'my', 'mine', 'myself'],
    'first_person_plural': ['we', 'us', 'our', 'ours', 'ourselves'],
    'past_tense': ['was', 'were', 'had', 'did', 'went', 'said', 'told',
                   'knew', 'thought', 'felt', 'came', 'got', 'made',
                   'took', 'found', 'gave', 'used', 'loved'],
    'present_tense': ['is', 'am', 'are', 'do', 'does', 'have', 'has',
                      'feel', 'think', 'know', 'want', 'need', 'try',
                      'go', 'come', 'see', 'say', 'make', 'get'],
    'future_markers': ['will', 'gonna', 'going to', 'shall', 'plan to',
                       'hope to', 'want to', 'someday', 'eventually'],
    'death_words': ['died', 'death', 'dead', 'dying', 'passed', 'gone',
                    'lost', 'loss', 'funeral', 'burial', 'cremation',
                    'hospice', 'terminal', 'cancer', 'suicide', 'overdose',
                    'accident', 'murder', 'killed'],
    'cognitive_processing': ['understand', 'realize', 'think', 'thought',
                             'know', 'believe', 'wonder', 'question',
                             'why', 'how', 'reason', 'meaning',
                             'purpose', 'accept', 'acceptance'],
    'coping_words': ['cope', 'coping', 'heal', 'healing', 'therapy',
                     'therapist', 'counselor', 'support', 'help',
                     'grateful', 'gratitude', 'strength', 'strong',
                     'breathing', 'meditation', 'journal', 'exercise'],
}

# PG-13-R clinical dimensions (Prigerson et al. 2021)
PGD_DIMENSIONS = {
    'yearning_preoccupation': {
        'description': 'Persistent yearning or preoccupation with the deceased',
        'clinical_note': 'Core criterion of PGD — intense longing that dominates daily life',
        'primary_markers': [
            "can't stop thinking", 'constant', 'constantly', 'all the time',
            'every day', 'every moment', 'every second', 'every minute',
            'obsess', 'obsessing', 'obsessed', 'preoccupied', 'consumed',
            'yearning', 'longing', 'aching for', 'craving',
            'need them', 'need him', 'need her', 'want them back',
            'want him back', 'want her back', 'come back', 'bring back',
            "all i think about", "can't get out of my head",
        ],
        'secondary_markers': [
            'miss', 'missing', 'wish', 'if only',
            'dream about', 'dreaming', 'hear their voice',
            'smell', 'look for', 'wait for', 'expecting',
        ],
        'weight': 1.0,
    },
    'emotional_numbness': {
        'description': 'Emotional numbness or detachment since the loss',
        'clinical_note': 'Disconnection from emotions, others, or life itself',
        'primary_markers': [
            'numb', 'numbness', 'feel nothing', "don't feel anything",
            'empty', 'emptiness', 'void', 'hollow', 'blank',
            'detached', 'disconnected', 'going through the motions',
            'autopilot', 'robot', 'robotic', 'mechanical',
            "can't feel", "don't feel", 'stopped feeling', 'flat',
            'dead inside', 'emotionless', 'shut down',
        ],
        'secondary_markers': [
            'distant', 'far away', 'fog', 'haze', 'daze',
            'unreal', 'not real', 'dreamlike',
        ],
        'weight': 0.9,
    },
    'disbelief_denial': {
        'description': 'Difficulty accepting the reality of the loss',
        'clinical_note': 'Persistent disbelief even when intellectually aware',
        'primary_markers': [
            "can't believe", "don't believe", 'disbelief', 'denial',
            'not real', "doesn't feel real", "can't accept",
            'refuse to believe', 'impossible', "can't be true",
            'keep expecting', 'waiting for', 'walk through the door',
            'pick up the phone', 'call them', 'text them',
            'still expect', 'feels like yesterday',
            'wake up', 'nightmare', 'bad dream',
        ],
        'secondary_markers': [
            'surreal', 'unreal', 'shock', 'shocked',
            'hard to believe', "doesn't make sense",
        ],
        'weight': 0.9,
    },
    'identity_confusion': {
        'description': 'Confusion about identity or sense of self',
        'clinical_note': 'Feeling that a part of oneself has died',
        'primary_markers': [
            'who am i', 'lost myself', "don't know who i am",
            'part of me died', 'part of me is gone', 'half of me',
            'my other half', 'lost my identity', "don't recognize myself",
            'empty shell', 'shell of myself',
            "what's the point", 'no purpose', 'meaningless',
            'pointless', 'no reason to', 'why go on',
            "don't belong", 'lost my way',
        ],
        'secondary_markers': [
            'used to be', 'who i was', 'old self', 'former self',
            'changed person', 'different person', 'not the same',
            'my whole world', 'my everything', 'my anchor',
        ],
        'weight': 0.85,
    },
    'avoidance_withdrawal': {
        'description': 'Avoidance of reminders or social withdrawal',
        'clinical_note': 'Deliberately avoiding people, places, or reminders',
        'primary_markers': [
            'avoid', 'avoiding', "can't face", "can't go",
            'hide', 'hiding', 'withdrawn', 'isolate', 'isolating',
            'isolation', 'shut out', 'push away', 'pushed everyone',
            "don't want to see", "can't look at", "can't bear",
            'stay in bed', "don't leave the house", 'stopped going',
            'cancelled', 'quit', 'gave up', 'dropped out',
        ],
        'secondary_markers': [
            'alone', 'lonely', "don't want to talk",
            "can't be around", 'too painful', 'triggers',
        ],
        'weight': 0.8,
    },
    'bitterness_anger': {
        'description': 'Bitterness or anger related to the loss',
        'clinical_note': 'Intense anger at the situation, others, or the deceased',
        'primary_markers': [
            'bitter', 'bitterness', 'angry', 'anger', 'furious', 'rage',
            'unfair', 'unjust', 'injustice', 'why me', 'why us', 'why them',
            'hate', 'hate the world', 'hate god', 'hate everything',
            'jealous', 'envious', 'resentment', 'resent',
            'punished', 'punishment', 'cursed',
        ],
        'secondary_markers': [
            'frustrated', 'frustration', 'irritated', 'mad',
            'outraged', 'betrayed', 'abandoned',
        ],
        'weight': 0.75,
    },
    'functional_impairment': {
        'description': 'Difficulty functioning in daily life',
        'clinical_note': 'Grief significantly interfering with work, relationships, or self-care',
        'primary_markers': [
            "can't work", "can't function", "can't concentrate",
            "can't focus", 'struggling at work', 'called in sick',
            'quit my job', 'failing', 'falling apart',
            'barely functioning', "can't get out of bed",
            "can't eat", "can't sleep", 'insomnia',
            'drinking', 'drinking too much', 'self medicate',
            'break down', 'breakdown',
            "can't take care", 'neglecting',
        ],
        'secondary_markers': [
            'exhausted', 'no energy', 'no motivation',
            'lost weight', 'gained weight', 'appetite',
            'medication', 'hospitalized', 'emergency room',
        ],
        'weight': 0.85,
    },
}

RISK_THRESHOLDS = {
    'low': (0, 0.15),
    'moderate': (0.15, 0.40),
    'elevated': (0.40, 0.65),
    'high': (0.65, float('inf')),
}


def tokenize(text):
    return re.findall(r"\b[a-z']+\b", text.lower())


def extract_sentiment(text):
    s = vader.polarity_scores(str(text))
    return {
        "compound": round(s["compound"], 4),
        "positive": round(s["pos"], 4),
        "negative": round(s["neg"], 4),
        "neutral": round(s["neu"], 4),
    }


def extract_emotions(text):
    words = re.findall(r"\b[a-z]+\b", str(text).lower())
    total = max(len(words), 1)
    scores = {
        emotion: round(sum(1 for w in words if w in set(lexicon)) / total, 5)
        for emotion, lexicon in EMOTION_LEXICON.items()
    }
    scores["dominant"] = (
        max(scores, key=scores.get) if any(v > 0 for v in scores.values()) else "none"
    )
    return scores


def extract_linguistic_features(text):
    words = tokenize(text)
    total = max(len(words), 1)

    features = {
        category: round(sum(1 for w in words if w in lexicon) / total, 5)
        for category, lexicon in GRIEF_LEXICONS.items()
    }
    sentences = [s.strip() for s in re.split(r"[.!?]+", str(text)) if s.strip()]
    features["avg_sentence_length"] = round(
        np.mean([len(s.split()) for s in sentences]) if sentences else 0, 2
    )
    features["question_ratio"] = round(str(text).count("?") / max(len(sentences), 1), 3)
    features["exclamation_ratio"] = round(str(text).count("!") / max(len(sentences), 1), 3)
    features["type_token_ratio"] = round(len(set(words)) / total, 4)
    features["word_count"] = len(words)
    return features


def score_pgd_dimensions(text):
    text_lower = str(text).lower()
    words = tokenize(text)
    word_count = max(len(words), 1)

    results = {}
    for dim_key, dim in PGD_DIMENSIONS.items():
        primary_hits = [m for m in dim['primary_markers'] if m in text_lower]
        secondary_hits = [m for m in dim['secondary_markers'] if m in text_lower]

        raw_score = (len(primary_hits) + 0.5 * len(secondary_hits)) / word_count * 100
        weighted_score = raw_score * dim['weight']

        results[dim_key] = {
            'score': round(weighted_score, 4),
            'raw_score': round(raw_score, 4),
            'primary_markers_found': primary_hits,
            'secondary_markers_found': secondary_hits,
            'description': dim['description'],
        }

    # Composite score
    composite = np.mean([r['score'] for r in results.values()])

    # Risk level
    risk_level = 'low'
    for level, (lo, hi) in RISK_THRESHOLDS.items():
        if lo <= composite < hi:
            risk_level = level
            break

    # Elevated dimensions
    elevated = [k for k, v in results.items() if v['score'] > 0.15]

    return {
        'dimensions': results,
        'composite_score': round(composite, 4),
        'risk_level': risk_level,
        'elevated_dimensions': elevated,
    }


def run_stage1(text):
    return {
        "text_length": len(text.split()),
        "sentiment": extract_sentiment(text),
        "emotions": extract_emotions(text),
        "linguistic": extract_linguistic_features(text),
        "pgd": score_pgd_dimensions(text),
    }


# Stage 2: LLM interpretation

SYSTEM_PROMPT = """You are a grief-language analysis assistant in a research prototype
for an academic project (AI380S26, AI in Healthcare). You read free-text grief
reflections together with the Stage 1 NLP scores and produce a written interpretation.

Constraints:
- You are not a therapist. Do not diagnose.
- Frame observations as patterns in language, not clinical findings.
- Use a measured, supportive tone.
- When risk indicators are elevated, point the reader toward professional support.
- Do not minimize the writer's experience or compare it to others.

Framework:
The Stage 1 pipeline scores the text against the seven PG-13-R dimensions
(Prigerson et al. 2021): yearning/preoccupation, emotional numbness, disbelief/denial,
identity confusion, avoidance/withdrawal, bitterness/anger, and functional impairment.
Your task is to combine those scores with the text itself, including signals that
lexicon matching alone cannot capture: contradictions between stated affect and
described behavior, coping signals interleaved with distress, temporal context,
protective factors, and metaphorical language.

Response format (under 500 words):
1. Overall reflection on the writing.
2. What the words reveal: three to five observations that synthesize the scores
   with the text.
3. Strengths and protective factors evident in the passage.
4. Areas of concern, explained without alarm.
5. Recommendations tailored to the specific patterns observed.
6. Disclaimer noting that this is a research prototype, not a clinical assessment."""


def build_stage2_prompt(text, stage1_results):
    s = stage1_results
    sent = s["sentiment"]
    emo = s["emotions"]
    ling = s["linguistic"]
    pgd = s["pgd"]

    pgd_lines = []
    for dim_key, dim_data in pgd["dimensions"].items():
        dim_name = dim_key.replace("_", " ").title()
        markers = dim_data["primary_markers_found"] + dim_data["secondary_markers_found"]
        marker_str = ", ".join(markers[:6]) if markers else "none detected"
        pgd_lines.append(f"  - {dim_name}: {dim_data['score']:.3f} (markers: {marker_str})")

    emo_sorted = sorted(
        [(k, v) for k, v in emo.items() if k != "dominant"], key=lambda x: -x[1]
    )
    emo_str = ", ".join(f"{k}: {v:.4f}" for k, v in emo_sorted[:5])

    return f"""Please analyze the following grief reflection. The original text and the
output of our Stage 1 NLP pipeline are provided below.

ORIGINAL TEXT
{text}

STAGE 1 NLP RESULTS

Sentiment (VADER):
  compound={sent['compound']}, positive={sent['positive']}, negative={sent['negative']}

Emotion profile (NRC-derived lexicon):
  dominant: {emo['dominant']}
  scores: {emo_str}

Linguistic features (LIWC-style):
  first-person singular: {ling['first_person_singular']:.4f}
  past tense: {ling['past_tense']:.4f}, present: {ling['present_tense']:.4f}, future: {ling['future_markers']:.4f}
  death words: {ling['death_words']:.4f}, coping words: {ling['coping_words']:.4f}
  cognitive processing: {ling['cognitive_processing']:.4f}
  questions per sentence: {ling['question_ratio']:.3f}
  word count: {ling['word_count']}

PG-13-R dimensions (Prigerson et al. 2021):
  risk level: {pgd['risk_level']}
  composite: {pgd['composite_score']:.4f}
  elevated: {', '.join(pgd['elevated_dimensions']) if pgd['elevated_dimensions'] else 'none'}

  per-dimension:
{chr(10).join(pgd_lines)}

Use both the raw text and the scores above. Note signals the lexicons cannot
capture: metaphor, contradiction between stated affect and described behavior,
temporal context, and protective factors."""


def call_llm(system_prompt, user_prompt, api_key):
    try:
        from anthropic import Anthropic
    except ImportError:
        print("\n[ERROR] anthropic package required (pip install anthropic).")
        sys.exit(1)

    client = Anthropic(api_key=api_key)
    response = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=1024,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return response.content[0].text


# Full pipeline

def screen(text, api_key=None):
    print("  Stage 1: NLP feature extraction")
    stage1 = run_stage1(text)
    user_prompt = build_stage2_prompt(text, stage1)
    result = {
        "stage1": stage1,
        "stage2_prompt": user_prompt,
        "stage2_interpretation": None,
    }

    if api_key:
        print("  Stage 2: LLM interpretation")
        try:
            result["stage2_interpretation"] = call_llm(SYSTEM_PROMPT, user_prompt, api_key)
        except Exception as e:
            print(f"  Stage 2 failed: {e}")
            result["stage2_interpretation"] = f"[LLM Error: {e}]"

    return result


def format_stage1_report(stage1):
    sent = stage1["sentiment"]
    emo = stage1["emotions"]
    pgd = stage1["pgd"]

    lines = ["Stage 1 NLP report"]
    lines.append(
        f"  sentiment: compound={sent['compound']}, "
        f"pos={sent['positive']}, neg={sent['negative']}"
    )
    emo_sorted = sorted(
        [(k, v) for k, v in emo.items() if k != "dominant"], key=lambda x: -x[1]
    )
    lines.append(f"  emotions: dominant={emo['dominant']}")
    for e, v in emo_sorted[:4]:
        lines.append(f"    {e}: {v:.4f}")

    lines.append(
        f"  PGD: risk={pgd['risk_level']}, composite={pgd['composite_score']:.4f}"
    )
    lines.append(
        "  elevated: "
        + (", ".join(pgd["elevated_dimensions"]) if pgd["elevated_dimensions"] else "none")
    )

    lines.append("  dimension scores:")
    for dim_key, dim_data in pgd["dimensions"].items():
        dim_name = dim_key.replace("_", " ").title()
        markers = dim_data["primary_markers_found"] + dim_data["secondary_markers_found"]
        flag = "*" if dim_data["score"] > 0.15 else " "
        lines.append(f"    {flag} {dim_name}: {dim_data['score']:.3f}")
        if markers:
            lines.append(f"      markers: {', '.join(markers[:5])}")
    return "\n".join(lines)


# Demo and evaluation entry points

EXAMPLE_TEXTS = [
    {
        'label': 'Early/Acute Grief',
        'text': """I can't believe my mom is gone. She passed away three days ago and
I keep picking up my phone to call her. Every time I walk past her room I expect
to see her sitting there. This doesn't feel real. I feel like I'm in a nightmare
that I can't wake up from. My chest physically hurts. I can't eat, I can't sleep.
I just sit here crying. How is she gone? She was fine last week.""",
    },
    {
        'label': 'Complicated/Prolonged Grief',
        'text': """It's been two years since my husband died and I still can't function.
I've quit my job because I can't concentrate on anything. I avoid all our friends
because seeing couples makes me bitter and angry. I don't know who I am anymore
without him — he was my everything, my whole world, my reason for getting up in
the morning. Now there's no point. I feel nothing most days, just this hollow
emptiness. I keep his clothes exactly where he left them. I can't accept that
he's really gone. Part of me died with him.""",
    },
    {
        'label': 'Grief with Coping/Growth',
        'text': """My dad passed away six months ago and I miss him every day. Some days
are harder than others. I've started going to a grief support group which has
helped me realize I'm not alone in this. I've been journaling about my favorite
memories with him — like our fishing trips and his terrible dad jokes. I still
cry sometimes, especially on weekends when we used to talk on the phone. But I'm
learning to carry the grief alongside the gratitude I feel for having had him as
my father. He would want me to keep living fully.""",
    },
]


def demo_screener(api_key=None):
    mode = "NLP + LLM" if api_key else "Stage 1 only (no API key supplied)"
    print(f"\nGrief screener demo: {mode}")

    results = []
    for example in EXAMPLE_TEXTS:
        print(f"\n--- {example['label']} ---")
        print(f"Text: {example['text'][:100].strip()}...")
        result = screen(example["text"], api_key=api_key)
        print(format_stage1_report(result["stage1"]))

        if result["stage2_interpretation"]:
            print("\nStage 2 interpretation:")
            print(result["stage2_interpretation"])
        else:
            print(
                f"\n[Stage 2 prompt prepared ({len(result['stage2_prompt'])} chars). "
                f"Pass --api-key to invoke the LLM.]"
            )

        results.append({
            "label": example["label"],
            "risk_level": result["stage1"]["pgd"]["risk_level"],
            "composite": result["stage1"]["pgd"]["composite_score"],
            "elevated": len(result["stage1"]["pgd"]["elevated_dimensions"]),
            "has_llm": result["stage2_interpretation"] is not None,
        })

    print("\nDemo summary:")
    for r in results:
        tag = " + LLM" if r["has_llm"] else ""
        print(
            f"  {r['label']}: risk={r['risk_level']}, "
            f"composite={r['composite']:.3f}, elevated={r['elevated']}{tag}"
        )
    return results


# Dataset evaluation (Stage 1 only)

def evaluate_screener():
    print("\nLoading dataset for evaluation...")
    df = pd.read_csv(DATA_FILE)
    print(f"Posts: {len(df)}")

    print("Scoring every post with the Stage 1 pipeline...")
    screener_results = []
    for idx, row in df.iterrows():
        s1 = run_stage1(str(row["full_text"]))
        pgd = s1["pgd"]
        screener_results.append({
            "id": row["id"],
            "screener_composite": pgd["composite_score"],
            "screener_risk": pgd["risk_level"],
            "num_elevated": len(pgd["elevated_dimensions"]),
            **{f"screener_{k}": v["score"] for k, v in pgd["dimensions"].items()},
        })
        if (idx + 1) % 500 == 0:
            print(f"  scored {idx + 1}/{len(df)} posts")

    screener_df = pd.DataFrame(screener_results)
    eval_df = df.merge(screener_df, on="id", how="inner")

    print("\nScreener evaluation (Stage 1 NLP pipeline)")
    corr, pval = stats.spearmanr(eval_df["pgd_composite"], eval_df["screener_composite"])
    print(f"  Spearman correlation with deep-analysis PGD: rho={corr:.4f} (p={pval:.2e})")

    print("  Risk distribution:")
    risk_dist = screener_df["screener_risk"].value_counts()
    for risk, count in risk_dist.items():
        print(f"    {risk}: {count} ({count / len(screener_df) * 100:.1f}%)")

    print("  Per-dimension Spearman correlations:")
    dim_correlations = {}
    for dim in PGD_DIMENSIONS.keys():
        orig_col, screen_col = f"pgd_{dim}", f"screener_{dim}"
        if orig_col in eval_df.columns and screen_col in eval_df.columns:
            r, _ = stats.spearmanr(eval_df[orig_col], eval_df[screen_col])
            dim_correlations[dim] = r
            print(f"    {dim.replace('_', ' ').title()}: rho={r:.4f}")

    print("  Composite by loss category:")
    for cat in ["Parent Loss", "Partner Loss", "Child/Pregnancy Loss",
                "Sibling Loss", "Friend Loss"]:
        cat_data = eval_df[eval_df["loss_category"] == cat]
        if len(cat_data) > 10:
            print(f"    {cat}: {cat_data['screener_composite'].mean():.4f} (n={len(cat_data)})")

    # Figure 11: validation plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    sample = eval_df.sample(min(500, len(eval_df)), random_state=42)
    axes[0, 0].scatter(sample['pgd_composite'], sample['screener_composite'],
                       alpha=0.4, c='#3498db', edgecolors='gray', linewidth=0.3)
    z = np.polyfit(sample['pgd_composite'], sample['screener_composite'], 1)
    p_line = np.poly1d(z)
    x_range = np.linspace(sample['pgd_composite'].min(), sample['pgd_composite'].max(), 100)
    axes[0, 0].plot(x_range, p_line(x_range), 'r-', linewidth=2, alpha=0.7)
    axes[0, 0].set_title(f'Screener vs Deep Analysis PGD\n(Spearman ρ = {corr:.3f})')
    axes[0, 0].set_xlabel('Deep Analysis PGD Composite')
    axes[0, 0].set_ylabel('Screener PGD Composite')

    risk_order = ['low', 'moderate', 'elevated', 'high']
    risk_counts = screener_df['screener_risk'].value_counts().reindex(risk_order, fill_value=0)
    colors_risk = ['#2ecc71', '#f39c12', '#e67e22', '#e74c3c']
    axes[0, 1].bar(range(len(risk_counts)), risk_counts.values, color=colors_risk)
    axes[0, 1].set_xticks(range(len(risk_counts)))
    axes[0, 1].set_xticklabels(['Low', 'Moderate', 'Elevated', 'High'])
    axes[0, 1].set_title('Screener Risk Level Distribution')
    axes[0, 1].set_ylabel('Number of Posts')
    for i, v in enumerate(risk_counts.values):
        axes[0, 1].text(i, v + 10, f'{v}\n({v / len(screener_df) * 100:.1f}%)',
                        ha='center', fontsize=9)

    dim_names = [k.replace('_', ' ').title() for k in dim_correlations.keys()]
    dim_vals = list(dim_correlations.values())
    colors_dim = ['#2ecc71' if v > 0.5 else '#f39c12' if v > 0.3 else '#e74c3c'
                  for v in dim_vals]
    axes[1, 0].barh(dim_names, dim_vals, color=colors_dim)
    axes[1, 0].set_title('Per-Dimension Agreement\n(Screener vs Deep Analysis)')
    axes[1, 0].set_xlabel('Spearman Correlation')
    axes[1, 0].axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)

    loss_cats = ['Parent Loss', 'Partner Loss', 'Child/Pregnancy Loss',
                 'Sibling Loss', 'Friend Loss']
    loss_scores = eval_df[eval_df['loss_category'].isin(loss_cats)].groupby(
        'loss_category')['screener_composite'].mean().sort_values()
    axes[1, 1].barh(loss_scores.index, loss_scores.values,
                     color=sns.color_palette("deep", len(loss_scores)))
    axes[1, 1].set_title('Screener Composite by Loss Category')
    axes[1, 1].set_xlabel('Mean Screener Composite')

    plt.suptitle("Stage 1 screener evaluation", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES_DIR, "fig11_screener_evaluation.png"),
        dpi=150, bbox_inches="tight",
    )
    plt.close()
    print("Saved fig11_screener_evaluation.png")

    eval_summary = {
        "overall_correlation": round(corr, 4),
        "overall_pval": float(f"{pval:.2e}"),
        "risk_distribution": risk_dist.to_dict(),
        "dimension_correlations": {k: round(v, 4) for k, v in dim_correlations.items()},
    }
    with open(os.path.join(RESULTS_DIR, "screener_evaluation.json"), "w") as f:
        json.dump(eval_summary, f, indent=2)
    print("Saved screener_evaluation.json")
    return eval_df


# Interactive mode

def interactive_mode(api_key=None):
    mode = "NLP + LLM" if api_key else "NLP only"
    print(f"\nGrief reflection screener (interactive, {mode}).")
    print("Paste text and press Enter twice to submit. Type 'quit' to exit.\n")

    while True:
        lines = []
        while True:
            line = input()
            if line.strip().lower() == "quit":
                return
            if line == "" and lines and lines[-1] == "":
                break
            lines.append(line)

        text = "\n".join(lines).strip()
        if not text:
            continue
        if len(text.split()) < 10:
            print("\nPlease provide at least a few sentences.\n")
            continue

        result = screen(text, api_key=api_key)
        print(format_stage1_report(result["stage1"]))

        if result["stage2_interpretation"]:
            print("\nStage 2 interpretation:")
            print(result["stage2_interpretation"])
        else:
            print("\n[Pass --api-key YOUR_KEY to enable Stage 2.]")

        print("\nThis is a research prototype, not a clinical tool.")
        print("If you are in distress, contact 988 (US Suicide & Crisis Lifeline) "
              "or text HOME to 741741.\n")


def main():
    parser = argparse.ArgumentParser(
        description="Grief screening prototype (Stage 1 NLP + Stage 2 LLM)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python screener.py --demo
  python screener.py --demo --api-key sk-...
  python screener.py --interactive
  python screener.py --evaluate
""",
    )
    parser.add_argument("--demo", action="store_true",
                        help="Run the demo on three sample texts.")
    parser.add_argument("--interactive", action="store_true",
                        help="Paste text and screen interactively.")
    parser.add_argument("--evaluate", action="store_true",
                        help="Validate Stage 1 against the corpus.")
    parser.add_argument("--api-key", type=str, default=None,
                        help="Anthropic API key (or set ANTHROPIC_API_KEY).")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not any([args.demo, args.interactive, args.evaluate]):
        args.demo = True

    if args.evaluate:
        evaluate_screener()
    if args.demo:
        demo_screener(api_key=api_key)
    if args.interactive:
        interactive_mode(api_key=api_key)


if __name__ == "__main__":
    main()
