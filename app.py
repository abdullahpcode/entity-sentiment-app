import math
import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# 1. Page Config
st.set_page_config(
    page_title="SentiScope AI | Entity Sentiment Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 2. Custom UI CSS (Fixed Streamlit Container & Dark Input Overrides)
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(ellipse 70% 45% at 50% -10%, rgba(56, 189, 248, 0.14), transparent 60%),
            radial-gradient(ellipse 55% 40% at 88% 95%, rgba(139, 92, 246, 0.12), transparent 60%),
            #090d16 !important;
        color: #e2e8f0 !important;
    }

    header, footer, #MainMenu {visibility: hidden;}
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1180px !important;
    }

    /* Top Header Bar */
    .shell-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        background: rgba(15, 23, 42, 0.80);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 0.95rem 1.4rem;
        backdrop-filter: blur(16px);
        margin-bottom: 1.25rem;
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.40);
    }
    .brand-group {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .brand-mark {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        background: linear-gradient(135deg, #2563eb, #6366f1);
        color: #fff;
        box-shadow: 0 6px 18px rgba(59, 130, 246, 0.38);
    }
    .brand-name {
        font-size: 1.18rem;
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: -0.01em;
        line-height: 1.15;
    }
    .brand-tag {
        font-size: 0.76rem;
        color: #94a3b8;
        margin-top: 2px;
    }
    .header-meta {
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .pill-online {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.40);
        color: #34d399;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .pill-ver {
        background: rgba(30, 41, 59, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.20);
        color: #cbd5e1;
        padding: 5px 10px;
        border-radius: 8px;
        font-size: 0.72rem;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Style st.container(border=True) as the real outer glass card */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15, 23, 42, 0.76) !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 16px !important;
        padding: 1.25rem 1.35rem !important;
        backdrop-filter: blur(14px) !important;
        box-shadow: 0 14px 36px rgba(0, 0, 0, 0.32) !important;
        min-height: 455px !important;
    }

    .panel-head {
        display: flex;
        align-items: flex-start;
        gap: 11px;
        margin-bottom: 1.05rem;
        padding-bottom: 0.85rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.14);
    }
    .panel-icon {
        width: 34px;
        height: 34px;
        border-radius: 9px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.28);
        color: #38bdf8;
        font-size: 0.95rem;
        flex-shrink: 0;
    }
    .panel-title {
        font-size: 1.03rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        line-height: 1.25;
    }
    .panel-sub {
        font-size: 0.79rem;
        color: #94a3b8;
        margin-top: 2px;
    }

    /* FORCE DARK INPUTS & TEXTAREA (overrides Streamlit light theme) */
    .stTextInput > div > div,
    .stTextArea > div > div,
    div[data-baseweb="input"],
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"],
    div[data-baseweb="textarea"],
    div[data-baseweb="textarea"] > div {
        background-color: #0b1120 !important;
        border-color: rgba(148, 163, 184, 0.22) !important;
        border-radius: 10px !important;
        color: #f8fafc !important;
    }
    .stTextInput input,
    .stTextArea textarea {
        background-color: #0b1120 !important;
        color: #f8fafc !important;
        caret-color: #38bdf8 !important;
        font-size: 0.93rem !important;
    }
    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder {
        color: #64748b !important;
        -webkit-text-fill-color: #64748b !important;
    }
    div[data-baseweb="input"]:focus-within,
    div[data-baseweb="textarea"]:focus-within {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.16) !important;
    }
    label[data-testid="stWidgetLabel"] p {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
        font-size: 0.84rem !important;
    }

    /* Suggested Topic Chips */
    .chip-row {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 0.2rem;
        margin-bottom: 0.85rem;
        font-size: 0.76rem;
        color: #64748b;
    }
    .chip {
        background: rgba(30, 41, 59, 0.80);
        border: 1px solid rgba(148, 163, 184, 0.18);
        color: #cbd5e1;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 500;
    }

    /* Full-width Gradient Primary Button */
    div.stButton > button {
        width: 100% !important;
        background: linear-gradient(90deg, #0ea5e9 0%, #6366f1 55%, #8b5cf6 100%) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 0.96rem !important;
        padding: 0.75rem 1.2rem !important;
        border-radius: 10px !important;
        border: none !important;
        box-shadow: 0 10px 26px rgba(99, 102, 241, 0.32) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }
    div.stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 14px 30px rgba(99, 102, 241, 0.48) !important;
    }

    /* Result Summary Row */
    .result-top {
        display: flex;
        align-items: center;
        gap: 18px;
        margin: 0.6rem 0 1.2rem 0;
    }
    .ring {
        width: 96px;
        height: 96px;
        border-radius: 50%;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        border: 5px solid;
        flex-shrink: 0;
        background: rgba(9, 13, 22, 0.72);
    }
    .ring-emoji { font-size: 1.25rem; line-height: 1; }
    .ring-pct { font-size: 0.95rem; font-weight: 800; margin-top: 2px; }
    .ring-lbl { font-size: 0.66rem; color: #94a3b8; }

    .verdict-title {
        font-size: 1.5rem;
        font-weight: 800;
        letter-spacing: 0.02em;
        line-height: 1.15;
    }
    .verdict-conf {
        font-size: 0.85rem;
        color: #cbd5e1;
        margin-top: 3px;
        font-weight: 600;
    }
    .verdict-desc {
        font-size: 0.83rem;
        color: #94a3b8;
        margin-top: 5px;
        line-height: 1.45;
    }

    /* Probability Bar */
    .dist-bar {
        display: flex;
        height: 8px;
        border-radius: 999px;
        overflow: hidden;
        background: rgba(30, 41, 59, 0.9);
        gap: 2px;
        margin-bottom: 0.55rem;
    }
    .dist-legend {
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
        font-size: 0.76rem;
        margin-bottom: 1.2rem;
    }

    /* Processed Features Box */
    .features-card {
        background: rgba(9, 13, 22, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 0.95rem 1rem;
    }
    .features-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #cbd5e1;
        margin-bottom: 0.5rem;
    }
    .token-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 0.7rem;
    }
    .token {
        background: rgba(30, 41, 59, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.18);
        color: #e2e8f0;
        padding: 3px 8px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
    }
    .token-entity {
        background: rgba(56, 189, 248, 0.14);
        border-color: rgba(56, 189, 248, 0.35);
        color: #7dd3fc;
    }
    .model-foot {
        font-size: 0.72rem;
        color: #64748b;
        text-align: right;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Empty State inside card */
    .empty-state {
        border: 1px dashed rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 5.5rem 1.2rem;
        text-align: center;
        color: #64748b;
        margin-top: 0.5rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

# 3. NLTK & Preprocessing Setup
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

stop_words = set(stopwords.words("english")) - {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "cannot"
}
lemmatizer = WordNetLemmatizer()

contractions = {
    "don't": "do not", "didn't": "did not", "doesn't": "does not",
    "isn't": "is not", "can't": "can not", "won't": "will not",
    "i'm": "i am", "it's": "it is", "wasn't": "was not",
    "aren't": "are not", "couldn't": "could not", "shouldn't": "should not",
    "wouldn't": "would not", "haven't": "have not", "hasn't": "has not",
    "hadn't": "had not", "weren't": "were not", "ain't": "is not",
}
emoji_map = {
    "😡": " angry ", "😠": " angry ", "❤": " love ", "😍": " love ",
    "😂": " laugh ", "😢": " sad ", "😭": " sad ", "👍": " good ",
    "👎": " bad ", "🔥": " fire ", "💔": " heartbroken ", "🙏": " pray ",
}


def clean_text(text: str) -> str:
    text = str(text).lower()
    for k, v in contractions.items():
        text = text.replace(k, v)
    for e, w in emoji_map.items():
        text = text.replace(e, w)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = [
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in stop_words and len(w) > 1
    ]
    return " ".join(words)


@st.cache_resource
def load_models():
    return joblib.load("model.pkl"), joblib.load("tfidf.pkl")


try:
    model, tfidf = load_models()
except Exception as e:
    st.error(f"Failed to load model files: {e}")
    st.stop()


def get_class_scores(vec, pred_label: str) -> dict[str, float]:
    classes = ["Positive", "Neutral", "Negative", "Irrelevant"]
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vec)[0]
        raw = {c: 0.0 for c in classes}
        for cls_name, p in zip(model.classes_, probs):
            raw[str(cls_name)] = float(p) * 100.0
        return raw
    if hasattr(model, "decision_function"):
        scores = model.decision_function(vec)[0]
        if hasattr(scores, "__len__") and len(scores) == len(model.classes_):
            exps = {str(c): math.exp(float(s)) for c, s in zip(model.classes_, scores)}
            total = sum(exps.values()) or 1.0
            raw = {c: 0.0 for c in classes}
            for k, v in exps.items():
                raw[k] = (v / total) * 100.0
            return raw
    fallback = {c: 2.0 for c in classes}
    fallback[pred_label] = 94.0
    return fallback


# 4. Top Header Bar
st.markdown(
    """
<div class="shell-header">
    <div class="brand-group">
        <div class="brand-mark">⚡</div>
        <div>
            <div class="brand-name">SentiScope AI</div>
            <div class="brand-tag">Entity Sentiment Analytics · Linear SVM + TF-IDF</div>
        </div>
    </div>
    <div class="header-meta">
        <span class="pill-online">● MODEL ONLINE</span>
        <span class="pill-ver">SVM v1.2</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# 5. Two-Column Glass Card Workspace
left, right = st.columns([1.02, 0.98], gap="large")

with left:
    with st.container(border=True):
        st.markdown(
            """
<div class="panel-head">
    <div class="panel-icon">🔍</div>
    <div>
        <div class="panel-title">Analyze Comment</div>
        <div class="panel-sub">Input an entity and comment to detect targeted sentiment</div>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

        entity = st.text_input(
            "Target Entity (Brand / Game / Company)",
            placeholder="e.g., Borderlands, Amazon, Microsoft, Cyberpunk",
        )
        comment = st.text_area(
            "Social Media Comment",
            placeholder="Enter or paste the comment here...",
            height=155,
            max_chars=1000,
        )

        st.markdown(
            """
<div class="chip-row">
    <span>Suggested:</span>
    <span class="chip">Gaming</span>
    <span class="chip">Tech</span>
    <span class="chip">E-commerce</span>
    <span class="chip">Brand</span>
</div>
""",
            unsafe_allow_html=True,
        )

        predict_btn = st.button("✨ Run Sentiment Analysis", use_container_width=True)

with right:
    with st.container(border=True):
        st.markdown(
            """
<div class="panel-head">
    <div class="panel-icon">📊</div>
    <div>
        <div class="panel-title">Sentiment Analysis Results</div>
        <div class="panel-sub">Machine learning prediction & feature breakdown</div>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

        if predict_btn:
            if not entity.strip() or not comment.strip():
                st.warning("Please enter both a Target Entity and a Comment.")
            else:
                cleaned = clean_text(comment)
                combined = f"{entity.strip()} {cleaned}".strip()
                vec = tfidf.transform([combined])
                pred = str(model.predict(vec)[0])
                scores = get_class_scores(vec, pred)

                meta = {
                    "Positive": ("#10b981", "😊", "Favorable sentiment toward the entity. Expresses praise and positive reception."),
                    "Negative": ("#ef4444", "😡", "Unfavorable sentiment toward the entity. Expresses criticism or dissatisfaction."),
                    "Neutral": ("#f59e0b", "😐", "Objective statement without strong emotional polarity toward the entity."),
                    "Irrelevant": ("#94a3b8", "⚪", "The comment is not meaningfully related to the target entity."),
                }
                accent, emoji_icon, desc = meta.get(
                    pred, ("#38bdf8", "⚡", "Entity sentiment classification complete.")
                )
                conf = scores.get(pred, 0.0)

                tokens_html = [f'<span class="token token-entity">[entity: {entity.strip()}]</span>']
                for tok in cleaned.split()[:12]:
                    tokens_html.append(f'<span class="token">{tok}</span>')

                pos_p = scores.get("Positive", 0.0)
                neu_p = scores.get("Neutral", 0.0)
                neg_p = scores.get("Negative", 0.0)
                irr_p = scores.get("Irrelevant", 0.0)

                st.markdown(
                    f"""
<div class="result-top">
    <div class="ring" style="border-color: {accent}; box-shadow: 0 0 24px {accent}44;">
        <span class="ring-emoji">{emoji_icon}</span>
        <span class="ring-pct" style="color: {accent};">{conf:.1f}%</span>
        <span class="ring-lbl">{pred}</span>
    </div>
    <div>
        <div class="verdict-title" style="color: {accent};">{pred.upper()}</div>
        <div class="verdict-conf">Confidence: {conf:.1f}%</div>
        <div class="verdict-desc">{desc}</div>
    </div>
</div>

<div class="dist-bar">
    <div style="width:{pos_p:.1f}%; background:#10b981;"></div>
    <div style="width:{neu_p:.1f}%; background:#f59e0b;"></div>
    <div style="width:{neg_p:.1f}%; background:#ef4444;"></div>
    <div style="width:{irr_p:.1f}%; background:#64748b;"></div>
</div>
<div class="dist-legend">
    <span style="color:#34d399;">Positive {pos_p:.1f}%</span>
    <span style="color:#fbbf24;">Neutral {neu_p:.1f}%</span>
    <span style="color:#f87171;">Negative {neg_p:.1f}%</span>
    <span style="color:#94a3b8;">Irrelevant {irr_p:.1f}%</span>
</div>

<div class="features-card">
    <div class="features-label">Processed Token Breakdown</div>
    <div class="token-wrap">{''.join(tokens_html)}</div>
    <div class="model-foot">Model: Linear SVM · TF-IDF Vectorizer</div>
</div>
""",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                """
<div class="empty-state">
    <div style="font-size: 2rem; margin-bottom: 8px;">✨</div>
    <div style="font-weight: 600; color: #cbd5e1; font-size: 0.96rem;">Awaiting Input</div>
    <div style="font-size: 0.82rem; margin-top: 4px;">
        Enter an entity and comment on the left, then click <b>Run Sentiment Analysis</b>.
    </div>
</div>
""",
                unsafe_allow_html=True,
            )