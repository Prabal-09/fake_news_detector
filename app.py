import streamlit as st
import streamlit.components.v1 as components
import pickle
import re
import base64
import os
import json

# ─────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="The Truth Press",
    page_icon="🗞️",
    layout="centered"
)

# Hide Streamlit chrome completely
st.markdown("""
<style>
#MainMenu, footer, header, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stHeader"] {
    display: none !important;
}
section.main > div {
    padding: 0 !important;
}
.stApp {
    background: #F5F0E8 !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  LOAD MODEL
# ─────────────────────────────────────────
@st.cache_resource
def load_model():
    vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))
    model      = pickle.load(open("model/model.pkl",      "rb"))
    return vectorizer, model

vectorizer, model = load_model()

# ─────────────────────────────────────────
#  TEXT CLEANING
# ─────────────────────────────────────────
def clean_text(text):
    text = re.sub("[^a-zA-Z]", " ", str(text))
    return text.lower()

# ─────────────────────────────────────────
#  ENCODE IMAGES TO BASE64
# ─────────────────────────────────────────
def b64(path, mime="image/jpeg"):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f"data:{mime};base64,{data}"

fake_bg = b64("assets/fake_news_bg.jpg",  "image/jpeg")
real_bg = b64("assets/real_news_bg.webp", "image/webp")

# ─────────────────────────────────────────
#  STATE
# ─────────────────────────────────────────
if "result" not in st.session_state:
    st.session_state.result = None   # None | dict

# ─────────────────────────────────────────
#  RUN PREDICTION when form submitted
# ─────────────────────────────────────────
query_params = st.query_params
submitted_text = query_params.get("analyze", "")

if submitted_text and submitted_text.strip():
    cleaned    = clean_text(submitted_text)
    vec        = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    confidence = float(model.predict_proba(vec).max())
    st.session_state.result = {
        "is_real":    bool(prediction == 1),
        "confidence": confidence,
        "text":       submitted_text[:120] + ("…" if len(submitted_text) > 120 else ""),
    }
    # Clear query param after processing
    st.query_params.clear()

result_json = json.dumps(st.session_state.result) if st.session_state.result else "null"

# ─────────────────────────────────────────
#  FULL UI  (rendered inside components.html
#  so Google Fonts load properly on localhost)
# ─────────────────────────────────────────
HTML = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=UnifrakturMaguntia&family=Playfair+Display:ital,wght@0,400;0,700;0,900;1,400&family=Bebas+Neue&family=Source+Serif+4:ital,wght@0,300;0,400;0,600;1,400&display=swap" rel="stylesheet"/>
<style>
*{{ box-sizing:border-box; margin:0; padding:0; }}

body {{
    background: #F5F0E8;
    background-image: repeating-linear-gradient(
        0deg, transparent, transparent 27px, rgba(160,140,100,.12) 28px
    );
    font-family: 'Source Serif 4', Georgia, serif;
    color: #1A1208;
    padding: 1.5rem 1.4rem 2rem;
    min-height: 100vh;
}}

/* ── MASTHEAD ── */
.masthead {{
    border-top: 5px double #1A1208;
    border-bottom: 5px double #1A1208;
    text-align: center;
    padding: .5rem 0 .4rem;
    margin-bottom: .1rem;
}}
.mast-kicker {{
    font-family: 'Source Serif 4', serif;
    font-size: 10px;
    letter-spacing: 5px;
    color: #8B7355;
    text-transform: uppercase;
    margin-bottom: .25rem;
}}
.mast-logo {{
    font-family: 'UnifrakturMaguntia', cursive;
    font-size: clamp(2.6rem, 9vw, 4.8rem);
    color: #1A1208;
    line-height: 1;
    letter-spacing: 2px;
}}
.mast-tagline {{
    font-family: 'Playfair Display', serif;
    font-style: italic;
    font-size: 12.5px;
    color: #7A6545;
    margin-top: .3rem;
    letter-spacing: .5px;
}}
.dateline {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1.5px solid #1A1208;
    padding: .3rem .05rem;
    margin-bottom: 1.4rem;
}}
.dateline span {{
    font-family: 'Source Serif 4', serif;
    font-size: 11px;
    color: #7A6545;
}}
.dateline .right {{
    font-family: 'Bebas Neue', sans-serif;
    letter-spacing: 3px;
    font-size: 11px;
}}

/* ── TABS ── */
.tabs {{ display:flex; border-bottom: 1px solid #C4B89A; margin-bottom:1.3rem; gap:0; }}
.tab {{
    font-family: 'Bebas Neue', sans-serif;
    letter-spacing: 2.5px;
    font-size: 13.5px;
    color: #8B7355;
    padding: .5rem 1.3rem;
    cursor: pointer;
    border-bottom: 3px solid transparent;
    transition: color .15s, border-color .15s;
    user-select: none;
}}
.tab.active {{ color: #1A1208; border-bottom: 3px solid #1A1208; }}
.panel {{ display:none; }}
.panel.active {{ display:block; }}

/* ── LEDE ── */
.lede {{
    font-size: 14.5px;
    line-height: 1.75;
    color: #3D2B0E;
    border-left: 3px solid #8B7355;
    padding-left: 1rem;
    margin-bottom: 1.1rem;
    font-style: italic;
}}

/* ── TEXTAREA ── */
.field-label {{
    font-family: 'Bebas Neue', sans-serif;
    letter-spacing: 2.5px;
    font-size: 13px;
    color: #3D2B0E;
    margin-bottom: .4rem;
}}
textarea {{
    width: 100%;
    min-height: 160px;
    font-family: 'Source Serif 4', serif;
    font-size: 14.5px;
    background: #FDFAF4;
    border: 1.5px solid #8B7355;
    border-radius: 2px;
    color: #1A1208;
    padding: .8rem 1rem;
    line-height: 1.7;
    resize: vertical;
    outline: none;
    transition: border-color .2s;
}}
textarea:focus {{ border-color: #3D2B0E; }}
textarea::placeholder {{ color: #9A8A6A; font-style: italic; }}

/* ── BUTTON ── */
.btn {{
    display: block;
    width: 100%;
    margin-top: .8rem;
    font-family: 'Bebas Neue', sans-serif;
    letter-spacing: 4px;
    font-size: 17px;
    background: #1A1208;
    color: #F5F0E8;
    border: none;
    border-radius: 1px;
    padding: .75rem 2rem;
    cursor: pointer;
    transition: background .2s, letter-spacing .2s;
}}
.btn:hover {{ background: #3D2B0E; letter-spacing: 6px; }}

/* ── SPINNER ── */
.spinner {{
    display: none;
    text-align: center;
    padding: 1.2rem 0;
    font-family: 'Bebas Neue', sans-serif;
    letter-spacing: 3px;
    font-size: 14px;
    color: #8B7355;
}}
.spinner.show {{ display:block; }}
@keyframes blink {{ 0%,100%{{opacity:1}} 50%{{opacity:.3}} }}
.spinner span {{ animation: blink 1.2s infinite; }}

/* ── VERDICT ── */
.verdict-wrap {{
    border: 3px double #1A1208;
    margin: 1.4rem 0 1rem;
    position: relative;
    overflow: hidden;
    min-height: 130px;
}}
.verdict-bg {{
    position: absolute; inset: 0;
    background-size: cover;
    background-position: center;
    z-index: 0;
}}
.verdict-overlay {{
    position: absolute; inset: 0;
    z-index: 1;
}}
.verdict-inner {{
    position: relative; z-index: 2;
    display: flex;
    align-items: center;
    gap: 1.8rem;
    padding: 1.6rem 2rem;
}}
.stamp {{
    flex-shrink: 0;
    border: 4px solid;
    padding: .5rem 1rem;
    transform: rotate(-8deg);
    text-align: center;
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.55rem;
    letter-spacing: 4px;
    line-height: 1;
}}
.verdict-headline {{
    font-family: 'Playfair Display', serif;
    font-weight: 900;
    font-size: clamp(1.3rem, 4vw, 1.9rem);
    line-height: 1.1;
    margin-bottom: .35rem;
}}
.verdict-sub {{
    font-style: italic;
    font-size: 13.5px;
    color: #3D2B0E;
    margin-bottom: .9rem;
}}
.conf-label {{
    font-family: 'Bebas Neue', sans-serif;
    letter-spacing: 2px;
    font-size: 11.5px;
    color: #6B5A3E;
    margin-bottom: 4px;
}}
.conf-track {{
    height: 7px;
    background: rgba(0,0,0,.13);
    border-radius: 0;
}}
.conf-fill {{
    height: 100%;
    border-radius: 0;
    transition: width .7s cubic-bezier(.4,0,.2,1);
}}

/* ── METRICS ── */
.metrics {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-bottom: 1.2rem;
}}
.metric {{
    background: #1A1208;
    border-radius: 2px;
    padding: .9rem 1.2rem;
}}
.metric-label {{
    font-family: 'Bebas Neue', sans-serif;
    letter-spacing: 2px;
    font-size: 11.5px;
    color: #9A8A6A;
    margin-bottom: 4px;
}}
.metric-value {{
    font-family: 'Playfair Display', serif;
    font-weight: 900;
    font-size: 1.75rem;
    color: #F5F0E8;
}}

/* ── DISCLAIMER ── */
.disclaimer {{
    border-top: 1px solid #C4B89A;
    padding-top: .9rem;
    font-size: 12px;
    color: #9A8A6A;
    font-style: italic;
    text-align: center;
    line-height: 1.6;
    margin-top: 1.5rem;
}}

/* ── ABOUT PANEL ── */
.about-cols {{
    column-count: 2;
    column-gap: 2rem;
    column-rule: 1px solid #C4B89A;
    font-size: 14.5px;
    line-height: 1.8;
    color: #2A1F0E;
}}
.about-h2 {{
    font-family: 'Playfair Display', serif;
    font-size: 1.3rem;
    font-weight: 900;
    color: #1A1208;
    column-span: all;
    border-bottom: 3px double #1A1208;
    padding-bottom: .4rem;
    margin-bottom: 1rem;
}}
.about-h3 {{
    font-family: 'Bebas Neue', sans-serif;
    letter-spacing: 3px;
    font-size: 13px;
    color: #6B5A3E;
    margin: 1.1rem 0 .3rem;
    break-after: avoid;
}}
.about-cols p {{ margin-bottom: .5rem; }}

/* ── FOOTER ── */
.footer {{
    border-top: 3px double #1A1208;
    margin-top: 2.2rem;
    padding-top: .7rem;
    text-align: center;
}}
.footer-brand {{
    font-family: 'UnifrakturMaguntia', cursive;
    font-size: 1.05rem;
    color: #7A6545;
}}
.footer-sub {{
    font-size: 11px;
    color: #9A8A6A;
    font-style: italic;
    margin-top: .15rem;
}}

/* ── UTILS ── */
.hidden {{ display:none !important; }}
</style>
</head>
<body>

<!-- ════════════════ MASTHEAD ════════════════ -->
<div class="masthead">
  <div class="mast-kicker">Est. 2025 &nbsp;·&nbsp; AI-Powered &nbsp;·&nbsp; Truth Edition</div>
  <div class="mast-logo">The Truth Press</div>
  <div class="mast-tagline">"All the News That's Fit to Verify"</div>
</div>
<div class="dateline">
  <span>Fake News Detector for Students</span>
  <span class="right">NLP · TF-IDF · Logistic Regression</span>
</div>

<!-- ════════════════ TABS ════════════════ -->
<div class="tabs">
  <div class="tab active" onclick="showTab(0)">🔍 &nbsp;ANALYSIS DESK</div>
  <div class="tab"        onclick="showTab(1)">ℹ️ &nbsp;ABOUT THE PRESS</div>
</div>

<!-- ════════════════ PANEL 0 – ANALYSIS ════════════════ -->
<div class="panel active" id="panel-0">

  <p class="lede">Submit any news article to our editorial AI for instant
  verification. Paste the full text below — our system will cross-examine it
  for signs of misinformation and return a verdict.</p>

  <div class="field-label">Article Text</div>
  <textarea id="newsText" placeholder="Paste the full news article or headline here for analysis…"></textarea>

  <button class="btn" onclick="submitAnalysis()">⚡ &nbsp;Submit for Verification</button>

  <div class="spinner" id="spinner"><span>Consulting the editorial board…</span></div>

  <!-- VERDICT (hidden until result) -->
  <div id="verdictSection" class="hidden">
    <div class="verdict-wrap" id="verdictWrap">
      <div class="verdict-bg"     id="verdictBg"></div>
      <div class="verdict-overlay" id="verdictOverlay"></div>
      <div class="verdict-inner">
        <div class="stamp" id="stamp"></div>
        <div style="flex:1">
          <div class="verdict-headline" id="vHeadline"></div>
          <div class="verdict-sub"      id="vSub"></div>
          <div class="conf-label"       id="vConfLabel"></div>
          <div class="conf-track">
            <div class="conf-fill" id="vConfFill" style="width:0%"></div>
          </div>
        </div>
      </div>
    </div>

    <div class="metrics">
      <div class="metric">
        <div class="metric-label">Confidence Score</div>
        <div class="metric-value" id="mConf"></div>
      </div>
      <div class="metric">
        <div class="metric-label">Verdict</div>
        <div class="metric-value" id="mVerdict"></div>
      </div>
    </div>
  </div><!-- /verdictSection -->

  <div class="disclaimer">
    This tool is for educational purposes. Always cross-verify news with
    multiple trusted sources.<br>Critical thinking is irreplaceable.
  </div>
</div>

<!-- ════════════════ PANEL 1 – ABOUT ════════════════ -->
<div class="panel" id="panel-1">
  <div class="about-cols">
    <div class="about-h2">About This Project</div>
    <p><strong>Fake News Detector for Students</strong> is an AIML academic
    project that applies <em>Natural Language Processing</em> and
    <em>Machine Learning</em> to the growing challenge of online
    misinformation.</p>
    <p>Using TF-IDF vectorisation and a trained Logistic Regression
    classifier, the system analyses the linguistic patterns of news text to
    determine whether it is likely real or fabricated.</p>
    <p>The project was built for mini and major project submissions,
    hackathons, and media-literacy awareness campaigns.</p>
    <div class="about-h3">Technologies Used</div>
    <p>Python &nbsp;·&nbsp; Streamlit &nbsp;·&nbsp; Scikit-learn<br>
    TF-IDF Vectorisation &nbsp;·&nbsp; Logistic Regression<br>
    Regex Text Preprocessing</p>
    <div class="about-h3">Academic Use</div>
    <p>Mini / Major Project &nbsp;·&nbsp; Hackathons<br>
    Media Literacy Awareness</p>
  </div>
</div>

<!-- ════════════════ FOOTER ════════════════ -->
<div class="footer">
  <div class="footer-brand">The Truth Press</div>
  <div class="footer-sub">Developed as an AIML Intern, GECV</div>
</div>

<!-- ════════════════ SCRIPT ════════════════ -->
<script>
// Pre-baked assets from Python
const FAKE_BG = {json.dumps(fake_bg)};
const REAL_BG = {json.dumps(real_bg)};

// Pre-baked result (null or dict) injected by Python
const PRELOAD_RESULT = {result_json};

// ── Tab switching ──
function showTab(n) {{
    document.querySelectorAll('.tab').forEach((t, i) => t.classList.toggle('active', i === n));
    document.querySelectorAll('.panel').forEach((p, i) => p.classList.toggle('active', i === n));
}}

// ── Render verdict from a result dict ──
function renderVerdict(r) {{
    const isReal = r.is_real;
    const conf   = r.confidence;
    const pct    = Math.round(conf * 100);

    const bg      = document.getElementById('verdictBg');
    const overlay = document.getElementById('verdictOverlay');
    const stamp   = document.getElementById('stamp');
    const vH      = document.getElementById('vHeadline');
    const vS      = document.getElementById('vSub');
    const vCL     = document.getElementById('vConfLabel');
    const vCF     = document.getElementById('vConfFill');
    const mConf   = document.getElementById('mConf');
    const mVerd   = document.getElementById('mVerdict');

    if (isReal) {{
        bg.style.backgroundImage      = REAL_BG ? `url(${{REAL_BG}})` : '';
        overlay.style.background      = 'rgba(232,255,240,0.84)';
        stamp.style.borderColor       = '#1B6B3A';
        stamp.style.color             = '#1B6B3A';
        stamp.style.background        = 'rgba(27,107,58,0.12)';
        stamp.textContent             = 'CONFIRMED';
        vH.textContent                = 'VERIFIED REAL';
        vH.style.color                = '#0D3B20';
        vS.textContent                = 'Our editorial AI found no signs of misinformation.';
        vCF.style.background          = '#1B6B3A';
        mVerd.textContent             = 'REAL ✓';
        mVerd.style.color             = '#81C784';
    }} else {{
        bg.style.backgroundImage      = FAKE_BG ? `url(${{FAKE_BG}})` : '';
        overlay.style.background      = 'rgba(255,242,238,0.86)';
        stamp.style.borderColor       = '#8B1A1A';
        stamp.style.color             = '#8B1A1A';
        stamp.style.background        = 'rgba(139,26,26,0.11)';
        stamp.textContent             = 'DEBUNKED';
        vH.textContent                = 'FAKE NEWS DETECTED';
        vH.style.color                = '#3D0000';
        vS.textContent                = 'Warning: This content shows signs of misinformation.';
        vCF.style.background          = '#8B1A1A';
        mVerd.textContent             = 'FAKE ✗';
        mVerd.style.color             = '#E57373';
    }}

    vCL.textContent = `CONFIDENCE: ${{pct}}%`;
    mConf.textContent = `${{pct}}%`;

    document.getElementById('verdictSection').classList.remove('hidden');
    // Animate bar after paint
    requestAnimationFrame(() => {{
        requestAnimationFrame(() => {{ vCF.style.width = pct + '%'; }});
    }});
}}

// ── Submit via Streamlit query-param bridge ──
function submitAnalysis() {{
    const text = document.getElementById('newsText').value.trim();
    if (!text) {{ alert('Please paste a news article first.'); return; }}

    // Show spinner, hide old verdict
    document.getElementById('spinner').classList.add('show');
    document.getElementById('verdictSection').classList.add('hidden');

    // Send to parent Streamlit via postMessage (st.query_params bridge)
    window.parent.postMessage(
        {{type: 'streamlit:setComponentValue', value: text}},
        '*'
    );
}}

// ── Listen for result injected by Streamlit re-render ──
if (PRELOAD_RESULT) {{
    renderVerdict(PRELOAD_RESULT);
}}

// ── Receive value from Streamlit (component bridge) ──
window.addEventListener('message', function(e) {{
    if (e.data && e.data.type === 'streamlit:render') {{
        document.getElementById('spinner').classList.remove('show');
    }}
}});
</script>
</body>
</html>
"""

# ─────────────────────────────────────────
#  RENDER THE COMPONENT
# ─────────────────────────────────────────
result = components.html(HTML, height=1000, scrolling=True)

# ─────────────────────────────────────────
#  HANDLE COMPONENT VALUE (text submitted)
# ─────────────────────────────────────────
# Streamlit components.html can't directly call Python.
# We use a hidden st.text_input + form as the actual
# submission bridge, rendered invisibly below the component.
# ─────────────────────────────────────────
with st.form("_analysis_form", clear_on_submit=True):
    hidden_input = st.text_area(
        "hidden",
        label_visibility="collapsed",
        placeholder="Paste article here and click Analyze (or use the UI above)",
        height=68,
        key="bridge_input"
    )
    submitted = st.form_submit_button("Analyze ▶", use_container_width=True)

if submitted and hidden_input.strip():
    cleaned    = clean_text(hidden_input)
    vec        = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    confidence = float(model.predict_proba(vec).max())
    st.session_state.result = {
        "is_real":    bool(prediction == 1),
        "confidence": confidence,
    }
    st.rerun()