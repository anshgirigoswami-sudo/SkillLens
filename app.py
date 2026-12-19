"""Streamlit app for comparing PDF resumes with a job description."""
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from ner_core import (load_model, pdf_to_text, extract_entities, group_entities,
                      skills_from_entities, skills_from_labeled_text,
                      skills_from_text_matches, rank_resumes, get_embedder,
                      redact, split_skills)

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="SkillLens | Resume matching", page_icon="S", layout="wide")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def _model():
    return load_model(
        str(APP_DIR / "ner_model.pt"),
        str(APP_DIR / "vocab.pkl"),
        DEVICE,
    )


@st.cache_resource
def _embedder():
    return get_embedder()


st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --ink: #f4f4ff;
        --muted: #9da2c1;
        --paper: #08091b;
        --white: #f8f8ff;
        --line: rgba(167, 174, 255, .18);
        --lime: #48d8ff;
        --terra: #b28aff;
    }

    .stApp, [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 82% 17%, rgba(32, 73, 173, .22), transparent 34rem),
            radial-gradient(ellipse at 8% 52%, rgba(83, 37, 166, .16), transparent 34rem),
            var(--paper);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMain"] .block-container {
        max-width: 1320px;
        padding: 1.4rem 2.5rem 4rem;
    }
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stSidebar"] {
        background: rgba(12, 14, 38, .96);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 2rem; }
    [data-testid="stSidebar"] h2 {
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: 1.55rem;
        letter-spacing: -.04em;
        color: var(--ink);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--muted);
        font-size: .84rem;
        line-height: 1.55;
    }
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div {
        background: linear-gradient(90deg, #8049ff, var(--lime));
    }
    .topline {
        display: flex;
        align-items: center;
        justify-content: flex-start;
        gap: 1rem;
        padding: .35rem 0 1rem;
        border-bottom: 1px solid var(--line);
        color: var(--muted);
        font-size: .7rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .brand {
        display: inline-flex;
        align-items: center;
        gap: .55rem;
        color: var(--white);
        font-size: .82rem;
        letter-spacing: .12em;
    }
    .brand-mark {
        display: inline-grid;
        place-items: center;
        width: 1.65rem;
        height: 1.65rem;
        border-radius: 8px;
        background: linear-gradient(135deg, #8b4dff, #28c6f6);
        color: white;
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: .85rem;
        font-weight: 800;
        letter-spacing: 0;
    }
    .top-nav {
        display: flex;
        align-items: center;
        gap: clamp(1rem, 3vw, 2.4rem);
        margin-left: auto;
    }
    .top-nav a {
        color: #c4c6df;
        font-size: .76rem;
        font-weight: 550;
        letter-spacing: 0;
        text-decoration: none;
        transition: color .18s ease;
    }
    .top-nav a:hover { color: var(--lime); }
    .top-status {
        margin-left: auto;
        color: #b9bedb;
        font-size: .68rem;
        letter-spacing: .1em;
        text-transform: uppercase;
    }
    .hero {
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: clamp(1.5rem, 5vw, 4rem);
        min-height: 390px;
        margin: 1.7rem 0 3rem;
        padding: clamp(1.8rem, 5vw, 4.4rem);
        border: 1px solid rgba(164, 151, 255, .22);
        border-radius: 24px;
        background: linear-gradient(115deg, rgba(24, 21, 67, .98), rgba(15, 25, 62, .94) 64%, rgba(13, 46, 86, .94));
        color: var(--white);
        isolation: isolate;
        animation: arrive .55s ease-out both;
        box-shadow: 0 30px 90px rgba(0, 0, 0, .28);
    }
    .hero::after {
        position: absolute;
        z-index: -1;
        top: -180px;
        right: 17%;
        width: 470px;
        height: 470px;
        border: 1px solid rgba(91, 211, 255, .18);
        border-radius: 50%;
        box-shadow: 0 0 0 42px rgba(91, 131, 255, .045),
                    0 0 0 92px rgba(160, 91, 255, .035);
        content: "";
    }
    .hero-copy { position: relative; z-index: 1; max-width: 660px; }
    .hero-kicker, .section-kicker {
        margin: 0 0 .85rem;
        color: var(--lime);
        font-size: .68rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
    }
    .hero h1 {
        max-width: 700px;
        margin: 0;
        color: var(--white);
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: clamp(2.7rem, 6.2vw, 5rem);
        font-weight: 750;
        letter-spacing: -.075em;
        line-height: .99;
    }
    .hero h1 em {
        background: linear-gradient(95deg, #d4a0ff 4%, #75d9ff 72%);
        background-clip: text;
        color: transparent;
        font-style: normal;
        font-weight: 750;
    }
    .hero-description {
        max-width: 470px;
        margin: 1.25rem 0 0;
        color: #c6c9e2;
        font-size: .95rem;
        line-height: 1.65;
    }
    .hero-visual {
        position: relative;
        flex: 0 0 280px;
        min-height: 280px;
        display: grid;
        place-items: center;
        border: 1px solid rgba(185, 190, 255, .2);
        border-radius: 22px;
        background: linear-gradient(145deg, rgba(48, 34, 113, .74), rgba(17, 47, 92, .68));
        box-shadow: inset 0 1px rgba(255, 255, 255, .08), 0 24px 55px rgba(0, 0, 0, .24);
    }
    .hero-visual::before, .hero-visual::after {
        position: absolute;
        border: 1px solid rgba(145, 159, 255, .2);
        border-radius: 50%;
        content: "";
    }
    .hero-visual::before { width: 190px; height: 190px; }
    .hero-visual::after { width: 230px; height: 230px; border-style: dashed; opacity: .7; }
    .visual-orb {
        position: relative;
        z-index: 1;
        display: grid;
        place-items: center;
        width: 132px;
        height: 132px;
        border: 1px solid rgba(255, 255, 255, .35);
        border-radius: 42% 58% 65% 35% / 42% 40% 60% 58%;
        background:
            radial-gradient(circle at 34% 28%, rgba(255,255,255,.95), transparent 8%),
            radial-gradient(circle at 35% 33%, #bf91ff, transparent 29%),
            radial-gradient(circle at 72% 68%, #3dd7ff, transparent 35%),
            linear-gradient(145deg, #663be2, #152d73 72%);
        box-shadow: 0 0 55px rgba(100, 91, 255, .55), inset -16px -18px 34px rgba(4, 10, 37, .6);
        color: white;
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -.08em;
        animation: float 6s ease-in-out infinite;
    }
    .visual-tag {
        position: absolute;
        z-index: 2;
        padding: .52rem .7rem;
        border: 1px solid rgba(182, 191, 255, .24);
        border-radius: 999px;
        background: rgba(13, 16, 44, .78);
        color: #e3e5ff;
        font-size: .65rem;
        letter-spacing: .03em;
        box-shadow: 0 8px 24px rgba(0, 0, 0, .2);
    }
    .visual-tag-one { top: 24%; left: -9%; }
    .visual-tag-two { top: 34%; right: -9%; }
    .visual-tag-three { right: 4%; bottom: 18%; }
    .visual-label {
        position: absolute;
        right: 1.1rem;
        bottom: 1.05rem;
        left: 1.1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: .5rem;
        color: #c6c9e2;
        font-size: .7rem;
    }
    .visual-label strong {
        color: white;
        font-size: .66rem;
        letter-spacing: .1em;
        text-transform: uppercase;
    }
    .section-heading {
        display: flex;
        align-items: baseline;
        gap: .8rem;
        margin: .25rem 0 1rem;
        color: var(--white);
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: clamp(1.7rem, 3vw, 2.25rem);
        font-weight: 700;
        letter-spacing: -.055em;
    }
    .section-heading span {
        color: var(--terra);
        font-family: Arial, sans-serif;
        font-size: .68rem;
        font-weight: 700;
        letter-spacing: .12em;
    }
    .section-note {
        margin: -.35rem 0 1.35rem;
        color: var(--muted);
        font-size: .88rem;
        line-height: 1.55;
    }
    [data-testid="stFileUploader"] section {
        min-height: 210px;
        border: 1px dashed rgba(131, 154, 255, .55);
        border-radius: 16px;
        background: rgba(19, 22, 52, .78);
        transition: border-color .18s ease, background-color .18s ease;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: var(--lime);
        background: rgba(25, 30, 70, .92);
    }
    [data-testid="stFileUploader"] button,
    [data-testid="stFormSubmitButton"] button,
    div.stButton > button {
        min-height: 2.75rem;
        border: 1px solid rgba(126, 124, 255, .6);
        border-radius: 10px;
        background: linear-gradient(105deg, #763bea, #248fe2);
        color: white;
        font-weight: 650;
        transition: transform .18s ease, background-color .18s ease, color .18s ease;
    }
    [data-testid="stFormSubmitButton"] button:hover,
    div.stButton > button:hover {
        transform: translateY(-1px);
        border-color: #83e7ff;
        background: linear-gradient(105deg, #8750ff, #21b7ec);
        color: white;
    }
    [data-testid="stTextArea"] textarea,
    [data-testid="stTextInput"] input {
        border: 1px solid rgba(167, 174, 255, .24);
        border-radius: 10px;
        background: rgba(16, 18, 45, .92);
        color: var(--white);
    }
    [data-testid="stTextArea"] textarea:focus,
    [data-testid="stTextInput"] input:focus {
        border-color: var(--lime);
        box-shadow: 0 0 0 2px rgba(72, 216, 255, .2);
    }
    [data-testid="stTextArea"] label,
    [data-testid="stTextInput"] label,
    [data-testid="stFileUploader"] label {
        color: #e6e8ff;
        font-weight: 650;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        background: rgba(17, 20, 50, .86);
    }
    [data-testid="stExpander"] {
        margin: .45rem 0;
        border: 1px solid var(--line);
        border-radius: 12px;
        background: rgba(17, 20, 50, .86);
    }
    [data-testid="stExpander"] summary { font-weight: 650; }
    [data-testid="stMetric"] {
        padding: 1rem 1.1rem;
        border: 1px solid var(--line);
        border-top: 2px solid #6f7dff;
        border-radius: 12px;
        background: linear-gradient(140deg, rgba(27, 30, 73, .9), rgba(15, 19, 47, .9));
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] {
        color: var(--white);
        font-family: "Segoe UI", Arial, sans-serif;
    }
    .privacy-note {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid var(--line);
        color: var(--muted);
        font-size: .76rem;
        line-height: 1.55;
    }
    .privacy-note strong { color: #e8e8ff; }
    .footer {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        margin-top: 3.5rem;
        padding-top: 1rem;
        border-top: 1px solid var(--line);
        color: var(--muted);
        font-size: .68rem;
        letter-spacing: .09em;
        text-transform: uppercase;
    }
    [data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"] p {
        color: inherit;
    }
    [data-testid="stCheckbox"] label, [data-testid="stRadio"] label {
        color: #dfe1fb;
    }
    [data-testid="stAlert"] {
        border: 1px solid var(--line);
        border-radius: 12px;
    }
    @keyframes arrive {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes float {
        0%, 100% { transform: translateY(0) rotate(-5deg); }
        50% { transform: translateY(-9px) rotate(4deg); }
    }
    @media (max-width: 700px) {
        [data-testid="stMain"] .block-container { padding: 1rem 1rem 2.5rem; }
        .topline { font-size: .6rem; }
        .top-nav { gap: .8rem; }
        .top-nav a { font-size: .67rem; }
        .top-status { display: none; }
        .hero { min-height: 0; margin: 1rem 0 2rem; padding: 1.5rem; }
        .hero-visual { display: none; }
        .hero::after { top: -150px; right: -210px; }
        .hero-description { max-width: 100%; font-size: .88rem; }
        [data-testid="stFileUploader"] section { min-height: 170px; }
        .footer { flex-direction: column; gap: .4rem; }
    }
    @media (max-width: 360px) {
        [data-testid="stMain"] .block-container { padding-right: .75rem; padding-left: .75rem; }
        .hero { padding: 1.2rem; }
        .hero h1 { font-size: 2.5rem; }
        .top-nav { gap: .55rem; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            scroll-behavior: auto !important;
            animation-duration: .01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: .01ms !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="topline">
      <span class="brand"><span class="brand-mark">S</span> SkillLens</span>
      <nav class="top-nav" aria-label="Main navigation">
        <a href="#workflow">Workflow</a>
        <a href="#shortlist">Shortlist</a>
        <a href="#privacy">Privacy</a>
      </nav>
      <span class="top-status">Private by design</span>
    </div>
    <section class="hero" aria-label="SkillLens introduction">
      <div class="hero-copy">
        <p class="hero-kicker">A clearer way to find the fit</p>
        <h1>Find the signal<br>in every <em>resume.</em></h1>
        <p class="hero-description">
          Compare candidate experience with the work ahead. A thoughtful shortlist,
          grounded in skills and always ready for a human review.
        </p>
      </div>
      <div class="hero-visual" aria-hidden="true">
        <span class="visual-tag visual-tag-one">Role skills</span>
        <span class="visual-tag visual-tag-two">Candidate fit</span>
        <span class="visual-tag visual-tag-three">Human review</span>
        <div class="visual-orb">TS</div>
        <div class="visual-label"><strong>Talent signal</strong><span>Evidence, not assumptions</span></div>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Fine-tune")
    st.caption("Adjust how closely a candidate skill should match a requirement.")
    threshold = st.slider(
        "Skill similarity threshold", 0.40, 0.95, 0.65, 0.05,
        help="Higher values require a closer semantic match.",
    )
    mask_pii = st.checkbox("Mask personal data", value=True,
                           help="Redact names, email addresses, and locations in extracted details.")
    st.markdown("---")
    st.caption("Resumes are processed in memory and are not stored by this app. Use anonymised or consented files only.")

try:
    model, vocab = _model()
except Exception as e:
    st.error(f"Could not load ner_model.pt / vocab.pkl: {e}")
    st.stop()

st.markdown(
    """
    <p id="workflow" class="section-kicker">01 &nbsp; / &nbsp; Build your shortlist</p>
    <h2 class="section-heading">Start with the role <span>THEN ADD YOUR PEOPLE</span></h2>
    <p class="section-note">Add a job description and PDF resumes. We’ll surface relevant skills and show where experience aligns.</p>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([0.92, 1.08], gap="large")
with left:
    files = st.file_uploader(
        "Resume files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or more PDF resumes. Files are processed in memory.",
    )
with right:
    jd_text = st.text_area(
        "Job description",
        height=180,
        placeholder="Paste the role, responsibilities, and skills you’re looking for...",
        help="Detected skills, labeled skill lists, and manual additions are combined. Use a 'Required Skills' section or manual list if the model misses JD prose.",
    )
    manual = st.text_input(
        "Add specific skills (optional)",
        "",
        placeholder="e.g. Python, stakeholder management, SQL",
    )
    only_manual = st.checkbox(
        "Use only my skills list",
        help="Ignore skills from the job description and use the manual list only. Leave unchecked to use labeled JD skills.",
    )
    st.caption(
        "The role skills below come from this job description or your manual list; "
        "uploaded resumes are analyzed separately."
    )

rank_clicked = st.button("Compare candidates  →", type="primary", width="stretch")
if rank_clicked:
    if not files or not (jd_text.strip() or manual.strip()):
        st.warning("Add at least one PDF resume and a job description or skills list to continue.")
        st.stop()
    if only_manual and not manual.strip():
        st.warning(
            "Manual-only mode is on, but the manual skills list is empty. "
            "Enter role skills or turn off manual-only mode."
        )
        st.stop()

    with st.spinner("Reading the role and identifying required skills..."):
        jd_ents = extract_entities(jd_text, model, vocab, DEVICE) if jd_text.strip() else []
        detected = skills_from_entities(jd_ents) + skills_from_labeled_text(jd_text)
        detected = list(dict.fromkeys(detected))
        extra = split_skills(manual.replace("\n", ",")) if manual.strip() else []
        jd_skills = extra if only_manual else list(dict.fromkeys(detected + extra))
    st.markdown(
        '<p class="section-kicker">02 &nbsp; / &nbsp; Role profile</p>'
        '<h2 class="section-heading">Skills in focus</h2>',
        unsafe_allow_html=True,
    )
    if not jd_skills:
        st.error("No job skills were detected. Resume uploads do not populate the role skills list.")
        st.info(
            "Paste a job description with a `Required Skills` section, or enter "
            "comma-separated role skills in **Add specific skills**. If using a "
            "manual list, leave **Use only my skills list** checked."
        )
        st.stop()
    st.write(", ".join(jd_skills))

    resume_skills, resume_info, resume_text_lengths = {}, {}, {}
    prog = st.progress(0.0, text="Reading resumes...")
    for i, f in enumerate(files):
        try:
            text = pdf_to_text(f)
            resume_text_lengths[f.name] = len(text.strip())
            ents = extract_entities(text, model, vocab, DEVICE)
            extracted = (
                skills_from_entities(ents)
                + skills_from_labeled_text(text)
                + skills_from_text_matches(text, jd_skills)
            )
            resume_skills[f.name] = list(dict.fromkeys(extracted))
            resume_info[f.name] = group_entities(ents)
        except Exception as e:
            st.warning(f"Could not read {f.name}: {e}")
        prog.progress((i + 1) / len(files), text=f"Processed {i + 1}/{len(files)}")
    prog.empty()

    if not resume_skills:
        st.error("No resumes could be read. Check that the selected PDFs contain readable text and try again.")
        st.stop()
    if not any(resume_skills.values()):
        st.error(
            "No candidate skills could be identified, so ranking was skipped "
            "instead of showing a misleading 0% match."
        )
        diagnostics = pd.DataFrame([{
            "Resume": name,
            "Text extracted": resume_text_lengths.get(name, 0),
            "Status": (
                "No readable text; check PDF quality or scan orientation."
                if resume_text_lengths.get(name, 0) == 0
                else "Text recovered, but no skills matched; review the PDF text and job skill wording."
            ),
        } for name in resume_skills])
        st.dataframe(diagnostics, hide_index=True, width="stretch")
        st.info(
            "Scanned PDFs are processed with local OCR. If text was recovered but "
            "skills are still missing, add clearer required-skill terms or check "
            "whether the resume actually mentions them."
        )
        st.stop()

    with st.spinner("Comparing skills..."):
        ranked = rank_resumes(resume_skills, jd_skills, threshold, _embedder())

    st.markdown(
        '<p id="shortlist" class="section-kicker">03 &nbsp; / &nbsp; Candidate review</p>'
        '<h2 class="section-heading">Your shortlist</h2>',
        unsafe_allow_html=True,
    )
    top_match = f"{ranked[0]['score']:.0%}" if ranked else "—"
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Candidates reviewed", len(ranked))
    metric_b.metric("Role skills", len(jd_skills))
    metric_c.metric("Top alignment", top_match)

    table = pd.DataFrame([{
        "Rank": i + 1, "Candidate (file)": r["candidate"],
        "Match %": round(100 * r["score"], 1),
        "Matched": len(r["matched"]), "Missing": len(r["missing"]),
        "Skills found": r["n_skills"]} for i, r in enumerate(ranked)])
    results_left, results_right = st.columns([1.2, 0.8], gap="large")
    with results_left:
        st.dataframe(table, hide_index=True, width="stretch")
    with results_right:
        st.bar_chart(table.set_index("Candidate (file)")["Match %"])

    st.markdown("#### Explore each candidate")
    for i, r in enumerate(ranked):
        with st.expander(f"#{i + 1}  {r['candidate']}  ·  {100 * r['score']:.0f}% alignment"):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Matched skills**")
                if r["matched"]:
                    st.dataframe(pd.DataFrame(r["matched"],
                                 columns=["Role skill", "Resume skill", "Similarity"]),
                                 hide_index=True, width="stretch")
                else:
                    st.write("No matching skills found.")
            with c2:
                st.markdown("**Skills to explore**")
                st.write(", ".join(r["missing"]) if r["missing"] else "All listed role skills are covered.")
            info = resume_info.get(r["candidate"], {})
            info = redact(info) if mask_pii else info
            st.markdown("**Extracted resume details**")
            for label, vals in info.items():
                if label != "Skills":
                    st.write(f"- **{label.replace('_', ' ')}**: {', '.join(vals[:6])}")

st.markdown(
    """
    <div id="privacy" class="privacy-note">
      <strong>People first.</strong> Match scores are decision-support signals, not hiring decisions.
      Review candidate materials directly and consider how resume wording or format can affect extracted results.
    </div>
    <div class="footer"><span>SkillLens &nbsp; / &nbsp; Skills, not assumptions</span><span>Private by design · Human reviewed</span></div>
    """,
    unsafe_allow_html=True,
)
