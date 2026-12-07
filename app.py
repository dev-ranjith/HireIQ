
import streamlit as st

from utils.groq_model_manager import (
    AIRateLimitError,
    AIIncompleteResponseError,
    AIStructuredResponseError
)


from pathlib import Path
from html import escape
from hashlib import sha256

from utils.ai_analysis_engine import (
    prepare_resume_analysis,
    analyze_reviewed_resume
)

from legal.privacy_policy import show_privacy_policy
from legal.terms_of_service import show_terms_of_service


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="HireIQ | Find Your Job Match",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

FEEDBACK_URL = "https://forms.gle/agud56C49zu6ENX68"


# ==========================================
# 2. LOAD CSS
# ==========================================

css_path = (
    Path(__file__).resolve().parent
    / "assets"
    / "style.css"
)

if css_path.exists():

    css = css_path.read_text(encoding="utf-8")

    st.html(f"<style>{css}</style>")


# ==========================================
# 3. SESSION STATE
# ==========================================

defaults = {
    "stage": "upload",
    "previous_stage": "upload",
    "prepared": None,
    "result": None,
    "version": 0,
    "saved_job_description": "",
    "saved_review_resume": None,
    "saved_review_jd": None
}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ==========================================
# 4. REUSABLE UI COMPONENTS
# ==========================================

def heading(title, description):

    st.html(
        '<div class="page-heading">'
        f'<h1>{escape(title)}</h1>'
        f'<p>{escape(description)}</p>'
        '</div>'
    )


def show_skills(skills, style):

    if not skills:

        st.caption("No skills identified.")
        return

    if style not in (
        "matched",
        "missing",
        "additional"
    ):

        style = "additional"

    tags = "".join(
        f'<span class="skill-tag skill-{style}">'
        f'{escape(str(skill))}</span>'
        for skill in skills
    )

    st.html(
        f'<div class="skill-grid">{tags}</div>'
    )


def show_items(items):

    if not items:

        st.caption("No additional insights.")
        return

    for index, item in enumerate(items, start=1):

        st.html(
            '<div class="recommendation-card">'
            f'<strong>{index}.</strong> '
            f'{escape(str(item))}'
            '</div>'
        )


def show_text(value):

    st.html(
        '<p class="insight-text">'
        f'{escape(str(value))}'
        '</p>'
    )


def format_score(value):

    if value is None:

        return "N/A"

    return f"{value:.0f}%"


def score_metric(label, value):

    st.html(
        '<div class="metric-card">'
        f'<div class="metric-label">'
        f'{escape(label)}</div>'
        f'<div class="metric-value">'
        f'{format_score(value)}</div>'
        '</div>'
    )

    if value is not None:

        st.progress(value / 100)


# ==========================================
# 5. LEGAL PAGE NAVIGATION
# ==========================================

def open_legal_page(page):

    if page not in ("privacy", "terms"):

        return

    current_stage = st.session_state.stage

    version = st.session_state.version

    if current_stage in ("privacy", "terms"):

        return

    # Preserve job description.

    if current_stage == "upload":

        st.session_state.saved_job_description = (
            st.session_state.get(
                f"job_{version}",
                ""
            )
        )

    # Preserve reviewed documents.

    elif current_stage == "review":

        prepared = st.session_state.prepared or {}

        st.session_state.saved_review_resume = (
            st.session_state.get(
                f"review_resume_{version}",
                prepared.get("reviewed_resume", "")
            )
        )

        st.session_state.saved_review_jd = (
            st.session_state.get(
                f"review_jd_{version}",
                prepared.get(
                    "reviewed_job_description",
                    ""
                )
            )
        )

        # Require fresh consent after returning.

        for key in list(st.session_state.keys()):

            if key.startswith(
                f"consent_{version}_"
            ):

                del st.session_state[key]

    st.session_state.previous_stage = current_stage

    st.session_state.stage = page

    st.rerun()


def return_from_legal_page():

    previous_stage = st.session_state.get(
        "previous_stage",
        "upload"
    )

    if previous_stage not in (
        "upload",
        "review",
        "results"
    ):

        previous_stage = "upload"

    if (
        previous_stage == "review"
        and st.session_state.prepared is None
    ):

        previous_stage = "upload"

    if (
        previous_stage == "results"
        and st.session_state.result is None
    ):

        previous_stage = "upload"

    st.session_state.stage = previous_stage

    st.rerun()


def render_legal_page(page, renderer):

    if st.button(
        "← Back to HireIQ",
        key=f"{page}_back_top"
    ):

        return_from_legal_page()

    with st.container(
        key=f"{page}_policy_panel",
        border=True
    ):

        renderer()

    if st.button(
        "Back to HireIQ",
        key=f"{page}_back_bottom",
        type="primary",
        use_container_width=True
    ):

        return_from_legal_page()


# ==========================================
# 6. RESET ANALYSIS
# ==========================================

def reset_analysis():

    prefixes = (
        "upload_",
        "job_",
        "review_resume_",
        "review_jd_",
        "consent_"
    )

    for key in list(st.session_state.keys()):

        if key.startswith(prefixes):

            del st.session_state[key]

    st.session_state.stage = "upload"

    st.session_state.previous_stage = "upload"

    st.session_state.prepared = None

    st.session_state.result = None

    st.session_state.saved_job_description = ""

    st.session_state.saved_review_resume = None

    st.session_state.saved_review_jd = None

    st.session_state.version += 1

    st.rerun()


# ==========================================
# 7. NAVIGATION BAR
# ==========================================

st.html(
    '<div class="hireiq-navbar">'
    '<div class="hireiq-logo">'
    'hireiq<span>.</span>'
    '</div>'
    '<div class="nav-label">'
    'Career intelligence'
    '</div>'
    '</div>'
)


# ==========================================
# 8. UPLOAD PAGE
# ==========================================

if st.session_state.stage == "upload":

    heading(
        "Find your job match.",
        "Know what you have, what you lack "
        "and what to do next."
    )

    version = st.session_state.version

    with st.container(
        key="upload_panel",
        border=True
    ):

        upload_col, job_col = st.columns(
            2,
            gap="medium"
        )

        with upload_col:

            st.markdown("**Your resume**")

            uploaded_file = st.file_uploader(
                "Upload your resume",
                type=["pdf"],
                accept_multiple_files=False,
                label_visibility="collapsed",
                key=f"upload_{version}"
            )

            st.caption(
                "PDF only · Maximum 5 MB"
            )

        with job_col:

            st.markdown("**Your target job**")

            job_description = st.text_area(
                "Job description",
                value=st.session_state.saved_job_description,
                placeholder=(
                    "Paste the job description here..."
                ),
                height=200,
                max_chars=20000,
                label_visibility="collapsed",
                key=f"job_{version}"
            )

        st.caption(
            "Detected personal details are automatically "
            "filtered before AI analysis. Only upload "
            "documents you are authorized to share."
        )

        if st.button(
            "Check my job match",
            type="primary",
            use_container_width=True
        ):

            if uploaded_file is None:

                st.warning(
                    "Please upload your resume."
                )

            elif uploaded_file.size > 5 * 1024 * 1024:

                st.error(
                    "Your resume must be 5 MB or smaller."
                )

            elif len(job_description.strip()) < 30:

                st.warning(
                    "Please enter a detailed job description."
                )

            else:

                try:

                    with st.spinner(
                        "Reading your resume..."
                    ):

                        prepared = prepare_resume_analysis(
                            uploaded_file.getvalue(),
                            job_description
                        )

                    st.session_state.prepared = prepared

                    st.session_state.result = None

                    st.session_state.saved_review_resume = None

                    st.session_state.saved_review_jd = None

                    st.session_state.saved_job_description = ""

                    st.session_state.stage = "review"

                    st.rerun()

                except ValueError as error:

                    st.error(str(error))

                except Exception:

                    st.error(
                        "Unable to read your resume. "
                        "Please try another PDF."
                    )

    st.html(
        '<div class="trust-row">'
        '<span>Free to use</span>'
        '<span>No sign-up</span>'
        '<span>AI-powered</span>'
        '</div>'
    )

    st.html(
        '<div class="feature-grid">'

        '<div class="feature-card">'
        '<div class="feature-number">01</div>'
        '<h3>Know your match</h3>'
        '<p>Understand how your experience aligns '
        'with your target job.</p>'
        '</div>'

        '<div class="feature-card">'
        '<div class="feature-number">02</div>'
        '<h3>Discover skill gaps</h3>'
        '<p>Identify the skills you need to develop '
        'for your next opportunity.</p>'
        '</div>'

        '<div class="feature-card">'
        '<div class="feature-number">03</div>'
        '<h3>Plan your next move</h3>'
        '<p>Get personalized recommendations '
        'and interview preparation.</p>'
        '</div>'

        '</div>'
    )


# ==========================================
# 9. PRIVACY POLICY PAGE
# ==========================================

elif st.session_state.stage == "privacy":

    render_legal_page(
        "privacy",
        show_privacy_policy
    )


# ==========================================
# 10. TERMS OF SERVICE PAGE
# ==========================================

elif st.session_state.stage == "terms":

    render_legal_page(
        "terms",
        show_terms_of_service
    )


# ==========================================
# 11. PRIVACY REVIEW PAGE
# ==========================================

elif st.session_state.stage == "review":

    heading(
        "Review your resume.",
        "Check your information before continuing."
    )

    prepared = st.session_state.prepared

    version = st.session_state.version

    if prepared is None:

        reset_analysis()

    resume_default = (
        st.session_state.saved_review_resume
        if st.session_state.saved_review_resume is not None
        else prepared["reviewed_resume"]
    )

    jd_default = (
        st.session_state.saved_review_jd
        if st.session_state.saved_review_jd is not None
        else prepared["reviewed_job_description"]
    )

    with st.container(
        key="review_panel",
        border=True
    ):

        st.caption(
            f"{prepared['total_redactions']} "
            "potential personal details removed."
        )

        resume_col, jd_col = st.columns(
            2,
            gap="medium"
        )

        with resume_col:

            reviewed_resume = st.text_area(
                "Resume text",
                value=resume_default,
                height=300,
                max_chars=50000,
                key=f"review_resume_{version}"
            )

        with jd_col:

            reviewed_jd = st.text_area(
                "Job description",
                value=jd_default,
                height=300,
                max_chars=20000,
                key=f"review_jd_{version}"
            )

        st.warning(
            "Remove names, addresses and unnecessary "
            "personal or confidential details. "
            "Automatic filtering may not detect everything."
        )

        st.caption(
            "Your reviewed resume and job description "
            "will be sent to Groq AI for analysis."
        )


        # ==================================
        # LEGAL PAGE BUTTONS
        # ==================================

        privacy_col, terms_col = st.columns(
            2,
            gap="small"
        )

        with privacy_col:

            if st.button(
                "Privacy Policy",
                key="review_privacy_policy",
                use_container_width=True
            ):

                open_legal_page("privacy")

        with terms_col:

            if st.button(
                "Terms of Service",
                key="review_terms",
                use_container_width=True
            ):

                open_legal_page("terms")


        # ==================================
        # DOCUMENT CONSENT SIGNATURE
        # ==================================

        signature = sha256(
            (
                reviewed_resume
                + "\0"
                + reviewed_jd
            ).encode("utf-8")
        ).hexdigest()

        consent_key = (
            f"consent_{version}_{signature}"
        )

        for key in list(st.session_state.keys()):

            if (
                key.startswith(f"consent_{version}_")
                and key != consent_key
            ):

                del st.session_state[key]


        # ==================================
        # USER CONSENT
        # ==================================

        confirmed = st.checkbox(
            "I am at least 18 years old, have reviewed "
            "both documents, removed unnecessary personal "
            "and confidential details, am authorized to "
            "share them, agree to the Terms of Service "
            "and consent to AI processing.",
            key=consent_key
        )

        ready = (
            confirmed
            and bool(reviewed_resume.strip())
            and bool(reviewed_jd.strip())
        )


        # ==================================
        # AI ANALYSIS
        # ==================================

        if st.button(
            "Analyze my resume",
            type="primary",
            use_container_width=True,
            disabled=not ready
        ):

            try:

                with st.spinner(
                    "Finding your skills and opportunities..."
                ):

                    result = analyze_reviewed_resume(
                        reviewed_resume=reviewed_resume,
                        reviewed_job_description=reviewed_jd,
                        review_confirmed=confirmed,
                        non_personal_confirmed=confirmed,
                        consent_given=confirmed
                    )

                result["preparation_redactions"] = (
                    prepared["total_redactions"]
                )

                st.session_state.result = result

                st.session_state.prepared = None

                st.session_state.saved_review_resume = None

                st.session_state.saved_review_jd = None

                st.session_state.saved_job_description = ""

                st.session_state.stage = "results"

                st.rerun()

            except ValueError as error:

                st.error(str(error))

            except AIRateLimitError as error:

                if "daily capacity" in str(error).lower():

                    st.error(
                        "Today's free AI capacity has been reached. "
                        "Please try again later."
                    )

                else:

                    st.warning(
                        "HireIQ is experiencing high demand. "
                        "Please wait a moment and try again."
                    )

            except AIIncompleteResponseError:

                st.error(
                    "The AI could not complete your analysis. "
                    "Try using a shorter resume or job description."
                )

            except AIStructuredResponseError:

                st.error(
                    "The AI could not generate a reliable analysis. "
                    "Please try again later."
                )

            except RuntimeError:

                st.error(
                    "The AI service is temporarily unavailable. "
                    "Please try again later."
                )

            except Exception:

                st.error(
                    "Something went wrong. "
                    "Please try again."
                )

    if st.button(
        "Start over",
        use_container_width=True
    ):

        reset_analysis()


# ==========================================
# 12. RESULTS DASHBOARD
# ==========================================

elif st.session_state.stage == "results":

    result = st.session_state.result

    if result is None:

        reset_analysis()

    heading(
        "Your job match.",
        result["target_role"]
    )

    score = result["overall_match_score"]


    # ======================================
    # SCORE AND PROFILE OVERVIEW
    # ======================================

    with st.container(
        key="overview_panel",
        border=True
    ):

        score_col, summary_col = st.columns(
            [1, 2],
            gap="large"
        )

        with score_col:

            st.html(
                '<div class="score-card">'
                f'<div class="score-ring" '
                f'style="--score:{score}%">'
                '<div class="score-inner">'
                f'<div class="score-number">'
                f'{score:.0f}%</div>'
                '<div class="score-label">'
                'Job match'
                '</div>'
                '</div>'
                '</div>'
                '</div>'
            )

        with summary_col:

            st.markdown("**Profile overview**")

            show_text(
                result["candidate_summary"]
            )

            st.caption(
                "AI-estimated job alignment, "
                "not your probability of getting hired."
            )


    # ======================================
    # MATCHING AND MISSING SKILLS
    # ======================================


    with st.container(key="skills_panel"):

        matched = result["matching_skills"]
        partial = result["partially_matched_skills"]
        missing = result["missing_required_skills"]
        preferred = result["missing_preferred_skills"]
        unspecified = result["missing_unspecified_skills"]

        matched_col, missing_col = st.columns(
            2,
            gap="medium"
        )

        with matched_col:

            with st.container(border=True):

                st.html(
                    '<div class="section-heading">'
                    '<h3>What you have</h3>'
                    '<span class="skill-count matched-count">'
                    f'{len(matched)}'
                    '</span>'
                    '</div>'
                )

                if matched:

                    show_skills(matched, "matched")

                else:

                    st.caption(
                        "No fully supported skill matches."
                    )

                st.caption(
                    "Requirements supported by your resume evidence."
                )

        with missing_col:

            with st.container(border=True):

                st.html(
                    '<div class="section-heading">'
                    '<h3>Missing required skills</h3>'
                    '<span class="skill-count missing-count">'
                    f'{len(missing)}'
                    '</span>'
                    '</div>'
                )

                if missing:

                    show_skills(missing, "missing")

                else:

                    st.caption(
                        "No required skills classified as missing."
                    )

                st.caption(
                    "Mandatory skills without sufficient evidence."
                )

        with st.container(
            key="partial_skills_panel",
            border=True
        ):

            st.html(
                '<div class="section-heading">'
                '<h3>Partially matched skills</h3>'
                '<span class="skill-count" '
                'style="background:#FEF3C7;color:#92400E;">'
                f'{len(partial)}'
                '</span>'
                '</div>'
            )

            st.caption(
                "Relevant knowledge is documented, "
                "but some requirements remain unverified."
            )

            if not partial:

                st.caption(
                    "No partial skill matches identified."
                )

            for item in partial:

                requirement = escape(
                    str(item["requirement"])
                )

                evidence = escape(
                    str(item["documented_evidence"])
                )

                gap = escape(
                    str(item["remaining_gap"])
                )

                st.html(
                    '<div style="'
                    'background:#FFFBEB;'
                    'border:1px solid #FDE68A;'
                    'border-left:4px solid #D97706;'
                    'border-radius:12px;'
                    'padding:16px;'
                    'margin:10px 0;'
                    'color:#78350F;'
                    'overflow-wrap:anywhere;'
                    '">'
                    f'<strong>{requirement}</strong>'
                    '<p style="margin:12px 0 4px;">'
                    '<strong>Resume evidence</strong>'
                    '</p>'
                    f'<div>{evidence}</div>'
                    '<p style="margin:12px 0 4px;">'
                    '<strong>Remaining gap</strong>'
                    '</p>'
                    f'<div>{gap}</div>'
                    '</div>'
                )

        preferred_col, unspecified_col = st.columns(
            2,
            gap="medium"
        )

        with preferred_col:

            with st.container(border=True):

                st.markdown(
                    f"**Missing preferred skills ({len(preferred)})**"
                )

                if preferred:

                    show_skills(preferred, "additional")

                else:

                    st.caption(
                        "No preferred skills classified as missing."
                    )

                st.caption(
                    "Desirable skills, not mandatory requirements."
                )

        with unspecified_col:

            with st.container(border=True):

                st.markdown(
                    f"**Other skill gaps ({len(unspecified)})**"
                )

                if unspecified:

                    show_skills(unspecified, "additional")

                else:

                    st.caption(
                        "No unspecified-priority skill gaps."
                    )

                st.caption(
                    "Skills whose priority is not clearly "
                    "specified by the employer."
                )


    # ======================================
    # TOP RECOMMENDATIONS
    # ======================================

    with st.container(
        key="recommendations_panel",
        border=True
    ):

        st.markdown("**Your next steps**")

        show_items(
            result["recommendations"][:3]
        )


    # ======================================
    # OPTIONAL CAREER GUIDANCE
    # ======================================

    with st.container(key="guidance_panel"):

        guidance_left, guidance_right = st.columns(
            2,
            gap="medium"
        )

        with guidance_left:

            with st.expander("Improve my resume"):

                show_items(
                    result["resume_improvements"]
                )

            with st.expander("What should I learn?"):

                show_items(
                    result["learning_roadmap"]
                )

        with guidance_right:

            with st.expander("Prepare for my interview"):

                show_items(
                    result["interview_questions"]
                )

            with st.expander("More recommendations"):

                show_items(
                    result["recommendations"]
                )


    # ======================================
    # DETAILED AI ANALYSIS
    # ======================================

    with st.expander("View detailed analysis"):

        st.markdown("### Score breakdown")

        metric_one, metric_two, metric_three = (
            st.columns(3, gap="medium")
        )

        with metric_one:

            score_metric(
                "Technical skills",
                result["technical_skill_score"]
            )

        with metric_two:

            score_metric(
                "Resume quality",
                result["resume_quality_score"]
            )

        with metric_three:

            score_metric(
                "Experience",
                result["experience_score"]
            )

        metric_four, metric_five = st.columns(
            2,
            gap="medium"
        )

        with metric_four:

            score_metric(
                "Education alignment",
                result["education_score"]
            )

        with metric_five:

            score_metric(
                "Project relevance",
                result["project_relevance_score"]
            )

        st.divider()

        st.markdown("**Experience analysis**")

        show_text(
            result["experience_analysis"]
        )

        st.markdown("**Project analysis**")

        if not result["project_analysis"]:

            st.caption(
                "No projects identified in your resume."
            )

        for project in result["project_analysis"]:

            with st.container(border=True):

                show_text(
                    project["project_name"]
                )

                st.caption(
                    f"Relevance: {project['relevance']}"
                )

                show_text(
                    project["evidence"]
                )

        st.divider()

        strengths_col, weaknesses_col = st.columns(
            2,
            gap="medium"
        )

        with strengths_col:

            st.markdown("**Your strengths**")

            show_items(
                result["strengths"]
            )

        with weaknesses_col:

            st.markdown("**Areas to improve**")

            show_items(
                result["weaknesses"]
            )

        st.divider()

        st.markdown("**Other skills you have**")

        show_skills(
            result["additional_skills"],
            "additional"
        )

        st.markdown("**Transferable skills**")

        show_skills(
            result["transferable_skills"],
            "additional"
        )

        st.markdown("**Why this score?**")

        show_text(
            result["score_reasoning"]
        )

        st.markdown("**Final assessment**")

        show_text(
            result["final_verdict"]
        )

        st.divider()

        st.caption(
            f"AI provider: "
            f"{result.get('ai_provider', 'Groq')}"
        )

        st.caption(
            f"AI model: {result['ai_model']}"
        )

        st.caption(
            f"Analysis time: "
            f"{result['processing_time']} seconds"
        )

        st.caption(
            "AI-generated guidance may contain errors. "
            "Verify recommendations before acting on them."
        )


    # ======================================
    # NEW ANALYSIS
    # ======================================

    if st.button(
        "Check another job",
        type="primary",
        use_container_width=True
    ):

        reset_analysis()


# ==========================================
# 13. FOOTER
# ==========================================

st.html(
    '<footer class="hireiq-footer">'
    '<div class="footer-brand">'
    'hireiq<span>.</span>'
    '</div>'
    '<div>Smarter matches. Better careers.</div>'
    '<div class="footer-copyright">'
    '© 2026 HireIQ'
    '</div>'
    '</footer>'
)


# ==========================================
# 14. FOOTER NAVIGATION
# ==========================================

if st.session_state.stage not in (
    "privacy",
    "terms"
):

    with st.container(key="footer_navigation"):

        privacy_col, terms_col, feedback_col = (
            st.columns(
                3,
                gap="small"
            )
        )

        with privacy_col:

            if st.button(
                "Privacy Policy",
                key="footer_privacy_policy",
                use_container_width=True
            ):

                open_legal_page("privacy")

        with terms_col:

            if st.button(
                "Terms of Service",
                key="footer_terms",
                use_container_width=True
            ):

                open_legal_page("terms")

        with feedback_col:

            st.link_button(
                "Give Feedback",
                url=FEEDBACK_URL,
                use_container_width=True
            )
