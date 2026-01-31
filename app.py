"""
Multi-Modal Misinformation Detection System - Streamlit Application

A state-of-the-art, production-ready system for detecting fake content
across text, images, and videos with detailed explanations.

Enhanced with batch processing, history dashboard, webhooks,
multi-language support, and green theme.

Author: Misinformation Detection Team
Version: 2.0.0
"""

import streamlit as st
import time
from PIL import Image
import io
import json
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="🛡️ TruthGuard - Misinformation Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern GREEN theme with glassmorphism
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    .stApp {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(135deg, #0a1628 0%, #0d2818 50%, #0a1f14 100%);
    }
    
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        max-width: 1400px;
    }
    
    /* Glassmorphism cards */
    .glass-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.1) 0%, rgba(5, 150, 105, 0.05) 100%);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(16, 185, 129, 0.2);
        border-radius: 20px;
        padding: 24px;
        margin: 16px 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    
    /* Verdict badges */
    .verdict-real {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 16px 32px;
        border-radius: 16px;
        font-size: 28px;
        font-weight: 700;
        text-align: center;
        box-shadow: 0 4px 20px rgba(16, 185, 129, 0.4);
        animation: pulse 2s infinite;
    }
    
    .verdict-fake {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        color: white;
        padding: 16px 32px;
        border-radius: 16px;
        font-size: 28px;
        font-weight: 700;
        text-align: center;
        box-shadow: 0 4px 20px rgba(239, 68, 68, 0.4);
        animation: pulse 2s infinite;
    }
    
    .verdict-misleading {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        color: black;
        padding: 16px 32px;
        border-radius: 16px;
        font-size: 28px;
        font-weight: 700;
        text-align: center;
        box-shadow: 0 4px 20px rgba(245, 158, 11, 0.4);
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }
    
    /* Progress bars */
    .trust-bar {
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.1) 0%, rgba(16, 185, 129, 0.05) 100%);
        border-radius: 10px;
        height: 24px;
        overflow: hidden;
        margin: 8px 0;
    }
    
    .trust-fill {
        height: 100%;
        border-radius: 10px;
        transition: width 1s ease-out;
    }
    
    .trust-high { background: linear-gradient(90deg, #10b981 0%, #34d399 100%); }
    .trust-medium { background: linear-gradient(90deg, #f59e0b 0%, #fbbf24 100%); }
    .trust-low { background: linear-gradient(90deg, #ef4444 0%, #f87171 100%); }
    
    /* Section headers - GREEN THEME */
    .section-header {
        font-size: 20px;
        font-weight: 600;
        margin: 24px 0 16px 0;
        padding-bottom: 8px;
        border-bottom: 2px solid rgba(16, 185, 129, 0.5);
        color: #6ee7b7;
    }
    
    /* Stats cards - GREEN THEME */
    .stat-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.2) 0%, rgba(5, 150, 105, 0.1) 100%);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    
    .stat-value {
        font-size: 32px;
        font-weight: 700;
        background: linear-gradient(135deg, #10b981 0%, #34d399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .stat-label {
        font-size: 14px;
        color: #94a3b8;
        margin-top: 4px;
    }
    
    /* Explanation text - GREEN THEME */
    .explanation-text {
        background: rgba(16, 40, 30, 0.8);
        border-left: 4px solid #10b981;
        padding: 20px;
        border-radius: 0 12px 12px 0;
        line-height: 1.8;
        font-size: 15px;
    }
    
    /* Counterfactual box */
    .counterfactual-box {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.1) 0%, rgba(234, 179, 8, 0.05) 100%);
        border: 1px solid rgba(245, 158, 11, 0.3);
        border-radius: 12px;
        padding: 20px;
    }
    
    /* Button styling - GREEN THEME */
    .stButton > button {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        border: none;
        padding: 12px 32px;
        font-size: 16px;
        font-weight: 600;
        border-radius: 12px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(16, 185, 129, 0.4);
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Sidebar styling - GREEN THEME */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(13, 40, 24, 0.95) 0%, rgba(10, 22, 20, 0.98) 100%);
    }
    
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #6ee7b7;
    }
    
    /* Tab styling - GREEN THEME */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(16, 185, 129, 0.1);
        border-radius: 8px;
        padding: 8px 16px;
        color: #6ee7b7;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
    }
    
    /* File uploader - GREEN THEME */
    [data-testid="stFileUploader"] {
        border: 2px dashed rgba(16, 185, 129, 0.4);
        border-radius: 12px;
        padding: 16px;
        background: rgba(16, 185, 129, 0.05);
    }
    
    /* Radio buttons - GREEN THEME */
    .stRadio > div {
        background: rgba(16, 185, 129, 0.05);
        padding: 8px 16px;
        border-radius: 8px;
    }
    
    /* Text input - GREEN THEME */
    .stTextArea > div > div > textarea {
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 8px;
        background: rgba(16, 185, 129, 0.05);
    }
    
    .stTextArea > div > div > textarea:focus {
        border-color: #10b981;
        box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.2);
    }
    
    /* Metrics - GREEN THEME */
    [data-testid="stMetricValue"] {
        color: #10b981;
    }
    
    /* Progress bar - GREEN THEME */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #10b981 0%, #34d399 100%);
    }
    
    /* Toggle switch - GREEN THEME */
    .stCheckbox > label > span {
        color: #94a3b8;
    }
    
    /* New Features Cards */
    .feature-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.08) 100%);
        border: 1px solid rgba(16, 185, 129, 0.25);
        border-radius: 16px;
        padding: 20px;
        margin: 12px 0;
        transition: all 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 24px rgba(16, 185, 129, 0.2);
    }
    
    /* History table */
    .history-row {
        background: rgba(16, 185, 129, 0.05);
        border-radius: 8px;
        padding: 12px;
        margin: 8px 0;
        border-left: 3px solid #10b981;
    }
    
    /* Badge styling */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
    }
    
    .badge-real { background: #10b981; color: white; }
    .badge-fake { background: #ef4444; color: white; }
    .badge-misleading { background: #f59e0b; color: black; }
    
    /* Language selector */
    .language-badge {
        background: rgba(16, 185, 129, 0.2);
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 4px 12px;
        border-radius: 8px;
        font-size: 13px;
        color: #6ee7b7;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if 'result' not in st.session_state:
        st.session_state.result = None
    if 'processing' not in st.session_state:
        st.session_state.processing = False
    if 'models_loaded' not in st.session_state:
        st.session_state.models_loaded = False
    if 'batch_results' not in st.session_state:
        st.session_state.batch_results = []
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "analyze"


def load_models():
    """Load all detection models."""
    if st.session_state.models_loaded:
        return st.session_state.engine
    
    with st.spinner("🔄 Loading AI models... This may take a minute on first run."):
        try:
            from core.reasoning import ReasoningEngine
            engine = ReasoningEngine(use_ensemble=True, enable_history=True)
            engine.initialize()
            st.session_state.engine = engine
            st.session_state.models_loaded = True
            return engine
        except Exception as e:
            st.error(f"Failed to load models: {e}")
            return None


def create_confidence_gauge(confidence: float, title: str = "Confidence"):
    """Create a confidence gauge chart with green theme."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 16, 'color': '#6ee7b7'}},
        number={'suffix': '%', 'font': {'size': 40, 'color': 'white'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': 'white'},
            'bar': {'color': '#10b981'},
            'bgcolor': 'rgba(255,255,255,0.1)',
            'borderwidth': 0,
            'steps': [
                {'range': [0, 50], 'color': 'rgba(239, 68, 68, 0.3)'},
                {'range': [50, 75], 'color': 'rgba(245, 158, 11, 0.3)'},
                {'range': [75, 100], 'color': 'rgba(16, 185, 129, 0.3)'}
            ],
            'threshold': {
                'line': {'color': 'white', 'width': 2},
                'thickness': 0.75,
                'value': confidence * 100
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=200,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig


def create_modality_chart(scores: dict):
    """Create modality trust breakdown chart with green theme."""
    modalities = list(scores.keys())
    values = [scores[m] * 100 for m in modalities]
    colors = ['#10b981' if v >= 70 else '#f59e0b' if v >= 40 else '#ef4444' for v in values]
    
    fig = go.Figure(go.Bar(
        x=values,
        y=[m.replace('_', ' ').title() for m in modalities],
        orientation='h',
        marker=dict(
            color=colors,
            line=dict(color='rgba(255,255,255,0.2)', width=1)
        ),
        text=[f'{v:.0f}%' for v in values],
        textposition='inside',
        textfont=dict(color='white', size=14, family='Inter')
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=250,
        margin=dict(l=0, r=20, t=20, b=20),
        xaxis=dict(
            range=[0, 100],
            showgrid=True,
            gridcolor='rgba(255,255,255,0.1)',
            tickfont=dict(color='#94a3b8')
        ),
        yaxis=dict(tickfont=dict(color='white', size=12)),
        showlegend=False
    )
    return fig


def create_timeline_chart(frame_analysis: list):
    """Create video timeline chart."""
    if not frame_analysis:
        return None
    
    timestamps = [f['timestamp'] for f in frame_analysis]
    ai_scores = [f.get('ai_probability', 0) * 100 for f in frame_analysis]
    df_scores = [f.get('deepfake_probability', 0) * 100 for f in frame_analysis]
    clip_scores = [f.get('clip_score', 0.5) * 100 for f in frame_analysis]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=timestamps, y=ai_scores,
        name='AI Detection', mode='lines+markers',
        line=dict(color='#10b981', width=2),
        marker=dict(size=8)
    ))
    
    fig.add_trace(go.Scatter(
        x=timestamps, y=df_scores,
        name='Deepfake', mode='lines+markers',
        line=dict(color='#ef4444', width=2),
        marker=dict(size=8)
    ))
    
    fig.add_trace(go.Scatter(
        x=timestamps, y=clip_scores,
        name='CLIP Similarity', mode='lines+markers',
        line=dict(color='#34d399', width=2),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=300,
        margin=dict(l=20, r=20, t=40, b=40),
        xaxis=dict(
            title='Time (seconds)',
            showgrid=True,
            gridcolor='rgba(255,255,255,0.1)',
            tickfont=dict(color='#94a3b8')
        ),
        yaxis=dict(
            title='Score (%)',
            range=[0, 100],
            showgrid=True,
            gridcolor='rgba(255,255,255,0.1)',
            tickfont=dict(color='#94a3b8')
        ),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='center',
            x=0.5,
            font=dict(color='white')
        )
    )
    return fig


def display_verdict(verdict: str, confidence: float):
    """Display verdict with appropriate styling."""
    if verdict == "REAL":
        st.markdown(f"""
            <div class="verdict-real">
                ✅ VERIFIED AUTHENTIC
                <div style="font-size: 18px; font-weight: 400; margin-top: 8px;">
                    {confidence:.0%} Confidence
                </div>
            </div>
        """, unsafe_allow_html=True)
    elif verdict == "FAKE":
        st.markdown(f"""
            <div class="verdict-fake">
                ❌ LIKELY FAKE
                <div style="font-size: 18px; font-weight: 400; margin-top: 8px;">
                    {confidence:.0%} Confidence
                </div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class="verdict-misleading">
                ⚠️ MISLEADING
                <div style="font-size: 18px; font-weight: 400; margin-top: 8px;">
                    {confidence:.0%} Confidence
                </div>
            </div>
        """, unsafe_allow_html=True)


def render_analyze_page():
    """Render the main analysis page."""
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<div class="section-header">📤 Upload Content</div>', unsafe_allow_html=True)
        
        # Media type selection FIRST
        media_type = st.radio(
            "Media Type",
            ["🖼️ Image", "🎬 Video"],
            horizontal=True,
            key="media_type"
        )
        
        # File upload SECOND
        if "Image" in media_type:
            uploaded_file = st.file_uploader(
                "Upload Image",
                type=['jpg', 'jpeg', 'png', 'webp', 'bmp'],
                help="Supported formats: JPG, PNG, WebP, BMP"
            )
        else:
            uploaded_file = st.file_uploader(
                "Upload Video",
                type=['mp4', 'avi', 'mov', 'mkv'],
                help="Maximum duration: 60 seconds"
            )
        
        # Caption input THIRD (after media upload)
        caption = st.text_area(
            "Caption / Claim",
            placeholder="Enter the caption or claim associated with the media...",
            max_chars=500,
            height=100,
            key="caption"
        )
        
        # Show uploaded media preview
        if uploaded_file:
            if "Image" in media_type:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_container_width=True)
    
    with col2:
        st.markdown('<div class="section-header">🔍 Analysis Controls</div>', unsafe_allow_html=True)
        
        # Advanced options in expander
        with st.expander("⚙️ Advanced Options", expanded=False):
            enable_defense = st.toggle(
                "🛡️ Adversarial Defense",
                help="Enable preprocessing to defend against adversarial perturbations"
            )
            enable_metadata = st.toggle(
                "📋 Metadata Analysis",
                value=True,
                help="Analyze EXIF data and editing signatures"
            )
            enable_source = st.toggle(
                "🌐 Source Verification",
                value=True,
                help="Check against fact-checking databases"
            )
        
        # Analysis button
        analyze_button = st.button(
            "🚀 Analyze Content",
            use_container_width=True,
            disabled=not (uploaded_file and caption),
            type="primary"
        )
        
        if analyze_button and uploaded_file and caption:
            with st.spinner("🔄 Analyzing content with AI models..."):
                try:
                    engine = load_models()
                    if engine:
                        if "Image" in media_type:
                            image = Image.open(uploaded_file).convert('RGB')
                            result = engine.analyze_image(
                                image, caption, enable_defense,
                                enable_metadata=enable_metadata,
                                enable_source_check=enable_source
                            )
                        else:
                            from pipelines import VideoPipeline
                            pipeline = VideoPipeline()
                            video_data = uploaded_file.read()
                            processed = pipeline.process(video_data)
                            if processed.is_valid:
                                frames = [f.image for f in processed.frames]
                                result = engine.analyze_video(frames, caption, enable_defense)
                            else:
                                st.error(f"Video error: {processed.error_message}")
                                result = None
                        
                        if result:
                            st.session_state.result = result
                except Exception as e:
                    st.error(f"Analysis failed: {str(e)}")
        
        # Quick stats if result exists
        if st.session_state.result:
            result = st.session_state.result
            
            st.markdown("### 📊 Quick Stats")
            
            stat_col1, stat_col2 = st.columns(2)
            with stat_col1:
                st.metric(
                    "AI Image Score",
                    f"{result.evidence.get('ai_score', 0):.0%}"
                )
            with stat_col2:
                st.metric(
                    "CLIP Similarity",
                    f"{result.evidence.get('clip_score', 0):.2f}"
                )
            
            # Show processing time and analysis ID
            if result.processing_time:
                st.caption(f"⏱️ Processed in {result.processing_time:.2f}s | ID: {result.analysis_id}")
            
            # Show language info if translated
            if result.language_info and result.language_info.get("was_translated"):
                st.markdown(f"""
                    <span class="language-badge">
                        🌍 Translated from {result.language_info.get('language_name', 'Unknown')}
                    </span>
                """, unsafe_allow_html=True)
    
    # Results section
    if st.session_state.result:
        result = st.session_state.result
        
        st.markdown("---")
        
        # Verdict
        st.markdown('<div class="section-header">📋 Verdict</div>', unsafe_allow_html=True)
        display_verdict(result.verdict, result.confidence)
        
        # Confidence gauge and modality chart
        col1, col2 = st.columns([1, 1])
        with col1:
            st.plotly_chart(
                create_confidence_gauge(result.confidence),
                use_container_width=True
            )
        with col2:
            st.markdown('<div class="section-header">📊 Trust Analysis</div>', unsafe_allow_html=True)
            if result.modality_scores:
                st.plotly_chart(
                    create_modality_chart(result.modality_scores),
                    use_container_width=True
                )
        
        # Detailed explanation
        st.markdown('<div class="section-header">📋 Detailed Explanation</div>', unsafe_allow_html=True)
        st.markdown(f"""
            <div class="explanation-text">
                {result.explanation}
            </div>
        """, unsafe_allow_html=True)
        
        # Evidence tabs
        st.markdown('<div class="section-header">🔬 Evidence Analysis</div>', unsafe_allow_html=True)
        
        tabs = st.tabs(["🖼️ Image", "📝 Text", "🔗 Cross-Modal", "📅 Context", "📋 Metadata", "🌐 Sources"])
        
        with tabs[0]:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Generated Description:**")
                st.info(result.evidence.get('generated_caption', 'N/A'))
            with col2:
                ai_prob = result.evidence.get('ai_score', 0)
                st.markdown("**AI Generation Probability:**")
                st.progress(ai_prob)
                st.caption(f"{ai_prob:.1%} - {'AI Generated' if ai_prob > 0.7 else 'Likely Real'}")
                
                if result.evidence.get('ensemble_used'):
                    st.caption(f"🤖 Ensemble: {', '.join(result.evidence.get('ensemble_models', []))}")
        
        with tabs[1]:
            text_prob = result.evidence.get('text_ai_score', 0)
            st.markdown("**Caption AI Detection:**")
            st.progress(text_prob)
            st.caption(f"{text_prob:.1%} - {'AI Written' if text_prob > 0.7 else 'Human Written'}")
        
        with tabs[2]:
            clip_score = result.evidence.get('clip_score', 0.5)
            st.markdown("**CLIP Similarity Score:**")
            st.progress(clip_score)
            level = result.evidence.get('consistency_level', 'unknown')
            st.caption(f"Score: {clip_score:.3f} - {level.replace('_', ' ').title()}")
        
        with tabs[3]:
            if result.evidence.get('context_match'):
                st.warning(f"⚠️ **Out-of-Context Detected!**")
                st.markdown(f"**Original Source:** {result.evidence.get('original_source', 'N/A')}")
                st.markdown(f"**Original Date:** {result.evidence.get('original_date', 'N/A')}")
            else:
                st.success("✅ No context issues detected")
        
        with tabs[4]:
            if result.metadata_analysis:
                meta = result.metadata_analysis
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**📷 Camera Info:**")
                    st.write(f"Make: {meta.get('camera_make', 'N/A')}")
                    st.write(f"Model: {meta.get('camera_model', 'N/A')}")
                    st.write(f"Date: {meta.get('creation_date', 'N/A')}")
                with col2:
                    st.markdown("**🔧 Editing Analysis:**")
                    if meta.get('is_edited'):
                        st.warning(f"Edited with: {', '.join(meta.get('editing_software_detected', []))}")
                    else:
                        st.success("No editing software detected")
                    
                    manip_score = meta.get('manipulation_score', 0)
                    st.progress(manip_score, text=f"Manipulation likelihood: {manip_score:.0%}")
                
                if meta.get('is_likely_ai_generated'):
                    st.error("⚠️ AI generation indicators found in metadata!")
            else:
                st.info("Metadata analysis not available")
        
        with tabs[5]:
            if result.source_verification:
                src = result.source_verification
                status = src.get('verification_status', 'unverified')
                
                if status == 'debunked':
                    st.error(f"❌ **DEBUNKED** - This claim has been fact-checked as FALSE")
                elif status == 'verified':
                    st.success(f"✅ **VERIFIED** - This claim has been fact-checked as TRUE")
                elif status == 'disputed':
                    st.warning(f"⚠️ **DISPUTED** - Fact-checkers have mixed opinions")
                else:
                    st.info(f"ℹ️ No fact-checks found for this claim")
                
                if src.get('google_results'):
                    st.markdown("**Related Fact-Checks:**")
                    for fc in src['google_results'][:3]:
                        st.markdown(f"- [{fc.get('title', 'N/A')}]({fc.get('url', '#')}) - {fc.get('publisher', 'N/A')}")
            else:
                st.info("Source verification not available")
        
        # Video timeline
        if result.frame_analysis:
            st.markdown('<div class="section-header">🎬 Video Timeline</div>', unsafe_allow_html=True)
            fig = create_timeline_chart(result.frame_analysis)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
        
        # Counterfactual suggestions
        if result.counterfactual:
            st.markdown('<div class="section-header">💡 Counterfactual Suggestions</div>', unsafe_allow_html=True)
            st.markdown(f"""
                <div class="counterfactual-box">
                    {result.counterfactual}
                </div>
            """, unsafe_allow_html=True)
        
        # Export options
        st.markdown('<div class="section-header">📥 Export Options</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        
        with col1:
            report_data = {
                "analysis_id": result.analysis_id,
                "verdict": result.verdict,
                "confidence": result.confidence,
                "evidence": result.evidence,
                "explanation": result.explanation,
                "modality_scores": result.modality_scores,
                "processing_time": result.processing_time
            }
            st.download_button(
                "📄 Download JSON Report",
                json.dumps(report_data, indent=2, default=str),
                "analysis_report.json",
                "application/json"
            )
        
        with col2:
            st.download_button(
                "📝 Download Text Report",
                result.explanation,
                "analysis_report.txt",
                "text/plain"
            )


def render_batch_page():
    """Render the batch processing page."""
    st.markdown('<div class="section-header">📦 Batch Processing</div>', unsafe_allow_html=True)
    
    st.markdown("""
        <div class="feature-card">
            <h4>🚀 Analyze Multiple Files at Once</h4>
            <p>Upload multiple images and provide a common caption to analyze them all in batch.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Batch upload
    uploaded_files = st.file_uploader(
        "Upload Multiple Images",
        type=['jpg', 'jpeg', 'png', 'webp'],
        accept_multiple_files=True,
        help="Select multiple images for batch analysis"
    )
    
    batch_caption = st.text_area(
        "Common Caption / Claim",
        placeholder="Enter a caption that applies to all images, or leave blank to use filename as caption...",
        max_chars=500
    )
    
    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} files selected**")
        
        # Preview
        with st.expander("📷 Preview Files", expanded=False):
            cols = st.columns(4)
            for i, f in enumerate(uploaded_files[:8]):
                with cols[i % 4]:
                    img = Image.open(f)
                    st.image(img, caption=f.name[:20], use_container_width=True)
    
    if st.button("🚀 Start Batch Analysis", disabled=not uploaded_files, use_container_width=True):
        engine = load_models()
        if engine:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            results = []
            for i, file in enumerate(uploaded_files):
                status_text.text(f"Analyzing {file.name}... ({i+1}/{len(uploaded_files)})")
                
                try:
                    image = Image.open(file).convert('RGB')
                    caption = batch_caption if batch_caption else file.name
                    result = engine.analyze_image(image, caption, send_webhook=False)
                    results.append({
                        "filename": file.name,
                        "result": result
                    })
                except Exception as e:
                    results.append({
                        "filename": file.name,
                        "error": str(e)
                    })
                
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            status_text.text("✅ Batch analysis complete!")
            st.session_state.batch_results = results
    
    # Display batch results
    if st.session_state.batch_results:
        st.markdown('<div class="section-header">📊 Batch Results</div>', unsafe_allow_html=True)
        
        # Summary stats
        verdicts = [r['result'].verdict for r in st.session_state.batch_results if 'result' in r]
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total", len(st.session_state.batch_results))
        with col2:
            st.metric("Real", sum(1 for v in verdicts if v == "REAL"))
        with col3:
            st.metric("Fake", sum(1 for v in verdicts if v == "FAKE"))
        with col4:
            st.metric("Misleading", sum(1 for v in verdicts if v == "MISLEADING"))
        
        # Results table
        for item in st.session_state.batch_results:
            if 'result' in item:
                r = item['result']
                badge_class = f"badge-{r.verdict.lower()}"
                st.markdown(f"""
                    <div class="history-row">
                        <strong>{item['filename']}</strong>
                        <span class="badge {badge_class}" style="float: right;">{r.verdict}</span>
                        <br><small>Confidence: {r.confidence:.0%}</small>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.error(f"❌ {item['filename']}: {item.get('error', 'Unknown error')}")


def render_history_page():
    """Render the history dashboard page."""
    st.markdown('<div class="section-header">📊 Analysis History</div>', unsafe_allow_html=True)
    
    try:
        from utils.database import get_database
        db = get_database()
        
        # Filters
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            verdict_filter = st.selectbox("Verdict", ["All", "REAL", "FAKE", "MISLEADING"])
        with col2:
            media_filter = st.selectbox("Media Type", ["All", "image", "video"])
        with col3:
            days = st.selectbox("Time Period", [7, 30, 90, 365], format_func=lambda x: f"Last {x} days")
        with col4:
            search = st.text_input("Search", placeholder="Search captions...")
        
        # Get history
        filters = {}
        if verdict_filter != "All":
            filters['verdict_filter'] = verdict_filter
        if media_filter != "All":
            filters['media_type_filter'] = media_filter
        if search:
            filters['search_query'] = search
        
        date_from = (datetime.now() - timedelta(days=days)).isoformat()
        filters['date_from'] = date_from
        
        history = db.get_history(limit=100, **filters)
        
        # Statistics
        stats = db.get_statistics(days=days)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Analyses", stats.get('total_analyses', 0))
        with col2:
            st.metric("Fake Rate", f"{stats.get('fake_rate', 0):.1f}%")
        with col3:
            st.metric("Avg Confidence", f"{stats.get('average_confidence', 0):.0%}")
        with col4:
            st.metric("Avg Time", f"{stats.get('average_processing_time', 0):.1f}s")
        
        st.markdown("---")
        
        # History list
        if history:
            for record in history:
                badge_class = f"badge-{record.verdict.lower()}"
                st.markdown(f"""
                    <div class="history-row">
                        <strong>{record.media_type.upper()}</strong> - {record.timestamp[:16]}
                        <span class="badge {badge_class}" style="float: right;">{record.verdict}</span>
                        <br><small>{record.caption[:100]}{'...' if len(record.caption) > 100 else ''}</small>
                        <br><small style="color: #94a3b8;">ID: {record.id} | Confidence: {record.confidence:.0%}</small>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No analysis history found. Start analyzing content to build your history!")
        
        # Export buttons
        st.markdown('<div class="section-header">📥 Export History</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📄 Export as JSON"):
                export_path = Path("history_export.json")
                db.export_to_json(str(export_path), filters)
                st.success(f"Exported to {export_path}")
        with col2:
            if st.button("📊 Export as CSV"):
                export_path = Path("history_export.csv")
                db.export_to_csv(str(export_path), filters)
                st.success(f"Exported to {export_path}")
                
    except Exception as e:
        st.error(f"History not available: {e}")
        st.info("Make sure the database module is properly installed.")


def render_settings_page():
    """Render the settings page with webhook configuration."""
    st.markdown('<div class="section-header">⚙️ Settings</div>', unsafe_allow_html=True)
    
    # Webhook Configuration
    st.markdown("### 🔔 Webhook Notifications")
    
    st.markdown("""
        <div class="feature-card">
            <p>Configure webhooks to receive notifications when analysis completes.</p>
        </div>
    """, unsafe_allow_html=True)
    
    webhook_url = st.text_input(
        "Webhook URL",
        placeholder="https://your-server.com/webhook",
        help="URL to receive POST notifications"
    )
    
    webhook_name = st.text_input(
        "Webhook Name",
        placeholder="My Webhook",
        help="Friendly name for this webhook"
    )
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("➕ Add Webhook", disabled=not webhook_url):
            try:
                from utils.webhooks import get_webhook_manager, WebhookConfig
                wm = get_webhook_manager()
                wm.add_webhook(WebhookConfig(
                    url=webhook_url,
                    name=webhook_name or "Custom Webhook"
                ))
                st.success("Webhook added successfully!")
            except Exception as e:
                st.error(f"Failed to add webhook: {e}")
    
    with col2:
        if st.button("🧪 Test Webhook", disabled=not webhook_url):
            try:
                from utils.webhooks import get_webhook_manager
                wm = get_webhook_manager()
                result = wm.test_webhook(webhook_url)
                if result['success']:
                    st.success(f"✅ Webhook test successful! Status: {result['status_code']}")
                else:
                    st.error(f"❌ Webhook test failed: {result['message']}")
            except Exception as e:
                st.error(f"Test failed: {e}")
    
    # Display configured webhooks
    try:
        from utils.webhooks import get_webhook_manager
        wm = get_webhook_manager()
        webhooks = wm.get_webhooks()
        
        if webhooks:
            st.markdown("### Configured Webhooks")
            for wh in webhooks:
                st.markdown(f"""
                    <div class="history-row">
                        <strong>{wh.get('name', 'Unnamed')}</strong>
                        <span style="color: {'#10b981' if wh.get('enabled') else '#ef4444'}; float: right;">
                            {'✅ Enabled' if wh.get('enabled') else '❌ Disabled'}
                        </span>
                        <br><small>{wh.get('url', 'N/A')}</small>
                    </div>
                """, unsafe_allow_html=True)
    except:
        pass
    
    st.markdown("---")
    
    # Language Settings
    st.markdown("### 🌍 Language Settings")
    
    try:
        from utils.language_support import get_language_support
        ls = get_language_support()
        languages = ls.get_supported_languages()
        
        st.info(f"✅ Multi-language support is active. {len(languages)} languages supported.")
        
        with st.expander("View Supported Languages"):
            cols = st.columns(4)
            for i, (code, name) in enumerate(languages.items()):
                with cols[i % 4]:
                    st.write(f"• {name} ({code})")
    except Exception as e:
        st.warning(f"Language support not available: {e}")


def main():
    """Main application function."""
    initialize_session_state()
    
    # Header
    st.markdown("""
        <div style="text-align: center; padding: 20px 0;">
            <h1 style="font-size: 42px; font-weight: 700; 
                background: linear-gradient(135deg, #10b981 0%, #34d399 50%, #6ee7b7 100%);
                -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                margin-bottom: 8px;">
                🛡️ TruthGuard
            </h1>
            <p style="color: #94a3b8; font-size: 18px;">
                AI-Powered Multi-Modal Misinformation Detection System
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🧭 Navigation")
        
        page = st.radio(
            "Select Page",
            ["🔍 Analyze", "📦 Batch Processing", "📊 History", "⚙️ Settings"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        st.markdown("### 📊 About TruthGuard")
        st.markdown("""
        **Enhanced Features:**
        - 🤖 **Ensemble AI Detection** - SDXL + SwinV2 + ViT
        - 📋 **Metadata Analysis** - EXIF & editing detection
        - 🌐 **Source Verification** - Fact-check integration
        - 📦 **Batch Processing** - Analyze multiple files
        - 📊 **History Dashboard** - Track all analyses
        - 🔔 **Webhooks** - Get notified on completion
        - 🌍 **Multi-language** - 30+ languages supported
        """)
        
        st.markdown("---")
        st.markdown("### 🔧 Tech Stack")
        st.markdown("""
        - **BLIP** - Image captioning
        - **CLIP** - Cross-modal similarity
        - **Ensemble** - Multi-model detection
        - **Gemini 1.5** - Explanations
        """)
        
        st.markdown("---")
        st.caption("v2.0.0 | Built with ❤️ and AI")
    
    # Render selected page
    if "Analyze" in page:
        render_analyze_page()
    elif "Batch" in page:
        render_batch_page()
    elif "History" in page:
        render_history_page()
    elif "Settings" in page:
        render_settings_page()


if __name__ == "__main__":
    main()
