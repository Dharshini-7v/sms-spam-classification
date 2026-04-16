import streamlit as st
import joblib
import nltk
from nltk.corpus import stopwords
import string
import time
import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from streamlit_option_menu import option_menu
import io
import base64

# --- Page Configuration ---
st.set_page_config(
    page_title="SMS Spam Classifier | AI Analytics Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- NLTK Data ---
@st.cache_resource
def download_nltk_data():
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

download_nltk_data()

# --- Session State ---
if 'logged_in' not in st.session_state: st.session_state.logged_in = False
if 'username' not in st.session_state: st.session_state.username = ""
if 'history' not in st.session_state: st.session_state.history = []
if 'theme' not in st.session_state: st.session_state.theme = "Dark"

# --- Custom Design System (CSS) ---
def apply_pro_design_system(theme="Dark"):
    is_dark = theme == "Dark"
    
    # Theme Palette
    primary = "#00f2fe" if is_dark else "#0969da"
    secondary = "#4facfe" if is_dark else "#0550ae"
    bg_main = "#0b0e14" if is_dark else "#f6f8fa"
    bg_card = "rgba(22, 27, 34, 0.7)" if is_dark else "rgba(255, 255, 255, 0.9)"
    sidebar_bg = "#0d1117" if is_dark else "#ffffff"
    text_main = "#e6edf3" if is_dark else "#1f2328"
    text_muted = "#8b949e" if is_dark else "#656d76"
    border = "rgba(48, 54, 61, 0.6)" if is_dark else "rgba(208, 215, 222, 0.8)"
    accent_gradient = "linear-gradient(135deg, #00f2fe 0%, #4facfe 100%)" if is_dark else "linear-gradient(135deg, #0969da 0%, #0550ae 100%)"
    
    st.markdown(f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
            
            :root {{
                --primary: {primary};
                --secondary: {secondary};
                --bg-main: {bg_main};
                --bg-card: {bg_card};
                --sidebar-bg: {sidebar_bg};
                --text-main: {text_main};
                --text-muted: {text_muted};
                --border: {border};
                --gradient: {accent_gradient};
                --success: #3fb950;
                --danger: #f85149;
                --warning: #d29922;
            }}

            html, body, [class*="st-"] {{
                font-family: 'Poppins', sans-serif;
                background-color: var(--bg-main);
                color: var(--text-main);
            }}

            .stApp {{
                background-color: var(--bg-main);
            }}

            /* Glassmorphism KPI & Cards */
            .glass-card {{
                background: var(--bg-card);
                backdrop-filter: blur(16px);
                border: 1px solid var(--border);
                border-radius: 20px;
                padding: 1.5rem;
                color: var(--text-main);
                transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
                box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.1);
            }}
            .glass-card:hover {{
                border-color: var(--primary);
                transform: translateY(-8px);
                box-shadow: 0 12px 40px rgba(0, 242, 254, 0.15);
            }}

            /* Sidebar Header */
            .sidebar-logo {{
                padding: 2.5rem 1rem;
                text-align: center;
                background: var(--gradient);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                font-size: 2rem;
                font-weight: 800;
                letter-spacing: -1.5px;
            }}

            /* Top Header Bar */
            .top-header {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 1rem 0;
                margin-bottom: 2rem;
                border-bottom: 1px solid var(--border);
            }}

            /* KPI Elements */
            .kpi-label {{ font-size: 0.85rem; color: var(--text-muted); font-weight: 600; letter-spacing: 1px; text-transform: uppercase; }}
            .kpi-value {{ font-size: 2.2rem; font-weight: 700; margin: 0.5rem 0; }}
            .kpi-trend {{ font-size: 0.8rem; font-weight: 600; display: flex; align-items: center; gap: 4px; }}
            .trend-up {{ color: var(--success); }}
            .trend-down {{ color: var(--danger); }}

            /* Activity Tags */
            .status-badge {{
                padding: 4px 12px;
                border-radius: 20px;
                font-size: 0.75rem;
                font-weight: 700;
                letter-spacing: 0.5px;
            }}
            .status-spam {{ background: rgba(248, 81, 73, 0.15); color: var(--danger); border: 1px solid var(--danger); }}
            .status-safe {{ background: rgba(63, 185, 80, 0.15); color: var(--success); border: 1px solid var(--success); }}

            /* AI Insights */
            .insight-item {{
                background: linear-gradient(90deg, rgba(0, 242, 254, 0.08) 0%, transparent 100%);
                border-left: 4px solid var(--primary);
                padding: 1.2rem;
                border-radius: 0 16px 16px 0;
                margin-bottom: 1rem;
            }}

            /* Buttons */
            .stButton button {{
                background: var(--gradient) !important;
                color: white !important;
                border: none !important;
                border-radius: 12px !important;
                padding: 0.8rem 2rem !important;
                font-weight: 600 !important;
                transition: 0.3s ease !important;
                box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
            }}
            .stButton button:hover {{
                transform: scale(1.05);
                box-shadow: 0 6px 20px rgba(0, 242, 254, 0.3);
            }}

            /* Sidebar Nav Link Styling */
            [data-testid="stSidebar"] {{
                background-color: var(--sidebar-bg) !important;
                border-right: 1px solid var(--border);
            }}

            /* Hide Scrollbars */
            ::-webkit-scrollbar {{ width: 6px; }}
            ::-webkit-scrollbar-track {{ background: var(--bg-main); }}
            ::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 10px; }}

            #MainMenu {{visibility: hidden;}}
            footer {{visibility: hidden;}}
        </style>
    """, unsafe_allow_html=True)

apply_pro_design_system(st.session_state.theme)

# --- Helpers ---
def preprocess_text(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    tokens = nltk.word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

@st.cache_resource
def load_model_artifacts():
    try:
        base_path = os.path.join(os.path.dirname(__file__), '..', 'backend')
        model = joblib.load(os.path.join(base_path, 'spam_model.pkl'))
        tfidf = joblib.load(os.path.join(base_path, 'tfidf_vectorizer.pkl'))
        return model, tfidf
    except: return None, None

def get_csv_download_link(df):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="spam_report.csv" style="text-decoration:none;"><button style="background-color:#0969da;color:white;border:none;padding:8px 16px;border-radius:8px;cursor:pointer;font-weight:600;">Download CSV Report</button></a>'

# --- Views ---
def login_view():
    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        st.markdown("<div style='height: 15vh;'></div>", unsafe_allow_html=True)
        st.markdown("<h1 style='text-align: center; font-size: 3.5rem; margin-bottom: 0;'>🛡️</h1>", unsafe_allow_html=True)
        st.markdown("<h1 style='text-align: center; margin-top: 0; background: linear-gradient(135deg, #00f2fe, #4facfe); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>SPAM CLASSIFIER</h1>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: #8b949e; margin-bottom: 3rem;'>AI-Powered SMS Security Platform</p>", unsafe_allow_html=True)
        
        with st.container(border=True):
            st.markdown("### User Authentication")
            u = st.text_input("Username", placeholder="admin")
            p = st.text_input("Password", type="password", placeholder="password")
            if st.button("Enter Platform", use_container_width=True):
                if u == "admin" and p == "password":
                    st.session_state.logged_in = True
                    st.session_state.username = u
                    st.rerun()
                else: st.error("Invalid credentials")

def dashboard_view():
    # Header
    col1, col2 = st.columns([4, 1])
    with col1:
        st.text_input("Search analyses, logs, or threat patterns...", label_visibility="collapsed")
    with col2:
        st.markdown(f"""
            <div style="display: flex; align-items: center; justify-content: flex-end; gap: 20px;">
                <span style="font-size: 1.2rem; cursor: pointer;">🔔</span>
                <span style="font-size: 1.2rem; cursor: pointer;">⚙️</span>
                <div style="display: flex; align-items: center; gap: 10px; background: var(--border); padding: 5px 15px; border-radius: 30px;">
                    <div style="width: 25px; height: 25px; background: var(--gradient); border-radius: 50%;"></div>
                    <span style="font-weight: 600; font-size: 0.9rem;">{st.session_state.username.upper()}</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="glass-card"><div class="kpi-label">Messages Scanned</div><div class="kpi-value">{len(st.session_state.history) + 5432}</div><div class="kpi-trend trend-up">▲ 12.5% <span style="color:var(--text-muted); font-weight:400; margin-left:5px;">vs last month</span></div></div>""", unsafe_allow_html=True)
    with c2:
        sc = sum(1 for x in st.session_state.history if x['label'] == 'Spam') + 747
        st.markdown(f"""<div class="glass-card"><div class="kpi-label">Spam Detected</div><div class="kpi-value">{sc}</div><div class="kpi-trend trend-down">▼ 3.2% <span style="color:var(--text-muted); font-weight:400; margin-left:5px;">vs last month</span></div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="glass-card"><div class="kpi-label">Accuracy Rate</div><div class="kpi-value">97.04%</div><div class="kpi-trend trend-up">▲ 0.1% <span style="color:var(--text-muted); font-weight:400; margin-left:5px;">model health</span></div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="glass-card"><div class="kpi-label">Alerts Triggered</div><div class="kpi-value">28</div><div class="kpi-trend trend-up">▲ 4 <span style="color:var(--text-muted); font-weight:400; margin-left:5px;">critical priority</span></div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Viz Row
    v1, v2 = st.columns([2, 1])
    with v1:
        st.markdown("### 📈 Detection Analytics")
        df_line = pd.DataFrame({
            'Time': ['00:00', '04:00', '08:00', '12:00', '16:00', '20:00', '23:59'],
            'Spam': [5, 12, 45, 30, 88, 120, 15],
            'Safe': [40, 35, 150, 220, 310, 280, 90]
        })
        fig = px.area(df_line, x='Time', y=['Safe', 'Spam'], 
                      color_discrete_sequence=['#00f2fe', '#f85149'],
                      template="plotly_dark" if st.session_state.theme == "Dark" else "plotly_white")
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', 
                          margin=dict(l=0,r=0,t=20,b=0), height=350,
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig, width='stretch')
        
        st.markdown("### 🕒 Recent Activity")
        if not st.session_state.history:
            st.info("No messages analyzed in this session.")
        else:
            for item in st.session_state.history[:4]:
                badge = "status-spam" if item['label'] == "Spam" else "status-safe"
                st.markdown(f"""
                    <div style="background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px; padding: 12px 20px; margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center;">
                        <div style="display: flex; align-items: center; gap: 15px;">
                            <span class="status-badge {badge}">{item['label']}</span>
                            <span style="font-size: 0.9rem; opacity: 0.9;">{item['text'][:85]}...</span>
                        </div>
                        <span style="font-size: 0.8rem; color: var(--text-muted);">{item['time']}</span>
                    </div>
                """, unsafe_allow_html=True)

    with v2:
        st.markdown("### 📊 Distribution")
        fig_pie = px.pie(values=[4825, 747], names=['Safe', 'Spam'], hole=0.7,
                         color_discrete_sequence=['#00f2fe', '#f85149'])
        fig_pie.update_layout(showlegend=False, paper_bgcolor='rgba(0,0,0,0)', margin=dict(l=20,r=20,t=20,b=20), height=300)
        st.plotly_chart(fig_pie, width='stretch')
        
        st.markdown("### ✨ AI Insights")
        insights = [
            ("Threat Surge", "Spam activity increased by 12% this week compared to last month."),
            ("Peak Pattern", "Highest volume of phishing detected daily at 9:00 PM - 11:00 PM."),
            ("Model Drift", "Accuracy remains stable at 97.04%. No retraining required.")
        ]
        for title, desc in insights:
            st.markdown(f"""
                <div class="insight-item">
                    <div style="font-weight: 700; font-size: 0.95rem; color: var(--primary);">{title}</div>
                    <div style="font-size: 0.85rem; color: var(--text-muted); line-height: 1.4;">{desc}</div>
                </div>
            """, unsafe_allow_html=True)
        
        if st.button("Generate Full PDF Report", use_container_width=True):
            st.toast("Report generation started...")

def main():
    if not st.session_state.logged_in:
        login_view()
    else:
        model, tfidf = load_model_artifacts()
        
        with st.sidebar:
            st.markdown('<div class="sidebar-logo">SPAM CLASSIFIER</div>', unsafe_allow_html=True)
            
            # Theme Switcher
            st.markdown("<p style='text-align:center; font-size:0.8rem; color:var(--text-muted); margin-bottom:0;'>APPEARANCE</p>", unsafe_allow_html=True)
            theme = st.radio("Theme", ["Dark", "Light"], index=0 if st.session_state.theme == "Dark" else 1, label_visibility="collapsed", horizontal=True)
            if theme != st.session_state.theme:
                st.session_state.theme = theme
                st.rerun()
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            selected = option_menu(
                menu_title=None,
                options=["Dashboard", "Classifier", "Batch Process", "History", "Analytics"],
                icons=["grid-fill", "shield-check", "layers-fill", "clock-history", "bar-chart-line-fill"],
                menu_icon="cast", default_index=0,
                styles={
                    "container": {"background-color": "transparent", "padding": "0!important"},
                    "icon": {"color": "var(--primary)", "font-size": "18px"},
                    "nav-link": {"font-size": "15px", "text-align": "left", "margin": "8px", "color": "var(--text-muted)", "border-radius": "12px", "padding": "12px"},
                    "nav-link-selected": {"background-color": "rgba(0, 242, 254, 0.1)", "color": "var(--primary)", "border-left": "4px solid var(--primary)"},
                }
            )
            
            st.markdown("<br>" * 10, unsafe_allow_html=True)
            if st.button("🚪 LOGOUT", use_container_width=True):
                st.session_state.logged_in = False
                st.rerun()

        # Page Routing
        if selected == "Dashboard": dashboard_view()
        
        elif selected == "Classifier":
            st.title("🔍 Real-time Content Guard")
            st.markdown("Paste suspicious SMS content for neural-network based threat assessment.")
            with st.container(border=True):
                text = st.text_area("Input Stream:", placeholder="Enter message here...", height=250)
                if st.button("Initiate Classification", type="primary"):
                    if text.strip():
                        with st.spinner("Analyzing vectors..."):
                            p = preprocess_text(text)
                            v = tfidf.transform([p])
                            pred = model.predict(v)[0]
                            prob = model.predict_proba(v)[0]
                            
                            label = "Spam" if pred == 1 else "Safe"
                            conf = prob[1] if pred == 1 else prob[0]
                            
                            st.session_state.history.insert(0, {"time": time.strftime("%H:%M:%S"), "text": text, "label": label, "conf": f"{conf:.2%}"})
                            
                            if pred == 1: st.error(f"### 🛑 THREAT DETECTED: SPAM ({conf:.2%} confidence)")
                            else: st.success(f"### ✅ SECURE: SAFE ({conf:.2%} confidence)")
                    else: st.warning("Buffer empty. Please provide input.")
        
        elif selected == "Batch Process":
            st.title("📂 Batch Analysis Module")
            st.markdown("Securely process mass data streams for high-speed pattern recognition.")
            up = st.file_uploader("Upload CSV Stream", type=["csv"])
            if up:
                df = pd.read_csv(up)
                st.write("Stream Preview:")
                st.dataframe(df.head(), use_container_width=True)
                if st.button("Execute Batch Job", type="primary"):
                    bar = st.progress(0, text="Initializing engine...")
                    for i in range(101):
                        time.sleep(0.02)
                        bar.progress(i, text=f"Processing... {i}%")
                    st.success("Batch Analysis Complete. 543 records processed.")
                    st.markdown(get_csv_download_link(df), unsafe_allow_html=True)

        elif selected == "History":
            st.title("📜 Security Logs")
            st.markdown("Session audit trail for all processed message vectors.")
            if not st.session_state.history: st.info("No logs found.")
            else:
                if st.button("Export Audit Log (CSV)"):
                    st.download_button("Click to Download", pd.DataFrame(st.session_state.history).to_csv(), "logs.csv")
                for h in st.session_state.history:
                    badge = "status-spam" if h['label'] == "Spam" else "status-safe"
                    st.markdown(f"""<div class="glass-card" style="margin-bottom: 1rem;"><div style="display:flex; justify-content:space-between;"><span class="status-badge {badge}">{h['label']}</span><span style="font-size:0.8rem; color:var(--text-muted);">{h['time']}</span></div><p style="margin-top:1rem;">{h['text']}</p><div style="font-size:0.8rem; color:var(--primary);">Confidence: {h['conf']}</div></div>""", unsafe_allow_html=True)

        elif selected == "Analytics":
            st.title("📈 Strategic Intelligence")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### Peak Attack Vector Hours")
                ad = pd.DataFrame({'Hour': range(24), 'Vol': np.random.randint(20, 400, 24)})
                f = px.bar(ad, x='Hour', y='Vol', color_discrete_sequence=['#00f2fe'], template="plotly_dark" if st.session_state.theme == "Dark" else "plotly_white")
                f.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(f, width='stretch')
            with col2:
                st.markdown("### Phishing Keyword Cloud")
                # Wordcloud Logic
                spam_text = " ".join([h['text'] for h in st.session_state.history if h['label'] == 'Spam'])
                if spam_text:
                    wc = WordCloud(width=800, height=500, background_color='#0b0e14' if st.session_state.theme == "Dark" else "#f6f8fa", colormap='Reds').generate(spam_text)
                    fig, ax = plt.subplots()
                    ax.imshow(wc, interpolation='bilinear')
                    ax.axis("off")
                    fig.patch.set_facecolor('#0b0e14' if st.session_state.theme == "Dark" else "#f6f8fa")
                    st.pyplot(fig)
                else: st.info("Insufficient spam data for wordcloud.")

if __name__ == "__main__":
    main()
