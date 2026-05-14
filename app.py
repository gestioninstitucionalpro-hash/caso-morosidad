import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib, io, base64
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Image as RLImage
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

# ── Navegación ───────────────────────────────────────────────────────────────
if st.query_params.get("page") == "simulador":
    st.session_state["pagina"] = "simulador"
elif st.query_params.get("page") == "landing":
    st.session_state["pagina"] = "landing"
if "pagina" not in st.session_state:
    st.session_state["pagina"] = "landing"

EN_SIMULADOR = st.session_state["pagina"] == "simulador"

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Simulador Riesgo Crediticio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded" if EN_SIMULADOR else "collapsed",
)

# ── Video ────────────────────────────────────────────────────────────────────
@st.cache_data
def load_video():
    with open("ANIMACION.mp4", "rb") as f:
        return base64.b64encode(f.read()).decode()

# ── Modelo ───────────────────────────────────────────────────────────────────
@st.cache_resource
def cargar_modelo():
    obj = joblib.load("modelo_random_forest_riesgo_crediticio_SIMPLE.pkl")
    return obj["pipeline"], obj["class_definition"], obj["metrics"]

# ════════════════════════════════════════════════════════════════════════════
# CSS — separado por página para no interferir
# ════════════════════════════════════════════════════════════════════════════
BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [data-testid="stAppViewContainer"], .main {
    background: #020617 !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    color: #F8FAFC !important;
}
header[data-testid="stHeader"] { display: none !important; }
.block-container { padding: 2rem 3rem !important; max-width: 100% !important; }
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-thumb { background: #1E293B; border-radius: 4px; }
</style>
"""

LANDING_CSS = """
<style>
/* En landing: ocultar sidebar completamente */
[data-testid="stSidebar"] { display: none !important; }
[data-testid="stSidebarCollapseButton"] { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }
.block-container { padding: 0 !important; }

.video-bg {
    position: fixed; top:0; left:0; width:100%; height:100%;
    object-fit: cover; z-index:0; opacity:.42;
    filter: brightness(.6) saturate(1.3);
}
.overlay {
    position: fixed; top:0; left:0; width:100%; height:100%; z-index:1;
    background: linear-gradient(180deg,rgba(2,6,23,.5) 0%,rgba(2,6,23,.3) 40%,rgba(2,6,23,.85) 100%);
}
.landing-content {
    position: fixed; top:50%; left:50%; transform:translate(-50%,-52%);
    z-index: 2; text-align:center; width:90%; max-width:820px;
}
.chip {
    display:inline-block; background:rgba(59,130,246,.15);
    border:1px solid rgba(59,130,246,.35); color:#60A5FA;
    font-size:.72rem; font-weight:700; letter-spacing:.18em;
    text-transform:uppercase; padding:.35rem 1rem; border-radius:999px;
    margin-bottom:1.6rem;
}
.l-title {
    font-size:clamp(2.4rem,5vw,4.2rem); font-weight:700;
    line-height:1.08; letter-spacing:-.03em; color:#F8FAFC; margin-bottom:.6rem;
}
.l-title .accent {
    background:linear-gradient(135deg,#3B82F6,#06B6D4,#8B5CF6);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
.l-sub { font-size:1rem; font-weight:300; color:#94A3B8; font-style:italic; margin-bottom:2rem; }
.pills { display:flex; justify-content:center; flex-wrap:wrap; gap:.5rem; margin-bottom:2rem; }
.pill { background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.1);
        color:#CBD5E0; font-size:.73rem; padding:.35rem .85rem; border-radius:7px; }
.pill.b { border-color:rgba(59,130,246,.35); color:#93C5FD; }
.pill.g { border-color:rgba(34,197,94,.35);  color:#86EFAC; }
.pill.p { border-color:rgba(139,92,246,.35); color:#C4B5FD; }
.pill.c { border-color:rgba(6,182,212,.35);  color:#67E8F9; }
.stats { display:flex; justify-content:center; gap:2.5rem; margin-bottom:2.5rem; }
.sv { font-size:1.7rem; font-weight:700; font-family:'IBM Plex Mono',monospace; color:#F8FAFC; }
.sv span { font-size:1rem; color:#3B82F6; }
.sl { font-size:.66rem; color:#64748B; letter-spacing:.08em; text-transform:uppercase; margin-top:.2rem; }
.sdiv { width:1px; background:rgba(255,255,255,.08); }

/* Botón entrar — fijo arriba derecha, puro HTML */
.enter-btn {
    position: fixed; top:1rem; right:1.5rem; z-index:9999;
    background: rgba(29,78,216,.9); color:#fff; text-decoration:none;
    font-family:'IBM Plex Sans',sans-serif; font-weight:700;
    font-size:.83rem; letter-spacing:.06em;
    padding:.52rem 1.3rem; border-radius:9px;
    border:1px solid rgba(99,155,255,.4);
    box-shadow:0 0 22px rgba(59,130,246,.45);
    backdrop-filter:blur(8px); transition:all .2s;
}
.enter-btn:hover { background:rgba(59,130,246,.95); box-shadow:0 0 38px rgba(59,130,246,.65); }
</style>
"""

SIMULADOR_CSS = """
<style>
/* Sidebar oscuro y funcional */
[data-testid="stSidebar"] {
    background: #060E1F !important;
    border-right: 1px solid rgba(59,130,246,0.15) !important;
    min-width: 280px !important;
}

/* Ocultar botón de colapsar — sidebar siempre visible */
[data-testid="stSidebarCollapseButton"] { display: none !important; }
[data-testid="collapsedControl"]        { display: none !important; }

/* Sidebar labels */
[data-testid="stSidebar"] label { color: #64748B !important; font-size: .77rem !important; }

/* Inputs oscuros en sidebar */
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea {
    background: #0F172A !important;
    color: #E2E8F0 !important;
    border: 1px solid #1E293B !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] input::placeholder { color: #2D3F55 !important; }

/* Selectbox oscuro */
[data-testid="stSidebar"] [data-baseweb="select"] > div:first-child {
    background: #0F172A !important;
    border: 1px solid #1E293B !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] span { color: #E2E8F0 !important; }

/* Dropdown list */
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="menu"] ul {
    background: #0F172A !important;
    border: 1px solid #1E293B !important;
}
[data-baseweb="menu"] li, [role="option"] { background: #0F172A !important; color: #CBD5E0 !important; }
[data-baseweb="menu"] li:hover, [role="option"]:hover { background: #1E293B !important; }

/* Botón CALCULAR */
[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg,#1D4ED8,#3B82F6) !important;
    color: #fff !important; border: none !important; border-radius: 10px !important;
    font-weight: 700 !important; font-size: .88rem !important;
    box-shadow: 0 0 22px rgba(59,130,246,.35) !important;
}

/* Expanders */
[data-testid="stExpander"] { background: #0F172A !important; border: 1px solid #1E293B !important; border-radius: 10px !important; }
[data-testid="stExpander"] summary { background: #0F172A !important; color: #94A3B8 !important; }

/* Input nombre cliente */
[data-testid="stMainBlockContainer"] .stTextInput input {
    background: #0A1020 !important; color: #F8FAFC !important;
    border: 1px solid rgba(59,130,246,.3) !important; border-radius: 10px !important;
}
[data-testid="stMainBlockContainer"] .stTextInput input::placeholder { color: #334155 !important; }
[data-testid="stMainBlockContainer"] .stTextInput label {
    color: #3B82F6 !important; font-size: .68rem !important;
    font-weight: 700 !important; letter-spacing: .12em !important;
    text-transform: uppercase !important;
}

/* Header app */
.app-hdr {
    display:flex; align-items:center; justify-content:space-between;
    padding:1rem 1.4rem; margin-bottom:1.2rem;
    background:linear-gradient(135deg,#0F172A,#0A1628);
    border:1px solid rgba(59,130,246,.14); border-radius:14px;
}
.hdr-icon {
    width:42px; height:42px; background:linear-gradient(135deg,#1D4ED8,#3B82F6);
    border-radius:10px; display:flex; align-items:center; justify-content:center;
    font-size:1.2rem; box-shadow:0 0 18px rgba(59,130,246,.4); margin-right:.9rem;
}
.hdr-title { color:#F8FAFC; font-size:1.1rem; font-weight:700; }
.hdr-sub   { color:#475569; font-size:.7rem; letter-spacing:.05em; }
.hdr-date  { color:#64748B; font-size:.75rem; font-family:'IBM Plex Mono',monospace; text-align:right; }
.hdr-badge {
    display:inline-block; background:rgba(34,197,94,.12); color:#22C55E;
    border:1px solid rgba(34,197,94,.25); border-radius:6px;
    padding:.12rem .55rem; font-size:.65rem; font-weight:700; letter-spacing:.07em;
}

/* Client box */
.client-box {
    background:#0A1020; border:1px solid rgba(59,130,246,.18);
    border-radius:12px; padding:.9rem 1.3rem; margin-bottom:1rem;
}
.client-lbl   { color:#3B82F6; font-size:.65rem; font-weight:700; text-transform:uppercase; letter-spacing:.12em; }
.client-name  { color:#F8FAFC; font-size:1.4rem; font-weight:700; }
.client-empty { color:#1E293B; font-style:italic; }

/* Gauge card */
.gauge-card { background:#070F1E; border:1px solid rgba(255,255,255,.06); border-radius:16px; padding:.8rem; }

/* Result */
.result-wrap { border-radius:14px; padding:1.2rem 1.4rem; text-align:center; margin-top:.7rem; border:1px solid rgba(255,255,255,.06); }
.result-wrap.m { background:linear-gradient(135deg,rgba(127,29,29,.45),rgba(69,10,10,.25)); box-shadow:0 0 30px rgba(239,68,68,.14); }
.result-wrap.n { background:linear-gradient(135deg,rgba(20,83,45,.45),rgba(5,46,22,.25));  box-shadow:0 0 30px rgba(34,197,94,.14); }
.res-lbl   { color:#475569; font-size:.65rem; text-transform:uppercase; letter-spacing:.12em; margin-bottom:.4rem; }
.res-badge { display:inline-block; padding:.35rem 1.4rem; border-radius:999px; font-size:1rem; font-weight:700; letter-spacing:.08em; }
.bm { background:rgba(239,68,68,.18); color:#FCA5A5; border:1px solid rgba(239,68,68,.38); box-shadow:0 0 18px rgba(239,68,68,.22); }
.bn { background:rgba(34,197,94,.18);  color:#86EFAC; border:1px solid rgba(34,197,94,.38);  box-shadow:0 0 18px rgba(34,197,94,.22); }
.res-sub { color:#334155; font-size:.7rem; margin-top:.4rem; font-family:'IBM Plex Mono',monospace; }

/* KPI */
.kpi-row { display:flex; gap:.7rem; margin:.7rem 0; }
.kpi { flex:1; border-radius:12px; padding:.85rem 1rem; background:#0A1020; border:1px solid rgba(255,255,255,.06); text-align:center; }
.kpi.g { border-left:3px solid #22C55E; } .kpi.r { border-left:3px solid #EF4444; } .kpi.b { border-left:3px solid #3B82F6; }
.kv { font-size:1.45rem; font-weight:700; font-family:'IBM Plex Mono',monospace; }
.kl { font-size:.62rem; color:#475569; text-transform:uppercase; letter-spacing:.08em; margin-top:.1rem; }

/* Divider */
.dv { height:1px; background:linear-gradient(to right,rgba(59,130,246,.3),rgba(139,92,246,.15),transparent); border:none; margin:.8rem 0 1rem; }

/* Section label */
.slbl { color:#3B82F6; font-size:.65rem; font-weight:700; text-transform:uppercase; letter-spacing:.14em; margin:.9rem 0 .35rem; }

/* Download btn */
.stDownloadButton > button {
    background: #070F1E !important; color: #F8FAFC !important;
    border: 1px solid rgba(255,255,255,.14) !important; border-radius: 10px !important;
    font-weight: 600 !important; width: 100% !important;
}
.stDownloadButton > button:hover { background: #F8FAFC !important; color: #020617 !important; }
</style>
"""

# ════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════
def make_gauge(p):
    pct = round(p * 100, 2)
    col = "#22C55E" if pct < 33 else ("#EAB308" if pct < 66 else "#EF4444")
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=pct,
        number={"suffix":"%","font":{"size":50,"color":col,"family":"IBM Plex Mono"},"valueformat":".1f"},
        title={"text":"PROBABILIDAD DE MORA · 90 DÍAS","font":{"size":10,"color":"#334155"}},
        gauge={
            "axis":{"range":[0,100],"tickwidth":1,"tickcolor":"#1E293B","tickfont":{"color":"#1E293B","size":9},"dtick":25},
            "bar":{"color":col,"thickness":.16}, "bgcolor":"rgba(0,0,0,0)", "borderwidth":0,
            "steps":[{"range":[0,33],"color":"rgba(34,197,94,.1)"},{"range":[33,66],"color":"rgba(234,179,8,.1)"},{"range":[66,100],"color":"rgba(239,68,68,.1)"}],
            "threshold":{"line":{"color":col,"width":5},"thickness":.88,"value":pct},
        },
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(l=40,r=40,t=55,b=10),height=300)
    return fig

def make_bars(pn, ps):
    fig = go.Figure()
    for cat,val,col in [("No Moroso",pn*100,"#22C55E"),("Moroso",ps*100,"#EF4444")]:
        fig.add_trace(go.Bar(x=[cat],y=[val],marker_color=col,width=.35,opacity=.85,
                             text=[f"{val:.1f}%"],textposition="outside",
                             textfont={"color":col,"size":15,"family":"IBM Plex Mono"}))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      showlegend=False,margin=dict(l=5,r=5,t=12,b=5),height=200,
                      yaxis=dict(range=[0,120],showgrid=False,zeroline=False,showticklabels=False),
                      xaxis=dict(tickfont={"color":"#94A3B8","size":12},showline=False),bargap=.5)
    return fig

def generar_pdf(nombre, pm, pn, es_m, datos, gauge_png):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf,pagesize=A4,leftMargin=2*cm,rightMargin=2*cm,topMargin=2*cm,bottomMargin=2*cm)
    SRF=colors.HexColor("#0F172A"); DARK=colors.HexColor("#0B1120"); BL=colors.HexColor("#3B82F6")
    GR=colors.HexColor("#22C55E"); RD=colors.HexColor("#EF4444"); GY=colors.HexColor("#94A3B8"); LT=colors.HexColor("#F8FAFC"); SB=colors.HexColor("#1E293B")
    rc=RD if es_m else GR; rl="MOROSO" if es_m else "NO MOROSO"
    def ps(n,**k): return ParagraphStyle(n,**k)
    ST=ps("T",fontSize=18,textColor=LT,fontName="Helvetica-Bold",leading=22,alignment=TA_LEFT)
    SS=ps("S",fontSize=8,textColor=GY,fontName="Helvetica",leading=12,alignment=TA_LEFT)
    SL=ps("L",fontSize=7,textColor=BL,fontName="Helvetica-Bold",leading=10,alignment=TA_LEFT)
    SV=ps("V",fontSize=13,textColor=LT,fontName="Helvetica-Bold",leading=16,alignment=TA_LEFT)
    SR=ps("R",fontSize=14,textColor=rc,fontName="Helvetica-Bold",leading=18,alignment=TA_LEFT)
    STH=ps("TH",fontSize=7,textColor=GY,fontName="Helvetica-Bold",leading=10,alignment=TA_LEFT)
    STD=ps("TD",fontSize=8,textColor=LT,fontName="Helvetica",leading=11,alignment=TA_LEFT)
    SF=ps("F",fontSize=7,textColor=GY,fontName="Helvetica",leading=10,alignment=TA_CENTER)
    now=datetime.now(); fe=now.strftime("%d/%m/%Y"); ho=now.strftime("%H:%M")
    story=[]
    h=Table([[Paragraph("SIMULADOR DE RIESGO CREDITICIO",ST),
              Paragraph(f"<font color='#64748B'>Fecha:</font> {fe}  <font color='#64748B'>Hora:</font> {ho}<br/><font color='#64748B'>Modelo:</font> Random Forest · sklearn 1.6.1",SS)]],colWidths=["55%","45%"])
    h.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),SRF),("TOPPADDING",(0,0),(-1,-1),14),("BOTTOMPADDING",(0,0),(-1,-1),14),("LEFTPADDING",(0,0),(-1,-1),16),("RIGHTPADDING",(0,0),(-1,-1),16),("VALIGN",(0,0),(-1,-1),"MIDDLE")]))
    story+=[h,Spacer(1,.3*cm),HRFlowable(width="100%",thickness=1,color=BL,spaceAfter=8)]
    c=Table([[Paragraph("CLIENTE",SL),Paragraph("CLASIFICACIÓN",SL),Paragraph("PROB. MORA",SL),Paragraph("PROB. NO MORA",SL)],
             [Paragraph(nombre or "—",SV),Paragraph(rl,SR),
              Paragraph(f"{pm*100:.1f}%",ps("PM",fontSize=13,textColor=RD,fontName="Helvetica-Bold",leading=16,alignment=TA_LEFT)),
              Paragraph(f"{pn*100:.1f}%",ps("PN",fontSize=13,textColor=GR,fontName="Helvetica-Bold",leading=16,alignment=TA_LEFT))]],
            colWidths=["35%","25%","20%","20%"])
    c.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),SRF),("TOPPADDING",(0,0),(-1,-1),10),("BOTTOMPADDING",(0,0),(-1,-1),10),("LEFTPADDING",(0,0),(-1,-1),14),("RIGHTPADDING",(0,0),(-1,-1),14),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story+=[c,Spacer(1,.25*cm),HRFlowable(width="100%",thickness=.5,color=SB,spaceAfter=6)]
    if gauge_png:
        img=RLImage(io.BytesIO(gauge_png),width=12*cm,height=7*cm)
        it=Table([[img]],colWidths=["100%"])
        it.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),SRF),("ALIGN",(0,0),(-1,-1),"CENTER"),("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8)]))
        story+=[it,Spacer(1,.25*cm)]
    story+=[HRFlowable(width="100%",thickness=.5,color=SB,spaceAfter=6),Paragraph("DATOS INGRESADOS AL MODELO",SL),Spacer(1,.1*cm)]
    filas=[(str(k),str(v)) for k,v in datos.T[0].items()]
    mid=(len(filas)+1)//2; ca,cb=filas[:mid],filas[mid:]
    td=[[Paragraph("VARIABLE",STH),Paragraph("VALOR",STH),Paragraph("VARIABLE",STH),Paragraph("VALOR",STH)]]
    for i in range(max(len(ca),len(cb))):
        a=ca[i] if i<len(ca) else ("",""); b=cb[i] if i<len(cb) else ("","")
        td.append([Paragraph(a[0],STD),Paragraph(a[1],STD),Paragraph(b[0],STD),Paragraph(b[1],STD)])
    dt=Table(td,colWidths=["28%","22%","28%","22%"])
    ts=[("BACKGROUND",(0,0),(-1,0),DARK),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),8),("LINEBELOW",(0,0),(-1,0),.5,BL),("LINEBEFORE",(2,0),(2,-1),.5,SB),("VALIGN",(0,0),(-1,-1),"MIDDLE")]
    for i in range(1,len(td)): ts.append(("BACKGROUND",(0,i),(-1,i),SRF if i%2!=0 else DARK))
    dt.setStyle(TableStyle(ts)); story.append(dt)
    story+=[Spacer(1,.4*cm),HRFlowable(width="100%",thickness=.5,color=SB,spaceAfter=6),
            Paragraph(f"Reporte generado el {fe} a las {ho} · Fundamentos de BI · Uso interno y confidencial.",SF)]
    doc.build(story); return buf.getvalue()


# ════════════════════════════════════════════════════════════════════════════
# RENDER
# ════════════════════════════════════════════════════════════════════════════
st.markdown(BASE_CSS, unsafe_allow_html=True)

# ── LANDING ─────────────────────────────────────────────────────────────────
if not EN_SIMULADOR:
    st.markdown(LANDING_CSS, unsafe_allow_html=True)
    video_b64 = load_video()
    st.markdown(f"""
    <video class="video-bg" autoplay muted loop playsinline>
      <source src="data:video/mp4;base64,{video_b64}" type="video/mp4">
    </video>
    <div class="overlay"></div>
    <a href="?page=simulador" class="enter-btn">INGRESAR AL SIMULADOR →</a>
    <div class="landing-content">
      <div class="chip">Fundamentos de Business Intelligence</div>
      <h1 class="l-title">Inteligencia Crediticia<br><span class="accent">Impulsada por IA</span></h1>
      <p class="l-sub">Modelos predictivos para evaluar el riesgo de mora en tiempo real —<br>preciso, transparente y accionable.</p>
      <div class="pills">
        <span class="pill b">Random Forest</span><span class="pill g">ROC-AUC 0.9997</span>
        <span class="pill p">44 Variables</span><span class="pill c">Mora 90 Días</span>
        <span class="pill">scikit-learn</span><span class="pill">Python</span>
        <span class="pill b">Reporte PDF</span>
      </div>
      <div class="stats">
        <div><div class="sv">5K<span>+</span></div><div class="sl">Registros entrenados</div></div>
        <div class="sdiv"></div>
        <div><div class="sv">99<span>%</span></div><div class="sl">Accuracy entrenamiento</div></div>
        <div class="sdiv"></div>
        <div><div class="sv">500</div><div class="sl">Árboles de decisión</div></div>
        <div class="sdiv"></div>
        <div><div class="sv">0.88<span>+</span></div><div class="sl">ROC-AUC prueba</div></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

# ── SIMULADOR ────────────────────────────────────────────────────────────────
else:
    st.markdown(SIMULADOR_CSS, unsafe_allow_html=True)

    # SIDEBAR
    with st.sidebar:
        st.markdown("<div style='padding:.4rem 0 .6rem'><div style='color:#3B82F6;font-size:.65rem;font-weight:700;text-transform:uppercase;letter-spacing:.14em'>Simulador</div><div style='color:#F8FAFC;font-size:.95rem;font-weight:700'>Datos del Crédito</div></div>", unsafe_allow_html=True)

        def sec(t): st.markdown(f'<p class="slbl">{t}</p>', unsafe_allow_html=True)

        sec("Identificación")
        agencia             = st.text_input("Agencia", "AG-001")
        producto_financiero = st.selectbox("Producto", ["credito_consumo","credito_hipotecario","credito_vehicular","credito_empresarial","tarjeta_credito","linea_credito"])
        segmento_cliente    = st.selectbox("Segmento", ["retail","pyme","corporativo","premium","basico"])
        destino_credito     = st.selectbox("Destino crédito", ["consumo","vivienda","vehiculo","educacion","negocio","otro"])
        canal_solicitud     = st.selectbox("Canal", ["digital","agencia","telefono","broker","app_movil"])
        zona                = st.selectbox("Zona", ["norte","sur","este","oeste","centro"])
        actividad_economica = st.selectbox("Actividad", ["empleado_privado","empleado_publico","independiente","empresario","pensionado","otro"])
        clasificacion_riesgo_preaprobacion = st.selectbox("Riesgo preaprobación", ["Bajo","Medio","Alto"])

        sec("Personal")
        edad          = st.slider("Edad", 18, 80, 35)
        estado_civil  = st.selectbox("Estado civil", ["soltero","casado","divorciado","viudo","union_libre"])
        dependientes  = st.slider("Dependientes", 0, 10, 1)
        tipo_vivienda = st.selectbox("Vivienda", ["propia","arrendada","familiar","hipotecada"])

        sec("Laboral & Ingresos")
        antiguedad_laboral_meses = st.slider("Antigüedad laboral (meses)", 0, 360, 36)
        ingreso_mensual = st.number_input("Ingreso mensual ($)", 0, 500_000, 5_000, 500)
        gasto_mensual   = st.number_input("Gasto mensual ($)", 0, 200_000, 2_000, 200)

        sec("Ahorro & Cuenta")
        saldo_ahorro_prom_3m          = st.number_input("Saldo ahorro prom. 3m ($)", 0, 500_000, 3_000, 500)
        variacion_saldo_ahorro_3m_pct = st.slider("Variación saldo ahorro 3m (%)", -100.0, 200.0, 5.0, 0.5)
        depositos_prom_mensuales      = st.number_input("Depósitos prom. ($)", 0, 200_000, 2_000, 200)
        retiros_prom_mensuales        = st.number_input("Retiros prom. ($)", 0, 200_000, 1_500, 100)
        uso_app_mensual               = st.slider("Uso app (sesiones/mes)", 0, 200, 10)
        pagos_servicios_3m            = st.slider("Pagos servicios (3m)", 0, 30, 5)

        sec("Historial Crediticio")
        historial_buro_score     = st.slider("Score buró", 300, 850, 650)
        score_interno_previo     = st.slider("Score interno", 0, 1000, 500)
        numero_creditos_previos  = st.slider("Créditos previos", 0, 30, 3)
        numero_creditos_activos  = st.slider("Créditos activos", 0, 20, 2)
        atrasos_previos_12m      = st.slider("Atrasos previos (12m)", 0, 24, 0)
        dias_atraso_max_12m      = st.slider("Días atraso máx.", 0, 365, 0)
        mora_historica_bin       = st.selectbox("Mora histórica", [0,1], format_func=lambda x:"Sí" if x else "No")

        sec("Operación Crediticia")
        monto_solicitado        = st.number_input("Monto solicitado ($)", 0, 2_000_000, 50_000, 1_000)
        monto_aprobado          = st.number_input("Monto aprobado ($)", 0, 2_000_000, 50_000, 1_000)
        plazo_meses             = st.slider("Plazo (meses)", 1, 120, 24)
        tasa_anual_pct          = st.slider("Tasa anual (%)", 0.0, 60.0, 15.0, 0.1)
        cuota_mensual           = st.number_input("Cuota mensual ($)", 0, 100_000, 2_000, 100)
        deuda_total             = st.number_input("Deuda total ($)", 0, 2_000_000, 10_000, 500)
        ratio_cuota_ingreso     = st.slider("Ratio cuota/ingreso", 0.0, 1.0, 0.25, 0.01)
        ratio_deuda_ingreso     = st.slider("Ratio deuda/ingreso", 0.0, 5.0, 0.5, 0.01)
        utilizacion_credito_pct = st.slider("Utilización crédito (%)", 0.0, 100.0, 30.0, 0.5)

        sec("Garantía")
        garantia_tipo  = st.selectbox("Tipo garantía", ["ninguna","hipotecaria","prendaria","personal","mixta"])
        garantia_valor = st.number_input("Valor garantía ($)", 0, 5_000_000, 0, 1_000)
        ltv_pct        = st.slider("LTV (%)", 0.0, 200.0, 0.0, 0.5)

        sec("Scores Adicionales")
        contactabilidad_score      = st.slider("Contactabilidad", 0, 100, 70)
        estabilidad_ingresos_score = st.slider("Estabilidad ingresos", 0, 100, 65)
        riesgo_sector_score        = st.slider("Riesgo sector", 0, 100, 40)
        riesgo_zona_score          = st.slider("Riesgo zona", 0, 100, 35)

        sec("Umbral de Clasificación")
        umbral = st.slider(
            "Umbral mora (↓ más sensible)",
            min_value=0.05, max_value=0.50,
            value=0.20, step=0.01,
            help="El modelo tiene baja tasa de mora (~2%). Baja el umbral para detectar más casos de riesgo."
        )
        st.markdown(f"<div style='color:#EAB308;font-size:.72rem;margin-top:-.3rem'>Clasificar como MOROSO si prob ≥ {umbral:.0%}</div>", unsafe_allow_html=True)

        st.markdown("<div style='margin-top:1rem'>", unsafe_allow_html=True)
        calcular = st.button("⚡  CALCULAR RIESGO", use_container_width=True, type="primary")
        st.markdown("</div>", unsafe_allow_html=True)

    # MAIN
    now_str = datetime.now().strftime("%d %b %Y  ·  %H:%M")
    st.markdown(f"""
    <div class="app-hdr">
      <div style="display:flex;align-items:center">
        <div class="hdr-icon">📊</div>
        <div><div class="hdr-title">Simulador de Riesgo Crediticio</div>
             <div class="hdr-sub">RANDOM FOREST · MORA 90 DÍAS · FUNDAMENTOS DE BI</div></div>
      </div>
      <div><div class="hdr-date">{now_str}</div><span class="hdr-badge">MODELO ACTIVO</span></div>
    </div>
    """, unsafe_allow_html=True)

    nombre_cliente = st.text_input("NOMBRE DEL CLIENTE", placeholder="Ingresa el nombre completo del cliente...", key="nc")
    nombre = nombre_cliente.strip() or None

    if nombre:
        st.markdown(f'<div class="client-box"><div class="client-lbl">Cliente evaluado</div><div class="client-name">{nombre}</div></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="client-box"><div class="client-lbl">Cliente evaluado</div><div class="client-empty">Sin nombre ingresado</div></div>', unsafe_allow_html=True)

    st.markdown('<hr class="dv">', unsafe_allow_html=True)

    try:
        pipeline, class_def, metrics = cargar_modelo()
        modelo_ok = True
    except Exception as e:
        st.error(f"Error al cargar el modelo: {e}"); modelo_ok = False

    with st.expander("ℹ️  Métricas del modelo", expanded=False):
        for m in metrics:
            st.markdown(f"**{m['muestra']}** · {m['filas']:,} filas")
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Accuracy", f"{m['accuracy']*100:.1f}%")
            c2.metric("ROC-AUC", f"{m['roc_auc']:.4f}")
            c3.metric("Recall mora", f"{m['recall_mora']*100:.1f}%")
            c4.metric("Tasa mora real", f"{m['tasa_mora_real']*100:.2f}%")
            st.markdown("---")

    if calcular and modelo_ok:
        entrada = pd.DataFrame([{
            "agencia":agencia,"producto_financiero":producto_financiero,"segmento_cliente":segmento_cliente,
            "destino_credito":destino_credito,"canal_solicitud":canal_solicitud,"zona":zona,
            "actividad_economica":actividad_economica,"edad":edad,"estado_civil":estado_civil,
            "dependientes":dependientes,"tipo_vivienda":tipo_vivienda,
            "antiguedad_laboral_meses":antiguedad_laboral_meses,"ingreso_mensual":ingreso_mensual,
            "gasto_mensual":gasto_mensual,"saldo_ahorro_prom_3m":saldo_ahorro_prom_3m,
            "variacion_saldo_ahorro_3m_pct":variacion_saldo_ahorro_3m_pct,
            "depositos_prom_mensuales":depositos_prom_mensuales,"retiros_prom_mensuales":retiros_prom_mensuales,
            "historial_buro_score":historial_buro_score,"score_interno_previo":score_interno_previo,
            "numero_creditos_previos":numero_creditos_previos,"numero_creditos_activos":numero_creditos_activos,
            "atrasos_previos_12m":atrasos_previos_12m,"dias_atraso_max_12m":dias_atraso_max_12m,
            "mora_historica_bin":mora_historica_bin,"deuda_total":deuda_total,
            "monto_solicitado":monto_solicitado,"monto_aprobado":monto_aprobado,"plazo_meses":plazo_meses,
            "tasa_anual_pct":tasa_anual_pct,"cuota_mensual":cuota_mensual,
            "ratio_cuota_ingreso":ratio_cuota_ingreso,"ratio_deuda_ingreso":ratio_deuda_ingreso,
            "garantia_tipo":garantia_tipo,"garantia_valor":garantia_valor,"ltv_pct":ltv_pct,
            "utilizacion_credito_pct":utilizacion_credito_pct,"uso_app_mensual":uso_app_mensual,
            "pagos_servicios_3m":pagos_servicios_3m,"contactabilidad_score":contactabilidad_score,
            "estabilidad_ingresos_score":estabilidad_ingresos_score,"riesgo_sector_score":riesgo_sector_score,
            "riesgo_zona_score":riesgo_zona_score,
            "clasificacion_riesgo_preaprobacion":clasificacion_riesgo_preaprobacion,
        }])

        with st.spinner("Evaluando..."):
            try:
                proba = pipeline.predict_proba(entrada)[0]
                pd_ = dict(zip(pipeline.classes_, proba))
                pm = pd_.get(1, 0); pn = pd_.get(0, 0)
                es_m = pm >= umbral
            except Exception as e:
                st.error(f"Error: {e}"); st.stop()

        cg, cr = st.columns([1.15, 1], gap="large")
        with cg:
            gfig = make_gauge(pm)
            st.markdown('<div class="gauge-card">', unsafe_allow_html=True)
            st.plotly_chart(gfig, use_container_width=True, config={"displayModeBar":False})
            st.markdown('</div>', unsafe_allow_html=True)
            cls = "m" if es_m else "n"; bdg = "bm" if es_m else "bn"; lbl = "MOROSO" if es_m else "NO MOROSO"
            st.markdown(f'<div class="result-wrap {cls}"><div class="res-lbl">Clasificación</div><span class="res-badge {bdg}">{lbl}</span><div class="res-sub">umbral {umbral:.0%} · mora a 90 días en 12 meses</div></div>', unsafe_allow_html=True)

        with cr:
            st.markdown('<p class="slbl">Distribución de probabilidades</p>', unsafe_allow_html=True)
            st.plotly_chart(make_bars(pn, pm), use_container_width=True, config={"displayModeBar":False})
            rc = "r" if es_m else "g"; rv = "#EF4444" if es_m else "#22C55E"; rt = "ALTO" if es_m else "BAJO"
            st.markdown(f'<div class="kpi-row"><div class="kpi g"><div class="kv" style="color:#22C55E">{pn*100:.1f}%</div><div class="kl">No Moroso</div></div><div class="kpi r"><div class="kv" style="color:#EF4444">{pm*100:.1f}%</div><div class="kl">Moroso</div></div><div class="kpi {rc}"><div class="kv" style="color:{rv}">{rt}</div><div class="kl">Nivel Riesgo</div></div></div>', unsafe_allow_html=True)
            st.markdown('<hr class="dv">', unsafe_allow_html=True)
            st.markdown('<p class="slbl">Reporte PDF</p>', unsafe_allow_html=True)
            try: gpng = gfig.to_image(format="png", width=900, height=420, scale=2, engine="kaleido")
            except: gpng = None
            pdf = generar_pdf(nombre or "No especificado", pm, pn, es_m, entrada, gpng)
            fn = f"riesgo_{(nombre or 'cliente').replace(' ','_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
            st.download_button("↓  Descargar Reporte PDF", data=pdf, file_name=fn, mime="application/pdf", use_container_width=True)

        with st.expander("📋  Datos enviados al modelo"):
            st.dataframe(entrada.T.rename(columns={0:"Valor"}), use_container_width=True)
    else:
        st.markdown('<div style="text-align:center;padding:3.5rem 2rem;background:#070F1E;border:1px solid rgba(255,255,255,.05);border-radius:16px;margin-top:.5rem"><div style="font-size:2.5rem;opacity:.2;margin-bottom:.8rem">📊</div><div style="color:#334155;font-size:.9rem">Completa los datos en el panel lateral y presiona <span style="color:#3B82F6;font-weight:700">CALCULAR RIESGO</span></div></div>', unsafe_allow_html=True)
