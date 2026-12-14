"""The look: a dark, glassy theme with gradient accents. One CSS string, injected once."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{
  --bg:#070b17; --card:rgba(255,255,255,.045); --card2:rgba(255,255,255,.07); --line:rgba(255,255,255,.10);
  --txt:#eceffa; --mut:#8f98b9; --dim:#5d6688; --a1:#8b6cff; --a2:#22d3ee; --a3:#f472b6;
  --ok:#34d399; --warn:#fbbf24; --bad:#fb7185; --grad:linear-gradient(135deg,#8b6cff 0%,#22d3ee 100%);
}
html, body, .stApp, [class*="css"]{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif !important;}
.stApp{
  background:
    radial-gradient(1100px 560px at 8% -8%, rgba(139,108,255,.26), transparent 62%),
    radial-gradient(900px 520px at 98% 2%, rgba(34,211,238,.15), transparent 58%),
    radial-gradient(800px 600px at 50% 115%, rgba(244,114,182,.10), transparent 60%), var(--bg);
  color:var(--txt);
}
header[data-testid="stHeader"]{background:transparent;}
/* not the whole stToolbar: it holds the button that reopens a closed sidebar */
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stDecoration"]{visibility:hidden;height:0;}
.block-container{max-width:1140px;padding-top:2rem;padding-bottom:5rem;}
h1,h2,h3,h4{letter-spacing:-.02em;}
a{color:var(--a2);}

/* ---------- hero ---------- */
.hero{padding:.4rem 0 1.4rem;}
.brand{display:flex;align-items:center;gap:.65rem;font-weight:700;font-size:1.02rem;color:var(--txt);letter-spacing:-.01em;}
.brand svg{filter:drop-shadow(0 4px 14px rgba(139,108,255,.55));}
.brand .mode{margin-left:.4rem;}
.hero h1{font-size:3.1rem;line-height:1.05;font-weight:800;margin:1.1rem 0 .7rem;color:var(--txt);}
.grad{background:var(--grad);-webkit-background-clip:text;background-clip:text;color:transparent;}
.hero p{color:var(--mut);font-size:1.12rem;max-width:46rem;line-height:1.6;margin:0;}

/* ---------- cards ---------- */
.card{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:1.25rem 1.45rem;
  backdrop-filter:blur(10px);box-shadow:0 10px 40px rgba(0,0,0,.28), inset 0 1px 0 rgba(255,255,255,.04);}
.card h3{margin:0 0 .35rem;font-size:1.12rem;font-weight:700;}
.card .sub{color:var(--mut);font-size:.93rem;margin:0 0 .9rem;line-height:1.55;}
.card.tight{padding:1rem 1.2rem;}
.eyebrow{font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:.12em;color:var(--mut);margin:0 0 .5rem;}
.section{font-size:1.3rem;font-weight:700;margin:1.6rem 0 .25rem;}
.section-sub{color:var(--mut);margin:0 0 1rem;font-size:.95rem;}

/* ---------- chips ---------- */
.chip{display:inline-flex;align-items:center;gap:.4rem;padding:.22rem .7rem;border-radius:999px;font-size:.76rem;font-weight:600;
  border:1px solid var(--line);background:rgba(255,255,255,.05);color:var(--mut);white-space:nowrap;}
.chip.high{color:var(--ok);border-color:rgba(52,211,153,.35);background:rgba(52,211,153,.10);}
.chip.medium{color:var(--warn);border-color:rgba(251,191,36,.35);background:rgba(251,191,36,.10);}
.chip.low{color:var(--bad);border-color:rgba(251,113,133,.35);background:rgba(251,113,133,.10);}
.chip.demo{color:#c4b5fd;border-color:rgba(139,108,255,.45);background:rgba(139,108,255,.14);}
.chip.live{color:#67e8f9;border-color:rgba(34,211,238,.45);background:rgba(34,211,238,.12);}
.chip.skill{color:var(--txt);background:rgba(139,108,255,.14);border-color:rgba(139,108,255,.35);font-size:.82rem;}
.chip .dot{width:.45rem;height:.45rem;border-radius:50%;background:currentColor;}
.chips{display:flex;flex-wrap:wrap;gap:.45rem;}

/* ---------- stepper ---------- */
.stepper{display:flex;align-items:center;margin:.4rem 0 1.2rem;padding:1rem 1.2rem;background:var(--card);
  border:1px solid var(--line);border-radius:18px;}
.step{display:flex;align-items:center;gap:.6rem;flex:0 0 auto;}
.step .orb{width:2rem;height:2rem;border-radius:50%;display:grid;place-items:center;font-size:.8rem;font-weight:700;
  border:1.5px solid var(--line);color:var(--dim);background:rgba(255,255,255,.03);}
.step .lbl{font-size:.9rem;font-weight:600;color:var(--dim);}
.step.done .orb{background:var(--grad);border-color:transparent;color:#07101f;}
.step.done .lbl{color:var(--txt);}
.step.active .orb{border-color:var(--a2);color:var(--a2);box-shadow:0 0 0 0 rgba(34,211,238,.55);animation:pulse 1.6s infinite;}
.step.active .lbl{color:var(--txt);}
.step.paused .orb{border-color:var(--warn);color:var(--warn);}
.bar{flex:1 1 auto;height:2px;margin:0 .8rem;background:var(--line);border-radius:2px;position:relative;overflow:hidden;min-width:14px;}
.bar.done::after{content:"";position:absolute;inset:0;background:var(--grad);}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(34,211,238,.5);}70%{box-shadow:0 0 0 10px rgba(34,211,238,0);}100%{box-shadow:0 0 0 0 rgba(34,211,238,0);}}

/* ---------- activity log ---------- */
.log{display:flex;flex-direction:column;gap:.4rem;font-size:.92rem;color:var(--mut);}
.log .row{display:flex;gap:.65rem;align-items:flex-start;}
.log .tick{color:var(--ok);font-weight:700;}
.log .row:last-child{color:var(--txt);}

/* ---------- KPI ---------- */
.kpis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:14px;margin:1rem 0 .4rem;}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:1.05rem 1.15rem;position:relative;overflow:hidden;}
.kpi::before{content:"";position:absolute;left:0;top:0;height:3px;width:100%;background:var(--grad);opacity:.85;}
.kpi .l{font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:.1em;color:var(--mut);}
.kpi .v{font-size:1.75rem;font-weight:800;margin:.4rem 0 .15rem;letter-spacing:-.03em;line-height:1.1;}
.kpi .v.small{font-size:1.15rem;line-height:1.45;padding-top:.2rem;}
.kpi .s{font-size:.8rem;color:var(--mut);line-height:1.4;}

/* ---------- outlook ---------- */
.outlook{display:flex;gap:1.1rem;align-items:flex-start;border-radius:20px;padding:1.2rem 1.4rem;border:1px solid var(--line);
  background:var(--card);position:relative;overflow:hidden;}
.outlook::before{content:"";position:absolute;left:0;top:0;bottom:0;width:5px;background:var(--oc,var(--a1));}
.outlook .big{font-size:1.5rem;font-weight:800;color:var(--oc,var(--a1));letter-spacing:-.02em;}
.outlook .why{color:var(--txt);margin:.35rem 0 .5rem;line-height:1.55;}
.outlook .note{color:var(--dim);font-size:.8rem;}
.o-fav{--oc:var(--ok);} .o-comp{--oc:var(--warn);} .o-hard{--oc:var(--bad);} .o-none{--oc:var(--mut);}

/* ---------- insights ---------- */
.insight{display:flex;gap:.9rem;padding:.85rem 0;border-bottom:1px solid var(--line);}
.insight:last-child{border-bottom:none;}
.insight .tag{flex:0 0 5.4rem;font-size:.68rem;font-weight:700;text-transform:uppercase;letter-spacing:.1em;color:var(--a2);padding-top:.2rem;}
.insight .body{flex:1;line-height:1.55;}
.insight .meta{margin-top:.35rem;display:flex;gap:.5rem;align-items:center;color:var(--dim);font-size:.78rem;}

/* ---------- pay ---------- */
.track{position:relative;height:14px;border-radius:99px;background:rgba(255,255,255,.07);margin:2.1rem 0 .55rem;}
.track .band{position:absolute;top:0;bottom:0;border-radius:99px;background:var(--grad);box-shadow:0 0 22px rgba(34,211,238,.35);}
.track .med{position:absolute;top:-7px;width:3px;height:28px;background:#fff;border-radius:2px;box-shadow:0 0 12px rgba(255,255,255,.7);}
.track .medlbl{position:absolute;top:-30px;transform:translateX(-50%);font-size:.78rem;font-weight:700;color:#fff;white-space:nowrap;}
.scale{display:flex;justify-content:space-between;color:var(--mut);font-size:.8rem;}
.pay-big{font-size:2rem;font-weight:800;letter-spacing:-.03em;}

/* ---------- bars ---------- */
.hbar{display:grid;grid-template-columns:minmax(7rem,12rem) 1fr 3.4rem;gap:.8rem;align-items:center;padding:.38rem 0;font-size:.92rem;}
.hbar .nm{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.hbar .tr{height:10px;border-radius:99px;background:rgba(255,255,255,.07);overflow:hidden;}
.hbar .fi{height:100%;border-radius:99px;background:var(--grad);}
.hbar .fi.amber{background:linear-gradient(90deg,#f59e0b,#fbbf24);}
.hbar .vl{color:var(--mut);text-align:right;font-variant-numeric:tabular-nums;}

/* ---------- empty / warn ---------- */
.empty{border:1px dashed var(--line);border-radius:16px;padding:1.4rem;color:var(--mut);text-align:center;}
.notice{border-radius:14px;padding:.8rem 1rem;border:1px solid rgba(251,191,36,.35);background:rgba(251,191,36,.08);color:#fde68a;font-size:.92rem;}
.demo-banner{border-radius:14px;padding:.65rem 1rem;border:1px solid rgba(139,108,255,.4);background:rgba(139,108,255,.10);
  color:#ddd6fe;font-size:.88rem;margin:.2rem 0 1rem;}

/* ---------- streamlit widgets ---------- */
.stTextInput input, .stTextArea textarea, .stNumberInput input{
  background:rgba(255,255,255,.055) !important;border:1px solid var(--line) !important;border-radius:14px !important;
  color:var(--txt) !important;padding:.85rem 1rem !important;font-size:1.02rem !important;}
.stTextInput input:focus, .stTextArea textarea:focus, .stNumberInput input:focus{
  border-color:var(--a1) !important;box-shadow:0 0 0 3px rgba(139,108,255,.25) !important;}
.stTextInput label, .stTextArea label, .stNumberInput label, .stRadio label, .stToggle label{color:var(--mut) !important;font-weight:600 !important;}
div[data-testid="stForm"]{border:none !important;padding:0 !important;background:transparent !important;}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button{
  border-radius:14px !important;font-weight:650 !important;padding:.62rem 1.25rem !important;border:1px solid var(--line) !important;
  background:rgba(255,255,255,.06) !important;color:var(--txt) !important;transition:all .18s ease;}
.stButton > button:hover, .stDownloadButton > button:hover{border-color:var(--a2) !important;transform:translateY(-1px);
  background:rgba(34,211,238,.08) !important;}
button[kind="primary"], button[kind="primaryFormSubmit"], [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"]{
  background:var(--grad) !important;border:none !important;color:#06101e !important;font-weight:750 !important;
  box-shadow:0 10px 30px rgba(139,108,255,.38) !important;}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover{
  filter:brightness(1.08);transform:translateY(-1px);background:var(--grad) !important;}
.stTabs [data-baseweb="tab-list"]{gap:.4rem;border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{height:2.8rem;padding:0 1.1rem;border-radius:12px 12px 0 0;color:var(--mut);font-weight:600;}
.stTabs [aria-selected="true"]{color:var(--txt) !important;}
.stTabs [data-baseweb="tab-highlight"]{background:var(--grad) !important;height:3px !important;}
[data-testid="stSidebar"]{background:rgba(8,12,26,.82);border-right:1px solid var(--line);backdrop-filter:blur(14px);}
[data-testid="stStatusWidget"], [data-testid="stExpander"]{border-radius:16px !important;}
div[data-testid="stExpander"] details{border:1px solid var(--line) !important;background:var(--card) !important;border-radius:16px !important;}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden;}
[data-testid="stPills"] button{border-radius:999px !important;}
@media (max-width:900px){.kpis{grid-template-columns:repeat(2,1fr);}.hero h1{font-size:2.2rem;}.stepper{overflow-x:auto;}}
</style>
"""
