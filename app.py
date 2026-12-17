"""#price-check: a Discord-style Streamlit app for the CS 383 card price model.

Run:  streamlit run app.py
Needs card_model.py and card_price_model.joblib in this folder (saved by the ladder part 2 cell).
"""
import html
import math
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

from card_model import make_features

MODEL_FILE = Path(__file__).with_name("card_price_model.joblib")
GRADES = [x / 2 for x in range(2, 21)]          # 1.0, 1.5, ... 10.0

st.set_page_config(page_title="#price-check", page_icon="💬", layout="centered")

# ---------- Discord look ----------
st.markdown("""
<style>
html, body, [class*="css"] { font-family: "gg sans", "Noto Sans", "Helvetica Neue", Arial, sans-serif; }
[data-testid="stAppViewContainer"] { background: #313338; }
[data-testid="stHeader"] { background: #313338; }
[data-testid="stSidebar"] { background: #2B2D31; }
[data-testid="stSidebar"] * { color: #949BA4; }
.block-container { padding-top: 3.2rem; max-width: 820px; }

.topbar { display:flex; align-items:center; gap:.5rem; padding:.2rem 0 .8rem; border-bottom:1px solid #1F2023; margin-bottom:1rem; }
.topbar .hash { color:#80848E; font-size:1.5rem; font-weight:600; }
.topbar .name { color:#F2F3F5; font-weight:700; font-size:1.05rem; }
.topbar .topic { color:#949BA4; font-size:.85rem; border-left:1px solid #3F4147; padding-left:.6rem; margin-left:.2rem; }

.msg { display:flex; gap:.9rem; padding:.35rem 0; margin-bottom:.4rem; }
.avatar { width:40px; height:40px; border-radius:50%; flex:0 0 40px; display:flex; align-items:center; justify-content:center;
          font-weight:700; color:white; font-size:1rem; }
.av-user { background:#23A55A; } .av-bot { background:#5865F2; }
.who { color:#F2F3F5; font-weight:600; font-size:.95rem; }
.bot-tag { background:#5865F2; color:white; font-size:.62rem; font-weight:700; padding:1px 5px; border-radius:3px; margin-left:4px; vertical-align:2px; }
.when { color:#949BA4; font-size:.72rem; margin-left:.4rem; }
.text { color:#DBDEE1; font-size:.95rem; margin-top:.1rem; line-height:1.35; word-break:break-word; }
.chip { display:inline-block; background:#1E1F22; color:#B5BAC1; border-radius:4px; padding:1px 6px; font-size:.78rem; margin:3px 4px 0 0; }

.embed { background:#2B2D31; border-left:4px solid #5865F2; border-radius:4px; padding:.75rem 1rem; margin-top:.4rem; max-width:560px; }
.embed .title { color:#00A8FC; font-weight:600; font-size:.95rem; }
.embed .price { color:#F2F3F5; font-size:2.1rem; font-weight:800; margin:.15rem 0 .25rem; }
.fields { display:grid; grid-template-columns:repeat(4, 1fr); gap:.55rem .9rem; margin-top:.4rem; }
.field .k { color:#F2F3F5; font-weight:700; font-size:.78rem; }
.field .v { color:#DBDEE1; font-size:.85rem; }
.embed .foot { color:#949BA4; font-size:.72rem; margin-top:.7rem; }
.whatif { margin-top:.6rem; }
.whatif table { width:100%; border-collapse:collapse; font-size:.82rem; }
.whatif td { color:#DBDEE1; padding:3px 6px 3px 0; border:none !important; border-bottom:1px solid #3F4147 !important; }
.whatif td.p { color:#F2F3F5; font-weight:700; text-align:right; }

.stack { margin-top:.7rem; }
.stack .row { display:grid; grid-template-columns: 150px 1fr 80px; align-items:center; gap:.5rem; margin:3px 0; }
.stack .lbl { color:#B5BAC1; font-size:.8rem; }
.stack .bar { height:14px; border-radius:3px; }
.stack .val { color:#F2F3F5; font-weight:700; font-size:.82rem; text-align:right; }
.hist { margin-top:.6rem; background:#232428; border-radius:4px; padding:.5rem .7rem; color:#DBDEE1; font-size:.82rem; }
.hist b { color:#F2F3F5; }
div[data-testid="stForm"] { background:#383A40; border:none; border-radius:8px; padding:.9rem 1rem .3rem; }
div[data-testid="stForm"] input { background:#383A40 !important; color:#DBDEE1 !important; }
.stButton button, div[data-testid="stFormSubmitButton"] button { background:#5865F2; color:white !important; border:none; }
[data-testid="stSidebar"] .stButton button p { color:white !important; }
.stButton button:hover, div[data-testid="stFormSubmitButton"] button:hover { background:#4752C4; color:white; }
</style>
""", unsafe_allow_html=True)


# ---------- model ----------
@st.cache_resource
def load_bundle():
    if not MODEL_FILE.exists():
        return None
    bundle = joblib.load(MODEL_FILE)
    if not isinstance(bundle, dict):               # a bare pipeline also works
        bundle = {"model": bundle}
    return bundle


OTHER = "~any other name~"      # not a tracked player -> the pooled "any other name" value


def predict(model, title, fmt, graded, grade, player=None):
    X = make_features(title, fmt, graded, grade, player=player)
    return max(float(model.predict(X)[0]), 0.0), X.iloc[0]


def breakdown(model, title, fmt, graded, grade):
    """base card (any other name, raw) -> x player -> x condition. Exact, because the model is
    additive on log(price), so the multipliers multiply."""
    base = predict(model, title, fmt, False, None, player=OTHER)[0]
    with_player = predict(model, title, fmt, False, None)[0]
    full = predict(model, title, fmt, graded, grade)[0]
    px = with_player / base if base > 0 else 1.0
    cx = full / with_player if with_player > 0 else 1.0
    return base, px, cx, full


def money(x):
    return f"${x:,.2f}"


bundle = load_bundle()

# ---------- sidebar (server / channel list) ----------
with st.sidebar:
    st.markdown("### PC SPORTS CARDS")
    st.markdown("**TEXT CHANNELS**")
    st.markdown("&nbsp;&nbsp;\\# &nbsp;**price-check**  \n&nbsp;&nbsp;\\# &nbsp;grading-talk  \n&nbsp;&nbsp;\\# &nbsp;new-arrivals")
    st.markdown("---")
    if bundle:
        st.caption("Model: Ridge on log(price) + player multiplier + condition stack")
        if "min_price" in bundle:
            st.caption(f"Players tracked if their median sale ≥ {money(bundle['min_price'])} (10+ sales): {len(bundle.get('players', [])):,}")
        if "typical_miss" in bundle:
            st.caption(f"Typical miss (5-fold CV): ±{money(bundle['typical_miss'])}")
        if "trained_rows" in bundle:
            st.caption(f"Trained on {bundle['trained_rows']:,} sales")
    if st.button("Clear chat"):
        st.session_state.history = []

# ---------- header ----------
st.markdown("""
<div class="topbar"><span class="hash">#</span><span class="name">price-check</span>
<span class="topic">Type a card title and PriceBot estimates what it sells for on eBay</span></div>
""", unsafe_allow_html=True)

if bundle is None:
    st.markdown(f"""
<div class="msg"><div class="avatar av-bot">PB</div><div>
<span class="who">PriceBot</span><span class="bot-tag">BOT</span>
<div class="text">I can't find <b>{MODEL_FILE.name}</b> next to this app. Run the
"Save the model" cell at the end of the notebook, then restart the app.</div></div></div>
""", unsafe_allow_html=True)
    st.stop()

model = bundle["model"]
st.session_state.setdefault("history", [])


# ---------- render one exchange ----------
def render(entry):
    e = {k: html.escape(str(v)) for k, v in entry.items() if isinstance(v, (str, int, float))}
    f = entry["features"]
    chips = "".join(f'<span class="chip">{html.escape(lbl)}</span>' for lbl in entry["chips"]) or '<span class="chip">no keywords found</span>'
    whatif = "".join(f'<tr><td>{html.escape(lbl)}</td><td class="p">{money(p)}</td></tr>' for lbl, p in entry["whatif"])
    player = html.escape(f["player"]) if isinstance(f["player"], str) else "not found"
    year = int(f["card_year"]) if not (isinstance(f["card_year"], float) and math.isnan(f["card_year"])) else "not found"
    st.markdown(f"""
<div class="msg"><div class="avatar av-user">You</div><div>
  <span class="who">You</span><span class="when">{e['time']}</span>
  <div class="text">{e['title']}</div>
</div></div>
<div class="msg"><div class="avatar av-bot">PB</div><div style="flex:1">
  <span class="who">PriceBot</span><span class="bot-tag">BOT</span><span class="when">{e['time']}</span>
  <div class="embed">
    <div class="title">Estimated sale price</div>
    <div class="price">{money(entry['price'])}</div>
    <div class="fields">
      <div class="field"><div class="k">Player</div><div class="v">{player}</div></div>
      <div class="field"><div class="k">Year</div><div class="v">{year}</div></div>
      <div class="field"><div class="k">Format</div><div class="v">{e['fmt_label']}</div></div>
      <div class="field"><div class="k">Grade</div><div class="v">{e['grade_label']}</div></div>
    </div>
    {entry['stack_html']}
    {entry['hist_html']}
    <div style="margin-top:.5rem">{chips}</div>
    <div class="whatif"><div class="field"><div class="k">What if…</div></div><table>{whatif}</table></div>
    <div class="foot">{e['foot']}</div>
  </div>
</div></div>
""", unsafe_allow_html=True)


for entry in st.session_state.history:
    render(entry)

# ---------- message box ----------
with st.form("ask", clear_on_submit=False):
    title = st.text_input("Card title", placeholder="Message #price-check  e.g. Cooper Flagg 2025 Topps Chrome Refractor Rookie RC /99",
                          label_visibility="collapsed")
    c1, c2, c3 = st.columns([1.2, 1, 1.3])
    with c1:
        fmt_label = st.radio("Listing", ["Auction", "Fixed price"], horizontal=True)
    with c2:
        graded = st.toggle("Graded slab")
    with c3:
        grade = st.select_slider("Grade (if graded)", options=GRADES, value=9.0, disabled=not graded)
    sent = st.form_submit_button("Send ➤", use_container_width=True)

if sent:
    if not title.strip():
        st.warning("Type a card title first.")
    else:
        fmt = "AUCTION" if fmt_label == "Auction" else "FIXED_PRICE"
        g = grade if graded else None
        price, feats = predict(model, title, fmt, graded, g)
        base, px, cx, full = breakdown(model, title, fmt, graded, g)

        steps = [("Same card, any name, raw", base, "#4E5058", ""),
                 ("player", base * px, "#23A55A", f"×{px:.2f}"),
                 ("condition", full, "#A06CD5", f"×{cx:.2f}")]
        top = max(v for _, v, _, _ in steps) or 1
        stack_html = '<div class="stack"><div class="field"><div class="k">How the price stacks up</div></div>' + "".join(
            f'<div class="row"><div class="lbl">{html.escape(l)} <b>{m}</b></div>'
            f'<div><div class="bar" style="width:{max(v / top * 100, 2):.0f}%;background:{c}"></div></div>'
            f'<div class="val">{money(v)}</div></div>' for l, v, c, m in steps) + "</div>"

        players = bundle.get("players")
        name = feats["player"] if isinstance(feats["player"], str) else None
        if players is not None and name in players.index:
            r = players.loc[name]
            rank = int((players["model_x"] > r["model_x"]).sum()) + 1
            hist_html = (f'<div class="hist">📈 <b>{html.escape(name)}</b> is a tracked player: '
                         f'<b>{int(r["sales"]):,}</b> past sales, median <b>{money(r["median_price"])}</b>. '
                         f'Same kind of card sells <b>×{px:.2f}</b> vs any other name '
                         f'(rank #{rank:,} of {len(players):,}).</div>')
        else:
            why = "no player name found in the title" if not name else \
                  f"{html.escape(name)} isn't tracked (needs a median sale ≥ {money(bundle.get('min_price', 15))} and 10+ sales)"
            hist_html = f'<div class="hist">📉 {why}, so it counts as <b>any other name</b>.</div>'

        chips = [lbl for col, lbl in [("is_auto", "auto"), ("is_parallel", "parallel"), ("is_numbered", "numbered"),
                                      ("is_rookie", "rookie"), ("is_lot", "lot"), ("is_damaged", "damaged")] if feats[col]]

        other_fmt, other_label = ("FIXED_PRICE", "Fixed price") if fmt == "AUCTION" else ("AUCTION", "Auction")
        whatif = [(f"Same card, {other_label.lower()}", predict(model, title, other_fmt, graded, g)[0])]
        if graded:
            whatif.append(("Same card, raw (ungraded)", predict(model, title, fmt, False, None)[0]))
        for alt in (8.0, 9.0, 10.0):
            if not graded or alt != g:
                whatif.append((f"Same card, graded {alt:g}", predict(model, title, fmt, True, alt)[0]))

        foot = "Ridge on log(price) + player multiplier + condition stack · PC Sports Cards eBay sales"
        if "typical_miss" in bundle:
            foot += f" · typical miss ±{money(bundle['typical_miss'])}"

        st.session_state.history.append({
            "time": datetime.now().strftime("Today at %I:%M %p").replace(" 0", " "),
            "title": title.strip(),
            "price": price,
            "fmt_label": fmt_label,
            "grade_label": f"{g:g}" if graded else "Raw",
            "features": feats.to_dict(),
            "chips": chips,
            "whatif": whatif,
            "stack_html": stack_html,
            "hist_html": hist_html,
            "foot": foot,
        })
        st.rerun()
