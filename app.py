"""SolarVision - user interface (Streamlit).

Run:  streamlit run app.py
Tabs:
  1. Panel registry   : build / view the list of our panels from the reference flight
  2. Live inspection  : play a drone flight, track every panel and show its state in real time
  3. Reports          : inspection history (compare flights) + classifier evaluation
"""
import json
import tempfile
import time

import cv2
import pandas as pd
import streamlit as st

import config
from classifier import ACTION, HEX
from registry import build_registry, load_registry

st.set_page_config(page_title="SolarVision", page_icon="☀️", layout="wide")

# ------------------------------------------------------------------ STYLE
# Colors are shown with soft tinted backgrounds (icon tiles, badges), never with colored borders.
st.markdown("""
<style>
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding: 2.2rem 2.6rem 3rem; max-width: 1500px;}
[data-testid="stSidebar"] {background: #0c1424;}
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] {padding-top: 1.2rem;}
h1, h2, h3, h4, h5 {letter-spacing: -.01em;}

/* top bar */
.topbar {display: flex; justify-content: space-between; align-items: flex-end; gap: 20px; flex-wrap: wrap; margin-bottom: 18px;}
.topbar h1 {font-size: 1.85rem; font-weight: 800; margin: 0; padding: 0; color: #f1f5f9;}
.topbar .sub {color: #8291ab; font-size: .95rem; margin-top: 2px;}
.chips {display: flex; gap: 8px; flex-wrap: wrap;}
.chip {background: #121b2e; color: #c3cee0; border-radius: 999px; padding: 7px 14px; font-size: .82rem; font-weight: 600;}
.chip b {color: #fff;}

/* tabs = segmented control */
div[data-testid="stTabs"] [role="tablist"] {gap: 4px !important; background: #111a2c !important; padding: 5px !important;
    border-radius: 14px !important; width: fit-content !important; border: none !important;}
div[data-testid="stTabs"] [role="tab"] {height: 40px !important; border-radius: 10px !important; padding: 0 22px !important;
    background: transparent !important; border: none !important; margin: 0 !important;}
div[data-testid="stTabs"] [role="tab"] p {font-weight: 600 !important; font-size: .95rem !important; color: #8291ab;}
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {background: #1f2b45 !important;}
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {color: #fff !important;}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"], div[data-testid="stTabs"] [data-baseweb="tab-border"] {
    display: none !important; height: 0 !important; background: transparent !important;}
div[data-testid="stTabs"] [role="tabpanel"] {padding-top: 22px;}

div[data-testid="stTabs"] .react-aria-SelectionIndicator {display: none !important;}
div[data-testid="stTabs"] [role="tablist"], div[data-testid="stTabs"] [role="tablist"] * {box-shadow: none !important; border-bottom: none !important;}
div[data-testid="stTabs"] [role="tablist"]::before, div[data-testid="stTabs"] [role="tablist"]::after {display: none !important;}

/* segmented controls (flight / column choice): soft pills, no borders */
[role="radiogroup"]:has(button[data-variant="segmented_control"]) {gap: 6px; border: none !important;}
button[data-variant="segmented_control"] {border: none !important; background: #18233a !important; color: #c3cee0 !important;
    border-radius: 10px !important; padding: 6px 16px !important; box-shadow: none !important;}
button[data-variant="segmented_control"][aria-checked="true"] {background: rgba(245,158,11,.16) !important;}
button[data-variant="segmented_control"][aria-checked="true"] p {color: #f59e0b !important; font-weight: 700 !important;}
section[data-testid="stSidebar"] {border-right: none !important; box-shadow: none !important;}
[data-testid="stSidebarResizeHandle"] {display: none !important;}
[data-testid="stBaseButton-primary"] {border: none !important; border-radius: 12px !important; font-weight: 700;}
[data-testid="stBaseButton-secondary"] {border: none !important; background: #18233a !important; border-radius: 12px !important;}

/* stat tiles: color only in the icon tile and the small note */
.stat {background: #111a2c; border-radius: 18px; padding: 18px 20px; display: flex; gap: 16px; align-items: center; height: 100%;}
.stat .ic {width: 48px; height: 48px; border-radius: 14px; display: flex; align-items: center; justify-content: center;
           font-size: 1.35rem; flex-shrink: 0;}
.stat .v {font-size: 1.75rem; font-weight: 800; color: #f8fafc; line-height: 1.1;}
.stat .l {font-size: .8rem; color: #8291ab; font-weight: 600;}
.stat .s {font-size: .76rem; font-weight: 600; margin-top: 2px;}

/* soft surfaces (st.container with a key starting by "surface" or "alert") */
div[class*="st-key-surface"], div[class*="st-key-alert"] {background: #111a2c; border-radius: 18px; padding: 18px 20px;}
div[class*="st-key-alert"] img, div[class*="st-key-surface"] img {border-radius: 10px;}
.sec {font-size: 1.02rem; font-weight: 700; color: #e8edf5; margin: 0 0 10px 0;}
.muted {color: #8291ab; font-size: .88rem;}

/* badges */
.badge {display: inline-flex; align-items: center; gap: 7px; border-radius: 999px; padding: 4px 11px;
        font-size: .78rem; font-weight: 700; white-space: nowrap;}
.badge::before {content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor;}

/* expanders without borders */
[data-testid="stExpander"] details {border: none; background: #111a2c; border-radius: 14px;}

/* farm map */
.farm {display: grid; grid-template-columns: 26px 1fr 14px 1fr; gap: 5px; font-size: .76rem;}
.farm .hd {text-align: center; color: #8291ab; font-weight: 700; letter-spacing: .08em; font-size: .7rem;}
.farm .rn {color: #4b5872; text-align: right; line-height: 24px; font-size: .7rem;}
.farm .tile {border-radius: 7px; text-align: center; font-weight: 700; line-height: 24px; white-space: nowrap; overflow: hidden;}
.farm .now {box-shadow: 0 0 0 2px #fff, 0 0 14px rgba(255,255,255,.35);}
.farm .aisle {background: repeating-linear-gradient(#26324a 0 4px, transparent 4px 9px); width: 2px; margin: 0 auto;}
.dir {color: #6b7a94; text-align: center; font-size: .74rem; margin-bottom: 6px;}

/* sidebar */
.brand {display: flex; gap: 12px; align-items: center; margin-bottom: 26px;}
.logo {width: 44px; height: 44px; border-radius: 13px; display: flex; align-items: center; justify-content: center; font-size: 1.4rem;
       background: linear-gradient(135deg, #f59e0b, #ea580c);}
.brand .n {font-size: 1.15rem; font-weight: 800; color: #f8fafc; line-height: 1.1;}
.brand .t {font-size: .78rem; color: #8291ab;}
.side-h {font-size: .68rem; font-weight: 800; letter-spacing: .12em; color: #56647e; margin: 22px 0 10px;}
.srow {display: flex; justify-content: space-between; align-items: center; padding: 7px 0; font-size: .86rem; color: #c3cee0;}
.lrow {display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 5px 0;}
.lrow span.d {color: #6b7a94; font-size: .74rem; text-align: right;}
.step {display: flex; gap: 10px; align-items: center; padding: 5px 0; font-size: .85rem; color: #c3cee0;}
.step .k {width: 22px; height: 22px; border-radius: 7px; background: #1a2540; color: #f59e0b; font-weight: 800;
          font-size: .72rem; display: flex; align-items: center; justify-content: center; flex-shrink: 0;}
</style>
""", unsafe_allow_html=True)

SHORT = {"Clean": "clean", "Bird-drop": "bird drop", "Dusty": "dust", "Physical-Damage": "broken",
         "Electrical-damage": "electrical", "Snow-Covered": "snow", "Uncertain": "check ?"}
BLUE, CYAN, AMBER, VIOLET = "#38bdf8", "#22d3ee", "#f59e0b", "#a78bfa"


def tint(hex_color, alpha):
    """'#rrggbb' -> 'rgba(r, g, b, alpha)': soft background of the same color."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def stat(label, value, color, icon, note=""):
    return (f'<div class="stat"><div class="ic" style="background:{tint(color, .16)};color:{color}">{icon}</div>'
            f'<div><div class="l">{label}</div><div class="v">{value}</div>'
            f'<div class="s" style="color:{color}">{note}</div></div></div>')


def show_stats(items):
    """items = list of (label, value, color, icon, note) -> one tile per column."""
    for col, item in zip(st.columns(len(items)), items):
        col.markdown(stat(*item), unsafe_allow_html=True)


def badge(action, text=None):
    c = HEX[action]
    return f'<span class="badge" style="background:{tint(c, .16)};color:{c}">{text or action}</span>'


def section(title, sub=""):
    st.markdown(f'<div class="sec">{title}</div>' + (f'<div class="muted" style="margin:-6px 0 12px">{sub}</div>'
                                                    if sub else ""), unsafe_allow_html=True)


def farm_map(reg, states=None, visible=(), default=None):
    """Bird's-eye map of the farm: one tile per panel row, colored by its state.
    Row 1 is at the bottom (first row the drone flies over), like in the video."""
    states = states or {}
    n_rows = max(int(p["id"][1:]) for p in reg["panels"])
    html = ['<div class="dir">▲ flight direction</div><div class="farm">',
            '<div></div><div class="hd">LEFT</div><div></div><div class="hd">RIGHT</div>']
    for row in range(n_rows, 0, -1):
        html.append(f'<div class="rn">{row:02d}</div>')
        for side in "LR":
            pid = f"{side}{row:02d}"
            label = states.get(pid)
            c = HEX[ACTION[label]] if label else default
            if pid in visible and c:                                   # panel in view now: solid color
                style = f"background:{c};color:#0b1220"
            elif c:
                style = f"background:{tint(c, .18)};color:{c}"
            else:                                                       # not inspected yet
                style = "background:#151f33;color:#4b5872"
            cls = "tile now" if pid in visible else "tile"
            text = f"{pid} · {SHORT[label]}" if label else pid
            html.append(f'<div class="{cls}" style="{style}">{text}</div>')
            if side == "L":
                html.append('<div class="aisle"></div>')
    html.append("</div>")
    return "".join(html)


def color_state(v):
    """Table cell style: soft background + colored text."""
    action = ACTION.get(v, "Re-fly needed") if isinstance(v, str) else None
    if not action:
        return ""
    return f"background-color:{tint(HEX[action], .18)};color:{HEX[action]};font-weight:600"


@st.cache_resource
def get_classifier():
    from classifier import DamageClassifier
    return DamageClassifier()


def flights():
    """All drone flights we can inspect: name -> (video, ground truth file)."""
    out = {"Day 0 · reference": (config.REFERENCE_VIDEO, config.FLIGHTS_DIR / "day00_truth.json")}
    for v in sorted(config.FLIGHTS_DIR.glob("day??.mp4")):
        out[f"Day {int(v.stem[3:])}"] = (v, v.with_name(f"{v.stem}_truth.json"))
    return out


reg = load_registry()
metrics = json.loads(config.METRICS_FILE.read_text()) if config.METRICS_FILE.exists() else None
n_flights = len(flights())

# ------------------------------------------------------------------ SIDEBAR
with st.sidebar:
    ok, ko = HEX["OK"], HEX["Repair needed"]
    status = [("Panel registry", f"{len(reg['panels'])} panels" if reg else "missing", ok if reg else ko),
              ("Damage classifier", f"{metrics['test_accuracy']:.0%} accuracy" if metrics else "missing",
               ok if metrics else ko),
              ("Drone flights", f"{n_flights} available", ok)]
    legend = {"OK": "clean", "Cleaning needed": "dust · bird drops", "Repair needed": "broken",
              "Manual check": "low confidence", "Re-fly needed": "not seen"}
    steps = ["Detection · HSV segmentation", "Tracking · ByteTrack", "Matching with the registry",
             "Classification · MobileNetV2", "Temporal voting"]
    st.markdown(
        '<div class="brand"><div class="logo">☀️</div><div><div class="n">SolarVision</div>'
        '<div class="t">Drone inspection of a solar farm</div></div></div>'
        '<div class="side-h">SYSTEM</div>'
        + "".join(f'<div class="srow"><span>{n}</span><span class="badge" style="background:{tint(c, .16)};color:{c}">'
                  f'{v}</span></div>' for n, v, c in status)
        + '<div class="side-h">STATUS LEGEND</div>'
        + "".join(f'<div class="lrow">{badge(a)}<span class="d">{m}</span></div>' for a, m in legend.items())
        + '<div class="side-h">PIPELINE</div>'
        + "".join(f'<div class="step"><span class="k">{i}</span>{s}</div>' for i, s in enumerate(steps, 1)),
        unsafe_allow_html=True)

# ------------------------------------------------------------------ HEADER
st.markdown(f"""
<div class="topbar">
  <div><h1>Solar farm inspection</h1>
       <div class="sub">The drone flies over the farm every 3 days. Every panel is detected, tracked, identified
       and checked for damage.</div></div>
  <div class="chips">
    <span class="chip">🗂️ <b>{len(reg['panels']) if reg else 0}</b> panels</span>
    <span class="chip">✈️ <b>{n_flights}</b> flights</span>
    <span class="chip">🧠 <b>{f"{metrics['test_accuracy']:.0%}" if metrics else "–"}</b> test accuracy</span>
  </div>
</div>""", unsafe_allow_html=True)

tab_reg, tab_live, tab_rep = st.tabs(["Panel registry", "Live inspection", "Reports"])

# ------------------------------------------------------------------ 1. REGISTRY
with tab_reg:
    if reg is None:
        st.info("No registry yet: build it below.")
    else:
        panels = reg["panels"]
        show_stats([("Registered panels", len(panels), BLUE, "🗂️", "permanent IDs"),
                    ("Left column", sum(p["id"][0] == "L" for p in panels), CYAN, "⬅️", "L01 → L20"),
                    ("Right column", sum(p["id"][0] == "R" for p in panels), AMBER, "➡️", "R01 → R20"),
                    ("Reference flight", f"{reg['n_frames']} frames", VIOLET, "🎞️", "day 0 · clean farm")])
        st.write("")
        c_map, c_thumbs = st.columns([1, 2.5], gap="medium")
        with c_map:
            with st.container(key="surface_regmap"):
                section("Farm map", "One tile per row of panels")
                st.markdown(farm_map(reg, default=BLUE), unsafe_allow_html=True)
        with c_thumbs:
            with st.container(key="surface_thumbs"):
                section("Panels seen by the drone",
                        "Detection + tracking run once on the reference flight. L = left column, R = right column, "
                        "numbered in the order the drone flies over them.")
                side = st.segmented_control("Column", ["Left (L)", "Right (R)"], default="Left (L)",
                                            label_visibility="collapsed") or "Left (L)"
                chosen = [p for p in panels if p["id"][0] == side[-2]]
                cols = st.columns(4)
                for i, p in enumerate(chosen):
                    with cols[i % 4]:
                        st.image(cv2.cvtColor(cv2.imread(str(config.DATA_DIR / p["thumb"])), cv2.COLOR_BGR2RGB),
                                 caption=f"{p['id']} · frames {p['first_frame']}–{p['last_frame']}")
        st.write("")
        with st.expander("📋 Registry table"):
            st.dataframe(pd.DataFrame([{k: p[k] for k in ("id", "side", "first_frame", "last_frame")}
                                       for p in panels]), hide_index=True)
    with st.expander("🔄 Rebuild the registry from the reference video"):
        if st.button("Build / rebuild the registry"):
            bar = st.progress(0.0, "Detecting and tracking panels...")
            build_registry(progress=lambda x: bar.progress(min(x, 1.0)))
            bar.empty()
            st.success("Registry saved.")
            st.rerun()

# ------------------------------------------------------------------ 2. LIVE INSPECTION
with tab_live:
    if reg is None or not config.MODEL_FILE.exists():
        st.warning("Build the registry (tab 1) and train the classifier (python train_classifier.py) first.")
    else:
        all_flights = flights()
        with st.container(key="surface_pick"):
            c_pick, c_go = st.columns([4, 1], vertical_alignment="bottom")
            with c_pick:
                choice = st.segmented_control("✈️ Drone flight to inspect", list(all_flights) + ["Upload a video"],
                                              default="Day 6") or "Day 6"
            video, truth_file = all_flights.get(choice, (None, None))
            if choice == "Upload a video":
                up = st.file_uploader("Video (same trajectory as the reference)", type=["mp4", "avi", "mov"])
                if up:
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                    tmp.write(up.read())
                    video = tmp.name
            start = c_go.button("▶  Start inspection", type="primary", disabled=not video, width="stretch")

        just_ran = False
        if not (video and start) and not st.session_state.get("last"):
            st.markdown('<div class="muted" style="padding:40px 0;text-align:center">Choose a flight and press '
                        '<b>Start inspection</b>: the video, the live farm map and the results appear here.</div>',
                        unsafe_allow_html=True)
        if video and start:
            just_ran = True
            from inspection import Inspector, save_report
            cap = cv2.VideoCapture(str(video))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            insp = Inspector(reg, get_classifier(), fps=cap.get(cv2.CAP_PROP_FPS) or 30)

            st.write("")
            c_video, c_map = st.columns([2.6, 1], gap="medium")
            with c_video:
                with st.container(key="surface_video"):
                    section(f"Live video · {choice}")
                    frame_box = st.empty()
                    bar = st.progress(0.0)
            with c_map:
                with st.container(key="surface_livemap"):
                    section("Live farm map", "White outline = panel in view")
                    map_box = st.empty()
            i, t0 = 0, time.time()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.resize(frame, (config.FRAME_W, config.FRAME_H))
                annotated = insp.process(frame, i)
                small = cv2.resize(annotated, (960, 540))                  # lighter to send to the browser
                frame_box.image(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), output_format="JPEG")
                bar.progress(min((i + 1) / n, 1.0),
                             f"frame {i + 1}/{n} · {len(insp.visible)} panels in view · "
                             f"{(i + 1) / (time.time() - t0):.1f} fps")
                if i % 5 == 0:
                    states = {pid: insp.state(pid)[0] for pid in insp.panels if insp.votes[pid]}
                    map_box.markdown(farm_map(reg, states, insp.visible), unsafe_allow_html=True)
                i += 1
            cap.release()

            rows = insp.report()
            states = {r["panel"]: r["state"] for r in rows if r["n_observations"]}
            map_box.markdown(farm_map(reg, states), unsafe_allow_html=True)
            stamp = save_report(rows, choice if choice != "Upload a video" else "Uploaded video")
            truth = json.loads(truth_file.read_text()) if truth_file and truth_file.exists() else None
            evidence = {pid: crop for pid, (_, crop) in insp.evidence.items()}
            st.session_state["last"] = {"flight": choice, "stamp": stamp, "rows": rows,
                                        "truth": truth, "evidence": evidence}

        # ---- results of the last inspection (kept on screen after the video)
        last = st.session_state.get("last")
        if last:
            from inspection import evaluate
            rows, truth = last["rows"], last["truth"]
            df = pd.DataFrame(rows)
            count = df.action.value_counts()
            st.write("")
            section(f"Results · {last['flight']}", f"Inspection saved {last['stamp'].replace('_', ' ')}")
            show_stats([("OK", count.get("OK", 0), HEX["OK"], "✅", "clean panels"),
                        ("Cleaning needed", count.get("Cleaning needed", 0), HEX["Cleaning needed"], "🧽",
                         "dust · bird drops"),
                        ("Repair needed", count.get("Repair needed", 0), HEX["Repair needed"], "🔧", "broken"),
                        ("Manual check", count.get("Manual check", 0), HEX["Manual check"], "🔍", "low confidence"),
                        ("Coverage", f"{(df.n_observations > 0).mean():.0%}", BLUE, "📡", "panels seen")])

            if truth:
                ev = evaluate(rows, truth)
                st.write("")
                show_stats([("Accuracy vs ground truth", f"{ev['accuracy']:.0%}", BLUE, "🎯", "exact state per panel"),
                            ("Damaged panels found", f"{ev['found']} / {ev['n_damaged']}", HEX["OK"], "🛰️",
                             "damage not missed"),
                            ("False alarms", f"{ev['false_alarms']} / {ev['n_clean']}", HEX["Repair needed"], "🚫",
                             "clean panel sent to maintenance")])

            bad = [r for r in rows if r["action"] in ("Cleaning needed", "Repair needed", "Manual check")]
            st.write("")
            if just_ran:                                      # the live map is still on screen above
                c_a = st.container()
            else:
                c_m, c_a = st.columns([1, 2.6], gap="medium")
                with c_m:
                    with st.container(key="surface_resmap"):
                        section("Farm map")
                        st.markdown(farm_map(reg, {r["panel"]: r["state"] for r in rows if r["n_observations"]}),
                                    unsafe_allow_html=True)
            with c_a:
                section("Alerts · panels that need maintenance" if bad else "No alert: every panel is OK",
                        "Most damaged view of each panel during the flight" if bad else "")
                cols = st.columns(3)
                for k, r in enumerate(bad):
                    with cols[k % 3]:
                        with st.container(key=f"alert_{r['panel']}"):
                            crop = last["evidence"].get(r["panel"])
                            if crop is not None:
                                st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                            st.markdown(f"<div style='display:flex;justify-content:space-between;align-items:center'>"
                                        f"<b style='font-size:1.05rem'>{r['panel']}</b>{badge(r['action'])}</div>"
                                        f"<div class='muted'>{r['state']} · confidence {r['confidence']:.0%}</div>",
                                        unsafe_allow_html=True)

            st.write("")
            with st.expander("📋 Full result table"):
                if truth:
                    df["truth"] = df.panel.map(truth)
                    df["correct"] = (df.state == df.truth).map({True: "✅", False: "❌"})
                st.dataframe(df.style.map(color_state, subset=["state"]), hide_index=True, height=420)

# ------------------------------------------------------------------ 3. REPORTS
with tab_rep:
    from inspection import load_history
    hist = load_history()
    if not hist:
        st.info("No inspection yet: run one in the Live inspection tab.")
    else:
        c_hist, c_chg = st.columns([1.5, 1], gap="medium")
        with c_hist:
            with st.container(key="surface_hist"):
                section("Inspection history", "One column per flight, one row per panel")
                table = pd.DataFrame({f"{h['video']} · {h['date'][5:16].replace('_', ' ')}":
                                      {r["panel"]: r["state"] for r in h["panels"]} for h in hist})
                st.dataframe(table.style.map(color_state), height=460)
        with c_chg:
            with st.container(key="surface_changes"):
                if len(hist) >= 2:
                    a, b = hist[-2], hist[-1]
                    before = {r["panel"]: r["state"] for r in a["panels"]}
                    changes = [{"panel": r["panel"], "before": before.get(r["panel"]), "now": r["state"]}
                               for r in b["panels"] if before.get(r["panel"]) != r["state"]]
                    section(f"Changes · {a['video']} → {b['video']}", "Effect of maintenance and new damage")
                    if changes:
                        st.dataframe(pd.DataFrame(changes).style.map(color_state, subset=["before", "now"]),
                                     hide_index=True)
                    else:
                        st.write("No change.")
                else:
                    section("Changes between flights", "Run a second inspection to compare two flights")
                if st.button("🗑️ Clear history"):
                    for f in (config.DATA_DIR / "inspections").glob("*.json"):
                        f.unlink()
                    st.rerun()

    st.write("")
    section("Damage classifier evaluation", "Test set = images never seen during training")
    if metrics:
        show_stats([("Test accuracy (all)", f"{metrics['test_accuracy']:.1%}", BLUE, "🧠",
                     f"{metrics['n_test']} test images"),
                    ("Kaggle close-ups", f"{metrics.get('test_accuracy_kaggle', 0):.1%}", VIOLET, "📷",
                     "photos from the ground"),
                    ("Aerial crops (our drone)", f"{metrics.get('test_accuracy_aerial', 0):.1%}", HEX["OK"], "🛰️",
                     "panels seen from the drone")])
        st.write("")
        with st.container(key="surface_metrics"):
            section("Per-class results",
                    f"Train {metrics['n_train']} · validation {metrics['n_val']} · test {metrics['n_test']} images")
            rep = pd.DataFrame(metrics["report"]).T.drop(index=["accuracy"], errors="ignore").round(2)
            st.dataframe(rep.style.format("{:.2f}").background_gradient(
                cmap="Greens", subset=["precision", "recall", "f1-score"]))
            c1, c2 = st.columns(2)
            c1.image(str(config.DATA_DIR / "confusion_matrix.png"))
            c2.image(str(config.DATA_DIR / "training_curves.png"))
