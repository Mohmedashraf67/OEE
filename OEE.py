import sys
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io

# ══════════════════════════════════════════════════════════════════════════════
# PORTABLE PATH HELPER  (works both in dev and inside a PyInstaller EXE)
# ══════════════════════════════════════════════════════════════════════════════
def resource_path(relative_path: str) -> str:
    """Return the absolute path to a bundled resource.

    - When running normally (python app.py) it returns the path relative to
      the directory that contains app.py.
    - When running as a frozen PyInstaller bundle it returns the path inside
      the temporary _MEIPASS extraction folder.
    """
    if getattr(sys, "frozen", False):          # running inside PyInstaller EXE
        base = sys._MEIPASS                     # type: ignore[attr-defined]
    else:                                       # running normally
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, relative_path)


# ══════════════════════════════════════════════════════════════════════════════
# USER-DATA DIRECTORY  (writable at runtime, outside the frozen bundle)
# ══════════════════════════════════════════════════════════════════════════════
def user_data_dir() -> str:
    """Return a writable directory next to the EXE (or next to app.py in dev).

    Files written here (uploaded data, exports) survive between runs.
    """
    if getattr(sys, "frozen", False):
        # Place user data next to the .exe file
        exe_dir = os.path.dirname(sys.executable)
    else:
        exe_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(exe_dir, "oee_data")
    os.makedirs(data_dir, exist_ok=True)
    return data_dir


# ══════════════════════════════════════════════════════════════════════════════
# DATA VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
REQUIRED_COLUMNS = [
    "Date", "Shift", "Machine", "Production_Line", "Product",
    "Planned_Production_Time", "Planned_Downtime", "Unplanned_Downtime",
    "Operating_Time", "Ideal_Cycle_Time", "Actual_Cycle_Time",
    "Total_Units_Produced", "Good_Units", "Defective_Units", "Target_Production",
]

def validate_dataframe(df):
    errors, warnings = [], []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing columns: {', '.join(missing)}")
    if "Date" in df.columns:
        try:
            df["Date"] = pd.to_datetime(df["Date"])
        except Exception:
            errors.append("Column 'Date' cannot be parsed as date.")
    nulls = df.isnull().sum()
    for col, cnt in nulls[nulls > len(df) * 0.2].items():
        warnings.append(f"Column '{col}' has {cnt} missing values ({cnt/len(df)*100:.1f}%)")
    return errors, warnings


# ══════════════════════════════════════════════════════════════════════════════
# OEE CALCULATIONS
# ══════════════════════════════════════════════════════════════════════════════
def compute_oee(df):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    if "Availability" not in df.columns:
        df["Availability"] = (df["Operating_Time"] / df["Planned_Production_Time"] * 100).clip(0, 100)
    if "Performance" not in df.columns:
        df["Performance"] = ((df["Ideal_Cycle_Time"] * df["Total_Units_Produced"]) / df["Operating_Time"] * 100).clip(0, 100)
    if "Quality" not in df.columns:
        df["Quality"] = (df["Good_Units"] / df["Total_Units_Produced"] * 100).clip(0, 100)
    if "OEE" not in df.columns:
        df["OEE"] = (df["Availability"] / 100) * (df["Performance"] / 100) * (df["Quality"] / 100) * 100
    if "Scrap_Units" not in df.columns:
        df["Scrap_Units"] = df["Defective_Units"]
    df["Scrap_Rate"] = (df["Scrap_Units"] / df["Total_Units_Produced"] * 100).fillna(0)
    df["Production_Achievement"] = (df["Total_Units_Produced"] / df["Target_Production"] * 100).clip(0, 150)
    df["Loss_Breakdowns"]     = df["Unplanned_Downtime"]
    df["Loss_Setup"]          = df["Planned_Downtime"] * 0.6
    df["Loss_SmallStops"]     = (df["Planned_Production_Time"] - df["Operating_Time"] - df["Unplanned_Downtime"] - df["Planned_Downtime"]).clip(0)
    df["Loss_ReducedSpeed"]   = ((df["Actual_Cycle_Time"] - df["Ideal_Cycle_Time"]) * df["Total_Units_Produced"]).clip(0)
    df["Loss_ProcessDefects"] = df["Defective_Units"] * df["Ideal_Cycle_Time"] * 0.7
    df["Loss_StartupLoss"]    = df["Planned_Production_Time"] * 0.01
    return df

def get_top_kpis(df):
    return {
        "oee":                    round(df["OEE"].mean(), 1),
        "availability":           round(df["Availability"].mean(), 1),
        "performance":            round(df["Performance"].mean(), 1),
        "quality":                round(df["Quality"].mean(), 1),
        "planned_time":           int(df["Planned_Production_Time"].sum()),
        "actual_run_time":        int(df["Operating_Time"].sum()),
        "total_production":       int(df["Total_Units_Produced"].sum()),
        "good_units":             int(df["Good_Units"].sum()),
        "defective_units":        int(df["Defective_Units"].sum()),
        "scrap_rate":             round(df["Scrap_Rate"].mean(), 2),
        "target_production":      int(df["Target_Production"].sum()),
        "production_achievement": round(df["Production_Achievement"].mean(), 1),
    }

def get_six_big_losses(df):
    losses = {
        "Breakdowns":          df["Loss_Breakdowns"].sum(),
        "Setup & Adjustments": df["Loss_Setup"].sum(),
        "Small Stops":         df["Loss_SmallStops"].sum(),
        "Reduced Speed":       df["Loss_ReducedSpeed"].sum(),
        "Process Defects":     df["Loss_ProcessDefects"].sum(),
        "Startup Losses":      df["Loss_StartupLoss"].sum(),
    }
    total = sum(losses.values())
    return pd.DataFrame({
        "Loss_Type":  list(losses.keys()),
        "Minutes":    [round(v, 1) for v in losses.values()],
        "Percentage": [round(v / total * 100, 1) if total > 0 else 0 for v in losses.values()],
    }).sort_values("Minutes", ascending=False)

def get_bottleneck_machines(df, top_n=3):
    m = df.groupby("Machine")["OEE"].mean().reset_index()
    m.columns = ["Machine", "OEE"]
    m["Status"] = m["OEE"].apply(lambda x: "Critical" if x < 60 else ("Warning" if x < 75 else "Good"))
    return m.sort_values("OEE").head(top_n)

def get_auto_insights(df, downtime_df=None):
    insights = []
    overall_oee = df["OEE"].mean()
    if overall_oee < 65:
        insights.append({"type": "danger",  "icon": "🔴", "text": f"Overall OEE is {overall_oee:.1f}% — below the World Class benchmark of 85%"})
    elif overall_oee < 75:
        insights.append({"type": "warning", "icon": "🟡", "text": f"OEE is {overall_oee:.1f}% — room for improvement to reach 85% World Class"})
    else:
        insights.append({"type": "success", "icon": "🟢", "text": f"OEE is {overall_oee:.1f}% — approaching World Class performance!"})
    worst_machine = df.groupby("Machine")["OEE"].mean().idxmin()
    worst_oee     = df.groupby("Machine")["OEE"].mean().min()
    insights.append({"type": "warning", "icon": "⚙️", "text": f"Machine {worst_machine} has the lowest OEE at {worst_oee:.1f}% — prioritize for maintenance review"})
    if df["Unplanned_Downtime"].mean() > 60:
        insights.append({"type": "danger", "icon": "⏱️", "text": f"Average unplanned downtime is {df['Unplanned_Downtime'].mean():.0f} min/shift — investigate breakdown causes"})
    avg_quality = df["Quality"].mean()
    if avg_quality < 95:
        wqm = df.groupby("Machine")["Quality"].mean().idxmin()
        insights.append({"type": "warning", "icon": "🏭", "text": f"Quality on machine {wqm} is dragging overall quality to {avg_quality:.1f}%"})
    if len(df["Date"].unique()) > 7:
        recent   = df[df["Date"] >= df["Date"].max() - pd.Timedelta(days=7)]["OEE"].mean()
        previous = df[df["Date"] <  df["Date"].max() - pd.Timedelta(days=7)]["OEE"].mean()
        delta = recent - previous
        if abs(delta) > 2:
            d = "increased" if delta > 0 else "dropped"
            insights.append({"type": "success" if delta > 0 else "warning",
                              "icon": "📈" if delta > 0 else "📉",
                              "text": f"OEE {d} by {abs(delta):.1f}% in the last 7 days vs prior period"})
    shift_oee = df.groupby("Shift")["OEE"].mean()
    if shift_oee.max() - shift_oee.min() > 5:
        insights.append({"type": "info", "icon": "🕐",
                          "text": f"{shift_oee.idxmax()} shift outperforms {shift_oee.idxmin()} shift by {shift_oee.max()-shift_oee.min():.1f}% OEE"})
    return insights


# ══════════════════════════════════════════════════════════════════════════════
# COLOR PALETTES
# ══════════════════════════════════════════════════════════════════════════════
PALETTES = {
    "Professional Blue": {
        "primary": "#2563EB", "secondary": "#3B82F6", "accent": "#06B6D4",
        "success": "#10B981", "warning": "#F59E0B", "danger": "#EF4444",
        "bg": "#F8FAFC", "card": "#FFFFFF", "text": "#1E293B",
        "chart": ["#2563EB","#3B82F6","#06B6D4","#10B981","#F59E0B","#EF4444"],
    },
    "Industrial": {
        "primary": "#1F2937", "secondary": "#4B5563", "accent": "#F59E0B",
        "success": "#10B981", "warning": "#F59E0B", "danger": "#EF4444",
        "bg": "#F5F5F5", "card": "#FFFFFF", "text": "#111827",
        "chart": ["#1F2937","#4B5563","#F59E0B","#10B981","#EF4444","#3B82F6"],
    },
    "Modern Teal": {
        "primary": "#0D9488", "secondary": "#14B8A6", "accent": "#2DD4BF",
        "success": "#22C55E", "warning": "#F59E0B", "danger": "#EF4444",
        "bg": "#F9FAFB", "card": "#FFFFFF", "text": "#1F2937",
        "chart": ["#0D9488","#14B8A6","#22C55E","#F59E0B","#EF4444","#3B82F6"],
    },
    "Purple Tech": {
        "primary": "#7C3AED", "secondary": "#8B5CF6", "accent": "#A78BFA",
        "success": "#10B981", "warning": "#F97316", "danger": "#EF4444",
        "bg": "#FAFAFF", "card": "#FFFFFF", "text": "#1F2937",
        "chart": ["#7C3AED","#8B5CF6","#06B6D4","#10B981","#F97316","#EF4444"],
    },
    "Data Green": {
        "primary": "#16A34A", "secondary": "#22C55E", "accent": "#4ADE80",
        "success": "#22C55E", "warning": "#F59E0B", "danger": "#EF4444",
        "bg": "#F0FDF4", "card": "#FFFFFF", "text": "#1F2937",
        "chart": ["#16A34A","#22C55E","#84CC16","#06B6D4","#F97316","#EF4444"],
    },
    "Minimal Gray": {
        "primary": "#374151", "secondary": "#6B7280", "accent": "#3B82F6",
        "success": "#10B981", "warning": "#F59E0B", "danger": "#EF4444",
        "bg": "#F9FAFB", "card": "#FFFFFF", "text": "#111827",
        "chart": ["#374151","#6B7280","#3B82F6","#10B981","#F59E0B","#EF4444"],
    },
}

T = "plotly_white"
def c(pal): return PALETTES.get(pal, PALETTES["Professional Blue"])


# ══════════════════════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════════════════════
def oee_gauge(value, title, pal):
    col = c(pal)["danger"] if value < 60 else (c(pal)["warning"] if value < 75 else c(pal)["success"])
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=value,
        delta={"reference": 85, "valueformat": ".1f", "suffix": "%"},
        title={"text": title, "font": {"size": 14}},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": col, "thickness": 0.3},
               "steps": [{"range":[0,60],"color":"#FEE2E2"},{"range":[60,75],"color":"#FEF3C7"},{"range":[75,100],"color":"#D1FAE5"}],
               "threshold": {"line":{"color":"#6B7280","width":2},"thickness":0.75,"value":85}},
        number={"suffix":"%","valueformat":".1f"},
    ))
    fig.update_layout(height=220, margin=dict(t=40,b=10,l=20,r=20), template=T)
    return fig

def oee_trend(df, pal):
    daily = df.groupby("Date")[["OEE","Availability","Performance","Quality"]].mean().reset_index()
    fig = go.Figure()
    for col, color in zip(["OEE","Availability","Performance","Quality"], c(pal)["chart"][:4]):
        fig.add_trace(go.Scatter(x=daily["Date"], y=daily[col], name=col,
                                 line=dict(color=color, width=2 if col=="OEE" else 1.5), mode="lines"))
    fig.add_hline(y=85, line_dash="dash", line_color="#6B7280", annotation_text="World Class 85%")
    fig.update_layout(title="OEE Trend Over Time", template=T, height=320,
                      yaxis=dict(range=[0,105],ticksuffix="%"), legend=dict(orientation="h",y=-0.2))
    return fig

def oee_by_machine(df, pal):
    md = df.groupby("Machine")["OEE"].mean().reset_index().sort_values("OEE")
    md["Color"] = md["OEE"].apply(lambda x: c(pal)["danger"] if x<60 else (c(pal)["warning"] if x<75 else c(pal)["success"]))
    fig = go.Figure(go.Bar(x=md["OEE"], y=md["Machine"], orientation="h",
                           marker_color=md["Color"],
                           text=md["OEE"].apply(lambda x: f"{x:.1f}%"), textposition="outside"))
    fig.add_vline(x=85, line_dash="dash", line_color="#6B7280", annotation_text="85%")
    fig.update_layout(title="OEE by Machine", template=T, height=350, xaxis=dict(range=[0,105],ticksuffix="%"))
    return fig

def oee_by_line_shift(df, pal):
    data = df.groupby(["Production_Line","Shift"])["OEE"].mean().reset_index()
    fig = px.bar(data, x="Production_Line", y="OEE", color="Shift", barmode="group",
                 color_discrete_sequence=c(pal)["chart"], title="OEE by Line & Shift", template=T)
    fig.update_layout(height=320, yaxis_ticksuffix="%")
    return fig

def oee_heatmap(df, pal):
    df2 = df.copy()
    df2["Week"] = pd.to_datetime(df2["Date"]).dt.isocalendar().week.astype(str)
    pivot = df2.pivot_table(values="OEE", index="Machine", columns="Week", aggfunc="mean")
    fig = px.imshow(pivot, text_auto=".1f", aspect="auto",
                    color_continuous_scale=["#FEE2E2","#FEF3C7","#D1FAE5"],
                    title="OEE Heatmap (Machine × Week)", template=T)
    fig.update_layout(height=350)
    return fig

def downtime_by_reason(ddf, pal):
    data = ddf.groupby("Reason")["Duration_Minutes"].sum().reset_index().sort_values("Duration_Minutes", ascending=False)
    fig = px.bar(data, x="Duration_Minutes", y="Reason", orientation="h",
                 color="Duration_Minutes", color_continuous_scale=["#DBEAFE", c(pal)["primary"]],
                 title="Downtime by Reason (min)", template=T)
    fig.update_layout(height=320, coloraxis_showscale=False)
    return fig

def downtime_by_machine(ddf, pal):
    data = ddf.groupby("Machine")["Duration_Minutes"].sum().reset_index().sort_values("Duration_Minutes", ascending=False)
    fig = px.bar(data, x="Machine", y="Duration_Minutes",
                 color="Duration_Minutes", color_continuous_scale=["#DBEAFE", c(pal)["danger"]],
                 title="Total Downtime by Machine", template=T)
    fig.update_layout(height=300, coloraxis_showscale=False)
    return fig

def downtime_trend(ddf, pal):
    ddf = ddf.copy(); ddf["Date"] = pd.to_datetime(ddf["Date"])
    daily = ddf.groupby(["Date","Reason"])["Duration_Minutes"].sum().reset_index()
    fig = px.area(daily, x="Date", y="Duration_Minutes", color="Reason",
                  color_discrete_sequence=c(pal)["chart"], title="Downtime Trend by Reason", template=T)
    fig.update_layout(height=320)
    return fig

def downtime_pareto(ddf, pal):
    data = ddf.groupby("Reason")["Duration_Minutes"].sum().reset_index().sort_values("Duration_Minutes", ascending=False)
    data["Cumulative_%"] = data["Duration_Minutes"].cumsum() / data["Duration_Minutes"].sum() * 100
    fig = make_subplots(specs=[[{"secondary_y":True}]])
    fig.add_trace(go.Bar(x=data["Reason"], y=data["Duration_Minutes"], name="Duration", marker_color=c(pal)["primary"]), secondary_y=False)
    fig.add_trace(go.Scatter(x=data["Reason"], y=data["Cumulative_%"], name="Cumulative %",
                             line=dict(color=c(pal)["accent"],width=2), mode="lines+markers"), secondary_y=True)
    fig.add_hline(y=80, line_dash="dash", line_color=c(pal)["warning"], annotation_text="80%", secondary_y=True)
    fig.update_layout(title="Downtime Pareto", template=T, height=320)
    fig.update_yaxes(title_text="Duration (min)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative %", ticksuffix="%", secondary_y=True)
    return fig

def production_vs_target(df, pal):
    daily = df.groupby("Date")[["Total_Units_Produced","Target_Production"]].sum().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=daily["Date"], y=daily["Total_Units_Produced"], name="Actual", marker_color=c(pal)["primary"]))
    fig.add_trace(go.Scatter(x=daily["Date"], y=daily["Target_Production"], name="Target",
                             line=dict(color=c(pal)["danger"],width=2,dash="dash"), mode="lines"))
    fig.update_layout(title="Production vs Target", template=T, height=320)
    return fig

def production_by_shift(df, pal):
    data = df.groupby("Shift")["Total_Units_Produced"].sum().reset_index()
    fig = px.pie(data, values="Total_Units_Produced", names="Shift",
                 color_discrete_sequence=c(pal)["chart"], title="Production by Shift", hole=0.45, template=T)
    fig.update_layout(height=300)
    return fig

def quality_trend(df, pal):
    daily = df.groupby("Date")[["Quality","Scrap_Rate"]].mean().reset_index()
    fig = make_subplots(specs=[[{"secondary_y":True}]])
    fig.add_trace(go.Scatter(x=daily["Date"], y=daily["Quality"], name="Quality %",
                             line=dict(color=c(pal)["success"],width=2), mode="lines"), secondary_y=False)
    fig.add_trace(go.Bar(x=daily["Date"], y=daily["Scrap_Rate"], name="Scrap Rate %",
                         marker_color=c(pal)["danger"], opacity=0.5), secondary_y=True)
    fig.update_layout(title="Quality & Scrap Rate Trend", template=T, height=320)
    fig.update_yaxes(ticksuffix="%", secondary_y=False)
    fig.update_yaxes(ticksuffix="%", secondary_y=True)
    return fig

def six_big_losses_chart(losses_df, pal):
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Distribution","Minutes by Type"],
                        specs=[[{"type":"pie"},{"type":"bar"}]])
    fig.add_trace(go.Pie(labels=losses_df["Loss_Type"], values=losses_df["Minutes"],
                         hole=0.4, marker_colors=c(pal)["chart"]), row=1, col=1)
    fig.add_trace(go.Bar(x=losses_df["Loss_Type"], y=losses_df["Minutes"],
                         marker_color=c(pal)["chart"][:len(losses_df)],
                         text=losses_df["Percentage"].apply(lambda x: f"{x:.1f}%"),
                         textposition="outside"), row=1, col=2)
    fig.update_layout(title="Six Big Losses Analysis", template=T, height=350, showlegend=False)
    return fig

def machine_detail(df, machine, pal):
    daily = df[df["Machine"]==machine].groupby("Date")[["OEE","Availability","Performance","Quality"]].mean().reset_index()
    fig = go.Figure()
    for col, color in zip(["OEE","Availability","Performance","Quality"], c(pal)["chart"][:4]):
        fig.add_trace(go.Scatter(x=daily["Date"], y=daily[col], name=col,
                                 line=dict(color=color,width=2), mode="lines+markers"))
    fig.update_layout(title=f"Machine {machine} — OEE Trend", template=T, height=320, yaxis_ticksuffix="%")
    return fig

def shift_comparison(df, pal):
    data = df.groupby("Shift")[["OEE","Availability","Performance","Quality"]].mean().reset_index()
    fig = go.Figure()
    for col, color in zip(["OEE","Availability","Performance","Quality"], c(pal)["chart"][:4]):
        fig.add_trace(go.Bar(name=col, x=data["Shift"], y=data[col], marker_color=color))
    fig.update_layout(title="OEE Components by Shift", barmode="group", template=T, height=320, yaxis_ticksuffix="%")
    return fig

def performance_vs_ideal(df, pal):
    md = df.groupby("Machine").agg(Actual=("Total_Units_Produced","sum"), Target=("Target_Production","sum")).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Actual", x=md["Machine"], y=md["Actual"], marker_color=c(pal)["primary"]))
    fig.add_trace(go.Bar(name="Target", x=md["Machine"], y=md["Target"], marker_color=c(pal)["secondary"], opacity=0.5))
    fig.update_layout(title="Actual vs Target by Machine", barmode="group", template=T, height=320)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG & CSS
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="OEE Analytics Pro", page_icon=":material/factory:", layout="wide")

def inject_css(pal):
    cl = c(pal)
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
    .main {{ background:{cl['bg']}; }}
    .kpi-card  {{ background:{cl['card']}; border:1px solid #E5E7EB; border-radius:12px;
                  padding:1.1rem 1.2rem; text-align:center; box-shadow:0 1px 3px rgba(0,0,0,0.06); }}
    .kpi-label {{ font-size:0.72rem; font-weight:600; text-transform:uppercase;
                  letter-spacing:0.08em; color:#6B7280; margin-bottom:4px; }}
    .kpi-value {{ font-size:2rem; font-weight:700; color:{cl['primary']}; line-height:1; }}
    .kpi-sub   {{ font-size:0.75rem; color:#9CA3AF; margin-top:4px; }}
    .kpi-good  {{ color:{cl['success']} !important; }}
    .kpi-warn  {{ color:{cl['warning']} !important; }}
    .kpi-bad   {{ color:{cl['danger']}  !important; }}
    .insight-card    {{ padding:0.75rem 1rem; border-radius:10px; margin-bottom:8px;
                        font-size:0.9rem; font-weight:500; border-left:4px solid; }}
    .insight-success {{ background:#F0FDF4; border-color:#22C55E; color:#166534; }}
    .insight-warning {{ background:#FFFBEB; border-color:#F59E0B; color:#92400E; }}
    .insight-danger  {{ background:#FEF2F2; border-color:#EF4444; color:#991B1B; }}
    .insight-info    {{ background:#EFF6FF; border-color:#3B82F6; color:#1E40AF; }}
    .page-title {{ font-size:1.6rem; font-weight:700; color:{cl['text']}; margin-bottom:0.15rem; }}
    .page-sub   {{ font-size:0.85rem; color:#9CA3AF; margin-bottom:1.2rem; }}
    div[data-testid="stSidebarNav"] {{ display:none; }}
    .stButton > button {{ text-align:left !important; justify-content:flex-start !important; }}
    .nav-active > button {{ background:{cl['primary']}22 !important; color:{cl['primary']} !important;
                            font-weight:600 !important; border-left:3px solid {cl['primary']} !important; }}
    .filter-label {{ font-size:0.7rem; font-weight:600; text-transform:uppercase;
                     letter-spacing:0.06em; color:#9CA3AF; margin-bottom:2px; }}
    .active-filter {{ background:{cl['primary']}15; border:1px solid {cl['primary']}40;
                      border-radius:6px; padding:4px 8px; font-size:0.78rem;
                      color:{cl['primary']}; font-weight:500; display:inline-block; margin:2px; }}
    </style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
for key, val in [("df",None),("downtime_df",None),("quality_df",None),
                 ("palette","Professional Blue"),("page","Overview")]:
    if key not in st.session_state:
        st.session_state[key] = val


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## OEE Analytics Pro")
    st.divider()
    palette = st.selectbox("Color Palette", list(PALETTES.keys()),
                           index=list(PALETTES.keys()).index(st.session_state.palette))
    st.session_state.palette = palette
    inject_css(palette)

    if st.session_state.df is not None:
        st.divider()
        st.markdown("### Navigation")
        for icon, name in [("Overview","Overview"),("OEE Analysis","OEE Analysis"),("Downtime","Downtime"),
                            ("Performance","Performance"),("Quality","Quality"),("Machines","Machines"),
                            ("Shifts","Shifts"),("Six Big Losses","Six Big Losses"),("Production","Production"),
                            ("Insights","Insights"),("Export","Export")]:
            if st.button(f"{name}", key=f"nav_{name}", use_container_width=True):
                st.session_state.page = name

        st.divider()
        st.markdown("### Filters")
        df_full = st.session_state.df
        d_min, d_max = df_full["Date"].min().date(), df_full["Date"].max().date()
        date_range  = st.date_input("Date Range", value=(d_min,d_max), min_value=d_min, max_value=d_max)
        sel_machine = st.multiselect("Machine",         sorted(df_full["Machine"].unique()))
        sel_line    = st.multiselect("Production Line", sorted(df_full["Production_Line"].unique()))
        sel_shift   = st.multiselect("Shift",           sorted(df_full["Shift"].unique()))
        sel_product = st.multiselect("Product",         sorted(df_full["Product"].unique()) if "Product" in df_full else [])

        fdf = df_full.copy()
        if len(date_range) == 2:
            fdf = fdf[(fdf["Date"].dt.date >= date_range[0]) & (fdf["Date"].dt.date <= date_range[1])]
        if sel_machine: fdf = fdf[fdf["Machine"].isin(sel_machine)]
        if sel_line:    fdf = fdf[fdf["Production_Line"].isin(sel_line)]
        if sel_shift:   fdf = fdf[fdf["Shift"].isin(sel_shift)]
        if sel_product: fdf = fdf[fdf["Product"].isin(sel_product)]
        st.session_state.filtered_df = fdf

        for attr, src in [("filtered_ddf","downtime_df"),("filtered_qdf","quality_df")]:
            raw = st.session_state[src]
            if raw is not None:
                tmp = raw.copy(); tmp["Date"] = pd.to_datetime(tmp["Date"])
                if len(date_range)==2:
                    tmp = tmp[(tmp["Date"].dt.date >= date_range[0]) & (tmp["Date"].dt.date <= date_range[1])]
                if sel_machine: tmp = tmp[tmp["Machine"].isin(sel_machine)]
                st.session_state[attr] = tmp
            else:
                st.session_state[attr] = None

        st.divider()
        if st.button("Reset / New Data", use_container_width=True):
            for k in ["df","downtime_df","quality_df","filtered_df","filtered_ddf","filtered_qdf"]:
                st.session_state[k] = None
            st.session_state.page = "Overview"
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def kpi_card(label, value, unit="", sub="", color_class=""):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value {color_class}">{value}{unit}</div>
        <div class="kpi-sub">{sub}</div>
    </div>""", unsafe_allow_html=True)

def oee_color(v): return "kpi-bad" if v < 60 else ("kpi-warn" if v < 75 else "kpi-good")

def show_insight(ins):
    st.markdown(f'<div class="insight-card insight-{ins["type"]}">{ins["text"]}</div>',
                unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# UPLOAD PAGE
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.df is None:
    st.markdown('<p class="page-title">OEE Analytics Pro</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Upload your production data to get instant OEE insights</p>', unsafe_allow_html=True)
    st.markdown("""
    <div style="display:flex;align-items:center;gap:12px;margin-bottom:24px;flex-wrap:wrap;">
        <span style="background:#2563EB;color:white;border-radius:50%;width:28px;height:28px;
              display:inline-flex;align-items:center;justify-content:center;font-weight:700;">1</span>
        <span style="font-weight:600;">Upload Data</span>
        <span style="color:#D1D5DB;">→</span>
        <span style="background:#E5E7EB;color:#9CA3AF;border-radius:50%;width:28px;height:28px;
              display:inline-flex;align-items:center;justify-content:center;font-weight:700;">2</span>
        <span style="color:#9CA3AF;">Validate</span>
        <span style="color:#D1D5DB;">→</span>
        <span style="background:#E5E7EB;color:#9CA3AF;border-radius:50%;width:28px;height:28px;
              display:inline-flex;align-items:center;justify-content:center;font-weight:700;">3</span>
        <span style="color:#9CA3AF;">Dashboard</span>
        <span style="color:#D1D5DB;">→</span>
        <span style="background:#E5E7EB;color:#9CA3AF;border-radius:50%;width:28px;height:28px;
              display:inline-flex;align-items:center;justify-content:center;font-weight:700;">4</span>
        <span style="color:#9CA3AF;">Insights</span>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns([3,2], gap="large")
    with col1:
        st.markdown("#### Upload Your Data")
        uploaded = st.file_uploader("Production data (CSV or Excel)", type=["csv","xlsx","xls"])
        if uploaded:
            with st.spinner("Reading file..."):
                df_raw = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
            with st.spinner("Validating data..."):
                errors, warns = validate_dataframe(df_raw)
            if errors:
                st.error("Data Errors Found")
                for e in errors: st.markdown(f"• {e}")
                st.info("Download the template on the right, fill it in, and re-upload.")
            else:
                if warns:
                    st.warning("Data Warnings")
                    for w in warns: st.markdown(f"• {w}")
                with st.spinner("Computing OEE metrics..."):
                    df_proc = compute_oee(df_raw)
                st.session_state.df = df_proc
                st.session_state.page = "Overview"
                date_range_str = f"{df_proc['Date'].min().date()} → {df_proc['Date'].max().date()}"
                st.success(
                    f"Loaded successfully — "
                    f"{df_proc.shape[0]:,} rows · "
                    f"{df_proc['Machine'].nunique()} machines · "
                    f"{df_proc['Production_Line'].nunique()} lines · "
                    f"Period: {date_range_str}"
                )
                st.rerun()
    with col2:
        st.markdown("#### Required Columns")
        for col in REQUIRED_COLUMNS: st.markdown(f"• `{col}`")
        st.divider()
        sample_data = {
            "Date":                   ["2024-01-01","2024-01-01","2024-01-01","2024-01-02","2024-01-02","2024-01-02","2024-01-03","2024-01-03","2024-01-03","2024-01-04"],
            "Shift":                  ["Morning","Afternoon","Night","Morning","Afternoon","Night","Morning","Afternoon","Night","Morning"],
            "Machine":                ["M01","M02","M01","M03","M02","M03","M04","M04","M01","M03"],
            "Production_Line":        ["Line 1","Line 1","Line 1","Line 2","Line 1","Line 2","Line 2","Line 2","Line 1","Line 2"],
            "Product":                ["Product A","Product B","Product A","Product C","Product B","Product A","Product C","Product B","Product C","Product A"],
            "Planned_Production_Time":[480,480,480,480,480,480,480,480,480,480],
            "Planned_Downtime":       [30,25,40,35,20,30,25,45,30,20],
            "Unplanned_Downtime":     [45,20,60,15,80,35,10,50,25,40],
            "Operating_Time":         [405,435,380,430,380,415,445,385,425,420],
            "Ideal_Cycle_Time":       [2.0,2.5,2.0,3.0,2.5,2.0,3.0,2.5,2.0,3.0],
            "Actual_Cycle_Time":      [2.3,2.7,2.5,3.2,3.1,2.2,3.1,2.9,2.1,3.4],
            "Total_Units_Produced":   [176,161,152,134,122,188,143,132,202,123],
            "Good_Units":             [168,157,144,130,115,182,139,126,196,118],
            "Defective_Units":        [8,4,8,4,7,6,4,6,6,5],
            "Target_Production":      [200,192,200,160,192,200,160,192,200,160],
        }
        buf = io.BytesIO()
        pd.DataFrame(sample_data).to_excel(buf, index=False)
        st.download_button("Download Excel Template", data=buf.getvalue(),
                           file_name="oee_template.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
df   = st.session_state.get("filtered_df",  st.session_state.df)
ddf  = st.session_state.get("filtered_ddf", st.session_state.downtime_df)
qdf  = st.session_state.get("filtered_qdf", st.session_state.quality_df)
pal  = st.session_state.palette
page = st.session_state.page
kpis = get_top_kpis(df)

def show_active_filters():
    df_full = st.session_state.df
    tags = []
    if df is not None and df_full is not None and len(df) < len(df_full):
        tags.append(f"Showing {len(df):,} of {len(df_full):,} rows")
    if "sel_machine" in st.session_state and st.session_state.get("sel_machine"):
        tags.append("Machine: " + ", ".join(st.session_state.sel_machine))
    if tags:
        badges = " ".join(f'<span class="active-filter">{t}</span>' for t in tags)
        st.markdown(f'<div style="margin-bottom:12px">{badges}</div>', unsafe_allow_html=True)

def kpi_row():
    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi_card("Overall OEE",  kpis["oee"],                "%","Target: 85%",               oee_color(kpis["oee"]))
    with c2: kpi_card("Availability", kpis["availability"],        "%","Uptime ratio",               oee_color(kpis["availability"]))
    with c3: kpi_card("Performance",  kpis["performance"],         "%","Speed ratio",                oee_color(kpis["performance"]))
    with c4: kpi_card("Quality",      kpis["quality"],             "%","Good units ratio",           oee_color(kpis["quality"]))
    st.markdown("<br>", unsafe_allow_html=True)
    c5,c6,c7,c8 = st.columns(4)
    with c5: kpi_card("Total Production", f"{kpis['total_production']:,}", "","units produced")
    with c6: kpi_card("Good Units",       f"{kpis['good_units']:,}",       "",f"Defects: {kpis['defective_units']:,}")
    with c7: kpi_card("Scrap Rate",       kpis["scrap_rate"],              "%","avg across period")
    with c8: kpi_card("Achievement",      kpis["production_achievement"],  "%","vs target")

# ── Overview ──────────────────────────────────────────────────────────────────
if page == "Overview":
    st.markdown('<p class="page-title">Overview</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">High-level snapshot of your factory performance</p>', unsafe_allow_html=True)
    show_active_filters()
    kpi_row(); st.divider()
    c1,c2 = st.columns([2,1])
    with c1: st.plotly_chart(oee_trend(df,pal), use_container_width=True)
    with c2:
        for m,l in [("OEE","OEE"),("Availability","Availability"),("Performance","Performance"),("Quality","Quality")]:
            st.plotly_chart(oee_gauge(round(df[m].mean(),1),l,pal), use_container_width=True)
    c3,c4 = st.columns(2)
    with c3: st.plotly_chart(oee_by_machine(df,pal), use_container_width=True)
    with c4: st.plotly_chart(oee_by_line_shift(df,pal), use_container_width=True)
    st.divider(); st.markdown("### Insights")
    for ins in get_auto_insights(df,ddf): show_insight(ins)

# ── OEE Analysis ──────────────────────────────────────────────────────────────
elif page == "OEE Analysis":
    st.markdown('<p class="page-title">OEE Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Detailed OEE breakdown</p>', unsafe_allow_html=True)
    show_active_filters()
    kpi_row(); st.divider()
    st.plotly_chart(oee_trend(df,pal), use_container_width=True)
    c1,c2 = st.columns(2)
    with c1: st.plotly_chart(oee_by_machine(df,pal), use_container_width=True)
    with c2: st.plotly_chart(oee_heatmap(df,pal), use_container_width=True)
    st.plotly_chart(oee_by_line_shift(df,pal), use_container_width=True)
    st.markdown("#### Bottleneck Machines")
    for _, row in get_bottleneck_machines(df).iterrows():
        cols = st.columns([2,3,1])
        cols[0].markdown(f"**{row['Machine']}**")
        cols[1].progress(int(row["OEE"]))
        cols[2].markdown(row["Status"])

# ── Downtime ──────────────────────────────────────────────────────────────────
elif page == "Downtime":
    st.markdown('<p class="page-title">Downtime Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Identify and eliminate downtime causes</p>', unsafe_allow_html=True)
    show_active_filters()
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Planned Downtime",   f"{int(df['Planned_Downtime'].sum()):,} min")
    c2.metric("Unplanned Downtime", f"{int(df['Unplanned_Downtime'].sum()):,} min")
    c3.metric("Operating Time",     f"{int(df['Operating_Time'].sum()):,} min")
    c4.metric("Availability",       f"{kpis['availability']}%")
    if ddf is not None and len(ddf) > 0:
        c1,c2 = st.columns(2)
        with c1: st.plotly_chart(downtime_by_reason(ddf,pal), use_container_width=True)
        with c2: st.plotly_chart(downtime_by_machine(ddf,pal), use_container_width=True)
        st.plotly_chart(downtime_trend(ddf,pal), use_container_width=True)
        st.plotly_chart(downtime_pareto(ddf,pal), use_container_width=True)
    else:
        st.info("No downtime log available. Upload a downtime sheet to see detailed charts here.")

# ── Performance ───────────────────────────────────────────────────────────────
elif page == "Performance":
    st.markdown('<p class="page-title">Performance Analysis</p>', unsafe_allow_html=True)
    show_active_filters()
    st.markdown('<p class="page-sub">Are machines running at ideal speed?</p>', unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Performance",    f"{kpis['performance']}%")
    c2.metric("Total Units",    f"{kpis['total_production']:,}")
    c3.metric("Achievement",    f"{kpis['production_achievement']}%")
    c4.metric("Avg Cycle Time", f"{df['Actual_Cycle_Time'].mean():.2f} min")
    st.plotly_chart(performance_vs_ideal(df,pal), use_container_width=True)
    c1,c2 = st.columns(2)
    with c1:
        mp = df.groupby("Machine")["Performance"].mean().reset_index().sort_values("Performance")
        fig = px.bar(mp, x="Performance", y="Machine", orientation="h",
                     color="Performance", color_continuous_scale=["#FEE2E2","#D1FAE5"],
                     title="Performance % by Machine", template=T)
        fig.update_layout(height=350, coloraxis_showscale=False, xaxis_ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        dp = df.groupby("Date")["Performance"].mean().reset_index()
        fig2 = go.Figure(go.Scatter(x=dp["Date"], y=dp["Performance"], fill="tozeroy",
                                    line_color=c(pal)["primary"], fillcolor=c(pal)["primary"]+"33"))
        fig2.add_hline(y=100, line_dash="dash", line_color="#6B7280")
        fig2.update_layout(title="Performance Trend", template=T, height=350, yaxis_ticksuffix="%")
        st.plotly_chart(fig2, use_container_width=True)

# ── Quality ───────────────────────────────────────────────────────────────────
elif page == "Quality":
    st.markdown('<p class="page-title">Quality Analysis</p>', unsafe_allow_html=True)
    show_active_filters()
    st.markdown('<p class="page-sub">Track defects, scrap, and rework</p>', unsafe_allow_html=True)
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Quality %",  f"{kpis['quality']}%")
    c2.metric("Good Units", f"{kpis['good_units']:,}")
    c3.metric("Defective",  f"{kpis['defective_units']:,}")
    c4.metric("Rework",     f"{int(df['Rework_Units'].sum()):,}" if "Rework_Units" in df else "—")
    c5.metric("Scrap Rate", f"{kpis['scrap_rate']}%")
    st.plotly_chart(quality_trend(df,pal), use_container_width=True)
    c1,c2 = st.columns(2)
    with c1:
        mq = df.groupby("Machine")["Quality"].mean().reset_index().sort_values("Quality")
        fig = px.bar(mq, x="Quality", y="Machine", orientation="h",
                     color="Quality", color_continuous_scale=["#FEE2E2","#D1FAE5"],
                     title="Quality % by Machine", template=T)
        fig.update_layout(height=320, coloraxis_showscale=False, xaxis_ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        if qdf is not None and len(qdf) > 0:
            md = qdf.groupby("Machine")["Quantity"].sum().reset_index().sort_values("Quantity", ascending=False)
            fig = px.bar(md, x="Machine", y="Quantity",
                         color="Quantity", color_continuous_scale=["#FEF9C3","#EF4444"],
                         title="Defects by Machine", template=T)
            fig.update_layout(height=320, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

# ── Machines ──────────────────────────────────────────────────────────────────
elif page == "Machines":
    st.markdown('<p class="page-title">Machine Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Drill down into individual machine performance</p>', unsafe_allow_html=True)
    sel = st.selectbox("Select Machine", sorted(df["Machine"].unique()))
    mdf = df[df["Machine"]==sel]
    mk  = get_top_kpis(mdf)
    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi_card("OEE",          mk["oee"],          "%",sel, oee_color(mk["oee"]))
    with c2: kpi_card("Availability",  mk["availability"], "%","",  oee_color(mk["availability"]))
    with c3: kpi_card("Performance",   mk["performance"],  "%","",  oee_color(mk["performance"]))
    with c4: kpi_card("Quality",       mk["quality"],      "%","",  oee_color(mk["quality"]))
    st.plotly_chart(machine_detail(df,sel,pal), use_container_width=True)
    c1,c2 = st.columns(2)
    with c1:
        sm = mdf.groupby("Shift")["OEE"].mean().reset_index()
        fig = px.bar(sm, x="Shift", y="OEE", color="Shift",
                     color_discrete_sequence=c(pal)["chart"],
                     title=f"{sel} OEE by Shift", template=T)
        fig.update_layout(height=300, yaxis_ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)
    with c2: st.plotly_chart(oee_by_machine(df,pal), use_container_width=True)

# ── Shifts ────────────────────────────────────────────────────────────────────
elif page == "Shifts":
    st.markdown('<p class="page-title">Shift Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Compare performance across shifts</p>', unsafe_allow_html=True)
    st.plotly_chart(shift_comparison(df,pal), use_container_width=True)
    c1,c2 = st.columns(2)
    with c1: st.plotly_chart(production_by_shift(df,pal), use_container_width=True)
    with c2:
        if ddf is not None and len(ddf) > 0:
            sd = ddf.groupby("Shift")["Duration_Minutes"].sum().reset_index()
            fig = px.bar(sd, x="Shift", y="Duration_Minutes", color="Shift",
                         color_discrete_sequence=c(pal)["chart"],
                         title="Downtime by Shift (min)", template=T)
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df.groupby("Shift").agg(
        OEE=("OEE","mean"), Availability=("Availability","mean"),
        Performance=("Performance","mean"), Quality=("Quality","mean"),
        Units=("Total_Units_Produced","sum"),
    ).round(1).reset_index(), use_container_width=True, hide_index=True)

# ── Six Big Losses ────────────────────────────────────────────────────────────
elif page == "Six Big Losses":
    st.markdown('<p class="page-title">Six Big Losses</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">TPM loss framework breakdown</p>', unsafe_allow_html=True)
    losses_df = get_six_big_losses(df)
    st.plotly_chart(six_big_losses_chart(losses_df,pal), use_container_width=True)
    c1,c2 = st.columns(2)
    with c1: st.dataframe(losses_df, use_container_width=True, hide_index=True)
    with c2:
        st.markdown(f"**Total Loss:** `{losses_df['Minutes'].sum():,.0f}` min")
        st.markdown(f"**Biggest:** `{losses_df.iloc[0]['Loss_Type']}` — `{losses_df.iloc[0]['Percentage']}%`")
        st.markdown("""
**Definitions:**
- **Breakdowns** — Unplanned stoppages
- **Setup & Adjustments** — Changeover time
- **Small Stops** — Idling < 10 min
- **Reduced Speed** — Below ideal speed
- **Process Defects** — Scrap & rework
- **Startup Losses** — Startup yield loss
        """)

# ── Production ────────────────────────────────────────────────────────────────
elif page == "Production":
    st.markdown('<p class="page-title">Production Overview</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Track production vs targets</p>', unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    c1.metric("Total Production", f"{kpis['total_production']:,}")
    c2.metric("Target",           f"{kpis['target_production']:,}")
    c3.metric("Achievement",      f"{kpis['production_achievement']}%")
    st.plotly_chart(production_vs_target(df,pal), use_container_width=True)
    c1,c2 = st.columns(2)
    with c1: st.plotly_chart(production_by_shift(df,pal), use_container_width=True)
    with c2:
        lp = df.groupby("Production_Line")["Total_Units_Produced"].sum().reset_index()
        fig = px.bar(lp, x="Production_Line", y="Total_Units_Produced",
                     color="Production_Line", color_discrete_sequence=c(pal)["chart"],
                     title="Production by Line", template=T)
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# ── Insights ──────────────────────────────────────────────────────────────────
elif page == "Insights":
    st.markdown('<p class="page-title">Insights</p>', unsafe_allow_html=True)
    show_active_filters()
    st.markdown('<p class="page-sub">Automatically generated observations from your data</p>', unsafe_allow_html=True)
    for ins in get_auto_insights(df,ddf): show_insight(ins)
    st.divider()
    st.markdown("### Machine Ranking")
    rank = df.groupby("Machine").agg(
        OEE=("OEE","mean"), Availability=("Availability","mean"),
        Performance=("Performance","mean"), Quality=("Quality","mean"),
        Units=("Total_Units_Produced","sum"),
    ).round(1).sort_values("OEE", ascending=False).reset_index()
    rank.insert(0,"Rank", range(1,len(rank)+1))
    rank["Status"] = rank["OEE"].apply(lambda x: "Good" if x>=75 else ("Warning" if x>=60 else "Critical"))
    st.dataframe(rank, use_container_width=True, hide_index=True)

# ── Export ────────────────────────────────────────────────────────────────────
elif page == "Export":
    st.markdown('<p class="page-title">Reports & Export</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Download your analysis results</p>', unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    with c1:
        st.markdown("#### Processed Data")
        buf = io.BytesIO()
        df.to_excel(buf, index=False, engine="openpyxl")
        st.download_button("Download Excel", data=buf.getvalue(), file_name="oee_data.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
        st.download_button("Download CSV", data=df.to_csv(index=False),
                           file_name="oee_data.csv", mime="text/csv", use_container_width=True)
    with c2:
        st.markdown("#### KPI Summary")
        kpi_df = pd.DataFrame([{"Metric":k.replace("_"," ").title(),"Value":v} for k,v in kpis.items()])
        buf2 = io.BytesIO()
        kpi_df.to_excel(buf2, index=False, engine="openpyxl")
        st.download_button("Download KPI Summary", data=buf2.getvalue(), file_name="oee_kpis.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
    st.divider()
    kpi_df = pd.DataFrame([{"Metric":k.replace("_"," ").title(),"Value":v} for k,v in kpis.items()])
    st.dataframe(kpi_df, use_container_width=True, hide_index=True)