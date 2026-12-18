# OEE Dashboard

A Streamlit app that calculates Overall Equipment Effectiveness (OEE) from production data and shows where machines are losing time.

## What it does

You upload a CSV of production records. For each record the app works out the three OEE factors and the combined score:

- **Availability** = Operating_Time / Planned_Production_Time
- **Performance** = (Ideal_Cycle_Time x Total_Units_Produced) / Operating_Time
- **Quality** = Good_Units / Total_Units_Produced
- **OEE** = Availability x Performance x Quality

If the file already carries Availability, Performance, Quality or OEE columns, the app uses them instead of recalculating.

## What you get

- Overall OEE, availability, performance and quality for the whole file
- A machine ranking with each machine flagged Critical (under 60%), Warning (under 75%) or Good
- Trend and breakdown charts built with Plotly
- Written insight lines that point at the biggest losses

## Running it

```
pip install -r requirements.txt
streamlit run OEE.py
```

The script is also written to be frozen into a single Windows EXE with PyInstaller, with the uploaded data kept in a folder next to the executable.
