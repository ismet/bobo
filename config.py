"""Application-level constants and styling."""

# Map of fuel-name fragments (Turkish + ASCII variants) to the canonical
# resource-type label shown in the UI. Order matters: the first hit wins, so
# more specific keys (e.g. "İTHAL KÖMÜR") must come before more general ones.
FUEL_MAP: dict[str, str] = {
    "HES": "Hydro",
    "GES": "Solar",
    "RES": "Wind",
    "JES": "Geothermal",
    "BES": "Biogas/Biomass",
    "BİYOGAZ": "Biogas/Biomass",
    "BIOGAZ": "Biogas/Biomass",
    "BİOKÜTLE": "Biogas/Biomass",
    "BIOKUTLE": "Biogas/Biomass",
    "BİYOKÜTLE": "Biogas/Biomass",
    "DG": "Natural Gas",
    "DOĞALGAZ": "Natural Gas",
    "DOGALGAZ": "Natural Gas",
    "LİNYİT": "Coal",
    "LINYIT": "Coal",
    "TAŞKÖMÜR": "Coal",
    "TASKOMUR": "Coal",
    "KÖMÜR": "Coal",
    "KOMUR": "Coal",
    "İTHAL KÖMÜR": "Imported Coal",
    "NÜKLEER": "Nuclear",
    "NUKLEER": "Nuclear",
    "TES": "Thermal",
}

# Responsive CSS to eliminate horizontal scrollbars on the sidebar & main panel.
RESPONSIVE_CSS = """
<style>
/* Allow the main container to shrink and never overflow horizontally */
.main .block-container {
    max-width: 100% !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
    overflow-x: hidden !important;
}

/* Prevent dataframe/table horizontal overflow */
.stDataFrame, [data-testid="stDataFrameResizable"] {
    width: 100% !important;
    max-width: 100% !important;
    overflow-x: auto !important;
}

/* Ensure ECharts (streamlit-echarts) containers fill width */
[data-testid="stElementContainer"] iframe,
[data-testid="stElementContainer"] > div > div {
    width: 100% !important;
    min-width: 100% !important;
}

/* Ensure charts scale to their parent and never spill out */
[data-testid="stArrowVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"] > div,
[data-testid="stArrowVegaLiteChart"] > div > div,
.vega-embed,
.vega-embed .chart-wrapper,
.vega-embed .marks,
.vega-embed svg,
.vega-embed canvas {
    width: 100% !important;
    max-width: 100% !important;
    overflow-x: hidden !important;
}

/* Prevent sidebar content from pushing out horizontally */
[data-testid="stSidebar"] {
    min-width: auto !important;
    max-width: 20rem !important;
}
[data-testid="stSidebar"] .block-container {
    overflow-x: hidden !important;
}

/* General overflow guard for the app root */
.reportview-container, .stApp {
    overflow-x: hidden !important;
}

/* Collapsed-sidebar fixes:
   - Make sidebar take zero layout width so main panel can expand fully.
   - Make the wrapper div (sibling of sidebar) grow to 100% width.
   - This also pulls the expand-arrow toolbar to the left edge. */
[data-testid="stSidebar"][aria-expanded="false"] {
    width: 0 !important;
    min-width: 0 !important;
    max-width: 0 !important;
    flex: 0 0 0px !important;
    overflow: hidden !important;
}
[data-testid="stSidebar"][aria-expanded="false"] + div {
    width: 100% !important;
    max-width: 100% !important;
    flex-grow: 1 !important;
}
</style>
"""
