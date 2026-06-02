"""
Against the Spread- an NFL favorite-cover explorer
==================================================

A user-facing Dash application that answers one question, how often does the
betting favorite actually cover the spread? The user reshapes the question by
era, team, role, venue and game type, and the four Plotly views update together.

Data: spreadspoke_scores.csv (NFL Scores and Betting Data, Toby Crabtree, Kaggle).

Run locally:
    pip install -r requirements.txt
    python app.py
then open http://127.0.0.1:8050 in a browser.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, callback, dcc, html

# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #
INK = "#16213e"
MUTED = "#5b6478"
PAPER = "#f7f5f0"
COVER = "#1b9e77"      # the selected side beats the spread
NO_COVER = "#d1495b"   # the selected side fails to cover
PUSH = "#8d99ae"       # result lands exactly on the number
GRID = "#e3e0d8"
REF = "#16213e"

FONT = "IBM Plex Sans, system-ui, sans-serif"

PLOT_LAYOUT = dict(
    font=dict(family=FONT, size=13, color=INK),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=60, r=24, t=64, b=52),
    hoverlabel=dict(font=dict(family=FONT, size=12), bgcolor="white"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)

# --------------------------------------------------------------------------- #
# Franchise mapping: betting IDs are franchise-constant, team names are not.
# --------------------------------------------------------------------------- #
NAME_TO_ID = {
    "Arizona Cardinals": "ARI", "Phoenix Cardinals": "ARI", "St. Louis Cardinals": "ARI",
    "Atlanta Falcons": "ATL",
    "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR",
    "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN",
    "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN",
    "Detroit Lions": "DET",
    "Green Bay Packers": "GB",
    "Houston Texans": "HOU",
    "Indianapolis Colts": "IND", "Baltimore Colts": "IND",
    "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC",
    "Los Angeles Chargers": "LAC", "San Diego Chargers": "LAC",
    "Los Angeles Rams": "LAR", "St. Louis Rams": "LAR",
    "Las Vegas Raiders": "LVR", "Los Angeles Raiders": "LVR", "Oakland Raiders": "LVR",
    "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "Boston Patriots": "NE",
    "New Orleans Saints": "NO",
    "New York Giants": "NYG",
    "New York Jets": "NYJ",
    "Philadelphia Eagles": "PHI",
    "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA",
    "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Tennessee Oilers": "TEN", "Houston Oilers": "TEN",
    "Washington Commanders": "WAS", "Washington Football Team": "WAS", "Washington Redskins": "WAS",
}

ID_TO_NAME = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LAC": "Los Angeles Chargers", "LAR": "Los Angeles Rams",
    "LVR": "Las Vegas Raiders", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers",
    "SF": "San Francisco 49ers", "SEA": "Seattle Seahawks", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}

# Over/under coverage only becomes reliable in 1979; spreads run from 1966.
# Floor the usable range at 1979 so every view has data.
SEASON_FLOOR = 1979

SPREAD_BINS = [-0.01, 3, 6, 9.5, 100]
SPREAD_LABELS = ["0 to 3", "3.5 to 6", "6.5 to 9.5", "10+"]


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def load_data() -> pd.DataFrame:
    """Load the betting data and derive the columns the app reasons about."""
    path = Path(__file__).resolve().parent / "data" / "spreadspoke_scores.csv"
    df = pd.read_csv(path)

    # Real-world betting columns carry annotated / blank strings, so coerce.
    df["over_under_line"] = pd.to_numeric(df["over_under_line"], errors="coerce")
    df["spread_favorite"] = pd.to_numeric(df["spread_favorite"], errors="coerce")

    # Keep only games with a real favorite and a real spread.
    df = df.dropna(subset=["team_favorite_id", "spread_favorite"])
    df = df[df["team_favorite_id"] != "PICK"]
    df = df[df["schedule_season"] >= SEASON_FLOOR].copy()

    # Which side was favored.
    df["home_id"] = df["team_home"].map(NAME_TO_ID)
    df["away_id"] = df["team_away"].map(NAME_TO_ID)
    df["fav_is_home"] = df["team_favorite_id"] == df["home_id"]

    fav_score = np.where(df["fav_is_home"], df["score_home"], df["score_away"])
    dog_score = np.where(df["fav_is_home"], df["score_away"], df["score_home"])
    df["fav_margin"] = fav_score - dog_score

    # spread_favorite is negative (the favorite gives points). The favorite
    # covers when its margin beats the number: fav_margin + spread > 0.
    df["cover_margin"] = df["fav_margin"] + df["spread_favorite"]
    df["fav_result"] = np.select(
        [df["cover_margin"] > 0, df["cover_margin"] < 0],
        ["cover", "no cover"], default="push",
    )

    df["spread_size"] = df["spread_favorite"].abs()
    df["spread_bucket"] = pd.cut(df["spread_size"], bins=SPREAD_BINS, labels=SPREAD_LABELS)

    # Totals (over/under).
    df["total_points"] = df["score_home"] + df["score_away"]
    df["ou_result"] = np.select(
        [df["total_points"] > df["over_under_line"], df["total_points"] < df["over_under_line"]],
        ["over", "under"], default="push",
    )
    df.loc[df["over_under_line"].isna(), "ou_result"] = np.nan

    df["fav_name"] = df["team_favorite_id"].map(ID_TO_NAME)
    df["dog_id"] = np.where(df["fav_is_home"], df["away_id"], df["home_id"])
    df["dog_name"] = df["dog_id"].map(ID_TO_NAME)
    df["season"] = df["schedule_season"].astype(int)
    return df


DF = load_data()
SEASON_MIN, SEASON_MAX = int(DF["season"].min()), int(DF["season"].max())


# --------------------------------------------------------------------------- #
# Filtering and the perspective metric
# --------------------------------------------------------------------------- #
def apply_filters(seasons, team, perspective, venue, game_types):
    d = DF[(DF["season"] >= seasons[0]) & (DF["season"] <= seasons[1])]

    if game_types:
        want_post = "post" in game_types
        want_reg = "reg" in game_types
        if want_post and not want_reg:
            d = d[d["schedule_playoff"] == True]   # noqa: E712
        elif want_reg and not want_post:
            d = d[d["schedule_playoff"] == False]  # noqa: E712
    else:
        d = d.iloc[0:0]

    if venue == "home":
        d = d[d["fav_is_home"] == True]   # noqa: E712
    elif venue == "road":
        d = d[d["fav_is_home"] == False]  # noqa: E712

    if team != "ALL":
        if perspective == "Favorites":
            d = d[d["team_favorite_id"] == team]
        else:  # Underdogs
            involved = (d["home_id"] == team) | (d["away_id"] == team)
            d = d[involved & (d["team_favorite_id"] != team)]

    d = d.copy()
    # The selected side's result. Underdog covers exactly when favorite does not.
    if perspective == "Favorites":
        d["side_result"] = d["fav_result"]
    else:
        d["side_result"] = d["fav_result"].map(
            {"cover": "no cover", "no cover": "cover", "push": "push"}
        )
    return d


def cover_rate(sub):
    """Cover percentage of the selected side, excluding pushes."""
    decided = sub[sub["side_result"] != "push"]
    if len(decided) == 0:
        return np.nan, 0, 0
    covers = int((decided["side_result"] == "cover").sum())
    return 100 * covers / len(decided), len(decided), int((sub["side_result"] == "push").sum())


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def empty_fig(message):
    fig = go.Figure()
    fig.update_layout(**PLOT_LAYOUT)
    fig.add_annotation(text=message, showarrow=False, font=dict(size=14, color=MUTED),
                       xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def fig_bar_by_spread(d, side):
    rows = []
    for label in SPREAD_LABELS:
        rate, n, _ = cover_rate(d[d["spread_bucket"] == label])
        rows.append((label, rate, n))
    bars = pd.DataFrame(rows, columns=["bucket", "rate", "n"])

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=bars["bucket"], y=bars["rate"],
        marker_color=COVER, marker_line_width=0,
        customdata=bars["n"],
        text=[f"{r:.0f}%" if pd.notna(r) else "" for r in bars["rate"]],
        textposition="outside", cliponaxis=False,
        hovertemplate="Spread %{x}<br>Cover rate %{y:.1f}%<br>%{customdata} decided games<extra></extra>",
    ))
    fig.add_hline(y=50, line=dict(color=REF, width=1, dash="dot"),
                  annotation_text="break even (50%)", annotation_position="top right",
                  annotation_font=dict(size=11, color=MUTED))
    fig.update_layout(**PLOT_LAYOUT, title=dict(text=f"{side} cover rate by spread size", x=0.01, xanchor="left", font=dict(size=16, color=INK)),
                      yaxis_title="cover rate", xaxis_title="spread (points)",
                      bargap=0.45, showlegend=False)
    fig.update_yaxes(ticksuffix="%", gridcolor=GRID, zeroline=False, range=[0, 100])
    fig.update_xaxes(showgrid=False)
    return fig


def fig_line_by_season(d, side):
    rows = []
    for season, sub in d.groupby("season"):
        rate, n, _ = cover_rate(sub)
        if n > 0:
            rows.append((season, rate, n))
    if not rows:
        return empty_fig("No games match these filters.")
    line = pd.DataFrame(rows, columns=["season", "rate", "n"]).sort_values("season")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=line["season"], y=line["rate"], mode="lines+markers",
        line=dict(color=COVER, width=2), marker=dict(size=5, color=COVER),
        customdata=line["n"],
        hovertemplate="%{x}<br>Cover rate %{y:.1f}%<br>%{customdata} decided games<extra></extra>",
    ))
    fig.add_hline(y=50, line=dict(color=REF, width=1, dash="dot"))
    fig.update_layout(**PLOT_LAYOUT, title=dict(text=f"{side} cover rate by season", x=0.01, xanchor="left", font=dict(size=16, color=INK)),
                      yaxis_title="cover rate", xaxis_title="season", showlegend=False)
    fig.update_yaxes(ticksuffix="%", gridcolor=GRID, zeroline=False, range=[0, 100])
    fig.update_xaxes(showgrid=False)
    return fig


def fig_hist_cover_margin(d, side):
    if len(d) == 0:
        return empty_fig("No games match these filters.")
    fig = go.Figure()
    order = [("cover", COVER, f"{side} covers"),
             ("no cover", NO_COVER, f"{side} misses"),
             ("push", PUSH, "push")]
    for result, color, name in order:
        sub = d[d["side_result"] == result]
        if len(sub):
            fig.add_trace(go.Histogram(
                x=sub["cover_margin"], name=name, marker_color=color,
                xbins=dict(size=3), opacity=0.85,
                hovertemplate=name + "<br>margin vs spread: %{x}<br>%{y} games<extra></extra>",
            ))
    fig.add_vline(x=0, line=dict(color=REF, width=1.5, dash="dot"))
    fig.update_layout(**PLOT_LAYOUT, barmode="stack",
                      title=dict(text="How far results land from the spread", x=0.01, xanchor="left", font=dict(size=16, color=INK)),
                      yaxis_title="games", xaxis_title="final margin minus the spread (favorite view)")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_xaxes(showgrid=False, zeroline=False)
    return fig


def fig_scatter_totals(d):
    sub = d.dropna(subset=["over_under_line", "ou_result"])
    if len(sub) == 0:
        return empty_fig("No totals data for these filters.")
    if len(sub) > 4000:
        sub = sub.sample(4000, random_state=7)

    fig = go.Figure()
    palette = {"over": COVER, "under": NO_COVER, "push": PUSH}
    for result in ["over", "under", "push"]:
        s = sub[sub["ou_result"] == result]
        if len(s):
            fig.add_trace(go.Scatter(
                x=s["over_under_line"], y=s["total_points"], mode="markers",
                name=result, marker=dict(size=5, color=palette[result], opacity=0.45),
                customdata=np.stack([s["fav_name"], s["dog_name"], s["season"]], axis=-1),
                hovertemplate=("%{customdata[0]} vs %{customdata[1]} (%{customdata[2]})"
                               "<br>line %{x}, scored %{y}<extra></extra>"),
            ))
    lo = float(min(sub["over_under_line"].min(), sub["total_points"].min()))
    hi = float(max(sub["over_under_line"].max(), sub["total_points"].max()))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="line = total",
                             line=dict(color=REF, width=1, dash="dot"), hoverinfo="skip"))
    fig.update_layout(**PLOT_LAYOUT, title=dict(text="Posted total vs points actually scored", x=0.01, xanchor="left", font=dict(size=16, color=INK)),
                      yaxis_title="points scored", xaxis_title="over/under line")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    return fig


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
team_options = [{"label": "All teams", "value": "ALL"}] + [
    {"label": name, "value": tid} for tid, name in sorted(ID_TO_NAME.items(), key=lambda x: x[1])
]
decade_marks = {y: str(y) for y in range(1980, SEASON_MAX + 1, 10)}
decade_marks[SEASON_MAX] = str(SEASON_MAX)

app = Dash(__name__, title="Against the Spread")
server = app.server

app.layout = html.Div(className="page", children=[
    html.Header(className="masthead", children=[
        html.P("NFL betting data, 1979 to present", className="kicker"),
        html.H1("Against the Spread"),
        html.P(className="standfirst", children=[
            "Bettors lay points on the favorite expecting it to win comfortably. ",
            "It does not always work out. Use the controls to ask how often the favorite ",
            "(or the underdog) actually beats the spread across eras, teams, venues and game types.",
        ]),
    ]),

    html.Div(className="layout", children=[
        html.Aside(className="controls", children=[
            html.Label("Seasons", className="ctl-label"),
            dcc.RangeSlider(
                id="season-range", min=SEASON_MIN, max=SEASON_MAX, step=1,
                value=[SEASON_MIN, SEASON_MAX], marks=decade_marks,
                tooltip={"placement": "bottom", "always_visible": False},
            ),

            html.Label("Team", className="ctl-label"),
            dcc.Dropdown(id="team", options=team_options, value="ALL", clearable=False),
            html.P("Pick a franchise to see only its games. Franchises keep their identity "
                   "through moves and renames.", className="ctl-help"),

            html.Label("Whose cover rate", className="ctl-label"),
            dcc.RadioItems(
                id="perspective",
                options=[{"label": "Favorites", "value": "Favorites"},
                         {"label": "Underdogs", "value": "Underdogs"}],
                value="Favorites", className="radio",
            ),

            html.Label("Favorite's venue", className="ctl-label"),
            dcc.RadioItems(
                id="venue",
                options=[{"label": "All games", "value": "all"},
                         {"label": "Favorite at home", "value": "home"},
                         {"label": "Favorite on the road", "value": "road"}],
                value="all", className="radio",
            ),

            html.Label("Game type", className="ctl-label"),
            dcc.Checklist(
                id="game-type",
                options=[{"label": "Regular season", "value": "reg"},
                         {"label": "Playoffs", "value": "post"}],
                value=["reg", "post"], className="radio",
            ),
        ]),

        html.Main(className="content", children=[
            html.Div(id="summary", className="summary"),
            html.Div(className="grid", children=[
                dcc.Graph(id="bar-spread", config={"displayModeBar": False}),
                dcc.Graph(id="line-season", config={"displayModeBar": False}),
                dcc.Graph(id="hist-margin", config={"displayModeBar": False}),
                dcc.Graph(id="scatter-totals", config={"displayModeBar": False}),
            ]),
            html.P(className="footnote", children=[
                "A cover means the side beat the spread; a push (result exactly on the number) "
                "is excluded from every rate. Totals views begin in 1979, when over/under lines "
                "become consistently available. Data: NFL Scores and Betting Data, Toby Crabtree.",
            ]),
        ]),
    ]),
])


# --------------------------------------------------------------------------- #
# Callback
# --------------------------------------------------------------------------- #
@callback(
    Output("summary", "children"),
    Output("bar-spread", "figure"),
    Output("line-season", "figure"),
    Output("hist-margin", "figure"),
    Output("scatter-totals", "figure"),
    Input("season-range", "value"),
    Input("team", "value"),
    Input("perspective", "value"),
    Input("venue", "value"),
    Input("game-type", "value"),
)
def update(seasons, team, perspective, venue, game_types):
    d = apply_filters(seasons, team, perspective, venue, game_types)
    side = "Favorite" if perspective == "Favorites" else "Underdog"

    rate, decided, pushes = cover_rate(d)
    if decided == 0:
        summary = html.Span("No games match the current filters. Loosen a control to continue.")
        blank = empty_fig("No games match these filters.")
        return summary, blank, blank, blank, fig_scatter_totals(d)

    team_label = "all teams" if team == "ALL" else ID_TO_NAME[team]
    summary = [
        html.Span(f"{rate:.1f}%", className="big-stat"),
        html.Span(
            f" {side.lower()} cover rate across {decided:,} decided games "
            f"({team_label}, {seasons[0]} to {seasons[1]}, {pushes:,} pushes set aside).",
            className="stat-context"),
    ]
    return (summary,
            fig_bar_by_spread(d, side),
            fig_line_by_season(d, side),
            fig_hist_cover_margin(d, side),
            fig_scatter_totals(d))


if __name__ == "__main__":
    app.run(debug=True)
