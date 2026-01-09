import streamlit as st
import nflreadpy as nfl
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
import io

# --- PAGE CONFIG ---
st.set_page_config(page_title="NFL Betting Board", layout="wide")
st.title("🏈 NFL Live Betting Board")
st.markdown("""
**Instructions:**
1. Use the **"Matchup Settings"** table to change QBs or update Vegas Lines (Spread & Total).
2. The **"Live Projections"** table will instantly update with your new Model Lines.
3. Scroll down to **"Team Power Ratings"** to view the underlying ratings.
""")

# --- SIDEBAR SETTINGS ---
with st.sidebar:
    st.header("⚙️ Model Configuration")
    current_season = st.number_input("Season", value=2025)
    current_week = st.number_input("Week", value=19) # Playoffs
    
    st.divider()
    st.subheader("Decay Parameters")
    qb_decay = st.slider("QB Decay (Talent)", 0.90, 0.999, 0.99, help="Higher = History matters more")
    team_decay = st.slider("Team Decay (Recency)", 0.80, 0.99, 0.95, help="Lower = Only recent games matter")
    
    st.divider()
    st.subheader("Betting Rules")
    min_starts = st.number_input("Min Starts for Rating", value=3)
    edge_threshold = st.number_input("Std. Edge Required", value=2.0)
    key_val_threshold = st.number_input("Key Number Edge (3/7)", value=1.5)

# --- CACHED DATA LOADING ---
@st.cache_data
def load_data(seasons):
    schedule = nfl.load_schedules(seasons=seasons).to_pandas()
    stats = nfl.load_player_stats(seasons=seasons).to_pandas()
    if 'team' not in stats.columns: 
        stats['team'] = stats['recent_team']
    return schedule, stats

# --- MAIN APP LOGIC ---
try:
    # 1. LOAD & PREP
    schedule, stats = load_data([current_season-1, current_season])
    
    # Filter Valid Games for Training (Must have Result, Spread, AND Total)
    games = schedule[
        (schedule['game_type'].isin(['REG', 'POST'])) &
        (schedule['spread_line'].notnull()) &
        (schedule['total_line'].notnull()) &
        (schedule['result'].notnull())
    ].copy()
    
    # Get Current Slate
    current_slate = schedule[
        (schedule['season'] == current_season) & 
        (schedule['week'] == current_week)
    ].copy()

    # Normalize Signs (Negative = Favorite)
    games['market_line'] = -games['spread_line']
    current_slate['market_line'] = -current_slate['spread_line']

    # 2. MAP STARTERS
    passers = stats[stats['attempts'] > 0].sort_values('attempts', ascending=False)
    starters = passers.groupby(['season', 'week', 'team']).head(1)
    starter_map = {}
    for _, row in starters.iterrows():
        starter_map[(row['season'], row['week'], row['team'])] = row['player_display_name']

    def assign_starters(row):
        h = starter_map.get((row['season'], row['week'], row['home_team']))
        a = starter_map.get((row['season'], row['week'], row['away_team']))
        return pd.Series([h, a])

    games[['home_qb', 'away_qb']] = games.apply(assign_starters, axis=1)
    games = games.dropna(subset=['home_qb', 'away_qb']).copy()

    # Map Projected Starters for current week
    sorted_games = games.sort_values(['season', 'week'])
    last_qb_map = {}
    for _, row in sorted_games.iterrows():
        last_qb_map[row['home_team']] = row['home_qb']
        last_qb_map[row['away_team']] = row['away_qb']

    # --- REGRESSION MODELING PREP ---
    games['weight'] = games.apply(lambda x: qb_decay ** ((current_season - x['season']) * 52 + (current_week - x['week'])), axis=1)
    
    h_team = pd.get_dummies(games['home_team'], dtype=int)
    a_team = pd.get_dummies(games['away_team'], dtype=int)
    h_qb = pd.get_dummies(games['home_qb'], dtype=int)
    a_qb = pd.get_dummies(games['away_qb'], dtype=int)
    
    all_teams = sorted(list(set(h_team.columns).union(a_team.columns)))
    all_qbs = set(h_qb.columns).union(a_qb.columns)
    
    h_team = h_team.reindex(columns=all_teams, fill_value=0)
    a_team = a_team.reindex(columns=all_teams, fill_value=0)
    h_qb = h_qb.reindex(columns=all_qbs, fill_value=0)
    a_qb = a_qb.reindex(columns=all_qbs, fill_value=0)

    # -----------------------------------------------------------
    # MODEL 1: SPREAD (ATS) - The Subtractive Model
    # -----------------------------------------------------------
    # We use your existing logic: Stage 1 (QBs) -> Stage 2 (Teams)
    
    # Stage 1: QBs
    X_spread = pd.concat([h_team.sub(a_team), h_qb.sub(a_qb)], axis=1)
    X_spread['HFA'] = 1
    y_spread = games['market_line']
    
    clf_qbs = Ridge(alpha=1.5, fit_intercept=False)
    clf_qbs.fit(X_spread, y_spread, sample_weight=games['weight'])
    
    coefs = pd.Series(clf_qbs.coef_, index=X_spread.columns)
    qb_ratings = coefs[list(all_qbs)]
    qb_ratings = qb_ratings - qb_ratings.mean()
    qb_dict = qb_ratings.to_dict() # Spread QB Ratings

    # Stage 2: Teams (Residuals)
    games_s2 = games[games['season'] == current_season].copy()
    def remove_qb_impact(row):
        h_val = qb_dict.get(row['home_qb'], 0) 
        a_val = qb_dict.get(row['away_qb'], 0)
        return row['market_line'] - (h_val - a_val)
    
    games_s2['roster_line'] = games_s2.apply(remove_qb_impact, axis=1)
    games_s2['s2_weight'] = games_s2.apply(lambda x: team_decay ** (current_week - x['week']), axis=1)
    
    h_team_s2 = pd.get_dummies(games_s2['home_team'], dtype=int)
    a_team_s2 = pd.get_dummies(games_s2['away_team'], dtype=int)
    h_team_s2 = h_team_s2.reindex(columns=all_teams, fill_value=0)
    a_team_s2 = a_team_s2.reindex(columns=all_teams, fill_value=0)
    
    X_s2 = h_team_s2.sub(a_team_s2)
    X_s2['HFA'] = 1
    y_s2 = games_s2['roster_line']
    
    clf_teams = Ridge(alpha=1.0, fit_intercept=False)
    clf_teams.fit(X_s2, y_s2, sample_weight=games_s2['s2_weight'])
    
    coefs_s2 = pd.Series(clf_teams.coef_, index=X_s2.columns)
    hfa_final = coefs_s2['HFA']
    team_ratings = coefs_s2.drop('HFA')
    team_dict = team_ratings.to_dict() # Spread Team Ratings

    # -----------------------------------------------------------
    # MODEL 2: TOTALS (O/U) - The Additive Model
    # -----------------------------------------------------------
    # This model sums the ratings (Home + Away) to predict Total Points.
    # We run this simultaneously (Team + QB) to keep it robust.
    
    # Formula: Intercept (League Avg) + HomeTeam + AwayTeam + HomeQB + AwayQB
    X_total = pd.concat([h_team.add(a_team), h_qb.add(a_qb)], axis=1)
    y_total = games['total_line']
    
    # fit_intercept=True captures the League Average Total (~44 pts)
    clf_total = Ridge(alpha=1.5, fit_intercept=True)
    clf_total.fit(X_total, y_total, sample_weight=games['weight'])
    
    base_total_intercept = clf_total.intercept_
    coefs_total = pd.Series(clf_total.coef_, index=X_total.columns)
    
    ou_qb_dict = coefs_total[list(all_qbs)].to_dict()
    ou_team_dict = coefs_total[list(all_teams)].to_dict()

    # --- INTERACTIVE DASHBOARD LOGIC ---

    # 1. Prepare Inputs Table
    input_data = []
    
    for _, game in current_slate.iterrows():
        away_tm = game['away_team']
        home_tm = game['home_team']
        
        # Default QBs
        away_qb_def = last_qb_map.get(away_tm, "(Generic Backup)")
        home_qb_def = last_qb_map.get(home_tm, "(Generic Backup)")
        
        # Default Vegas
        vegas_spread = game['market_line'] if pd.notnull(game['market_line']) else 0.0
        vegas_total = game['total_line'] if pd.notnull(game['total_line']) else 45.0
        
        input_data.append({
            "Away Team": away_tm,
            "Away QB": away_qb_def,
            "Home Team": home_tm,
            "Home QB": home_qb_def,
            "Vegas (Home)": vegas_spread,
            "Vegas Total": vegas_total
        })
        
    input_df = pd.DataFrame(input_data)
    
    # List of QBs for Dropdown (Sorted Alphabetically)
    qb_options = sorted(list(qb_ratings.index))
    qb_options.insert(0, "(Generic Backup)")

    # 2. RENDER INPUT TABLE (Data Editor)
    st.subheader("1. Matchup Settings")
    st.caption("Double-click any QB to change them. Edit the Vegas Lines (Spread & Total) to match your sportsbook.")
    
    edited_df = st.data_editor(
        input_df,
        column_config={
            "Away QB": st.column_config.SelectboxColumn(
                "Away QB", options=qb_options, required=True
            ),
            "Home QB": st.column_config.SelectboxColumn(
                "Home QB", options=qb_options, required=True
            ),
            "Vegas (Home)": st.column_config.NumberColumn(
                "Vegas (Home)", help="-7.0 means Home Favored by 7", format="%.1f"
            ),
            "Vegas Total": st.column_config.NumberColumn(
                "Vegas Total", help="The Over/Under Line", format="%.1f"
            )
        },
        disabled=["Away Team", "Home Team"],
        hide_index=True,
        num_rows="fixed"
    )

    # 3. CALCULATE RESULTS LIVE
    results_data = []
    
    for _, row in edited_df.iterrows():
        a_tm = row['Away Team']
        h_tm = row['Home Team']
        a_qb = row['Away QB']
        h_qb = row['Home QB']
        vegas_line = row['Vegas (Home)']
        vegas_total = row['Vegas Total']
        
        # --- SPREAD CALC ---
        r_a_tm = team_dict.get(a_tm, 0)
        r_h_tm = team_dict.get(h_tm, 0)
        r_a_qb = qb_dict.get(a_qb, 0)
        r_h_qb = qb_dict.get(h_qb, 0)
        
        model_line = (r_h_tm + r_h_qb + hfa_final) - (r_a_tm + r_a_qb)
        edge = model_line - vegas_line
        
        # Key Number Logic
        is_key = False
        if (model_line - 3) * (vegas_line - 3) < 0: is_key = True
        if (model_line - 7) * (vegas_line - 7) < 0: is_key = True
        if (model_line + 3) * (vegas_line + 3) < 0: is_key = True
        if (model_line + 7) * (vegas_line + 7) < 0: is_key = True
        req_edge = key_val_threshold if is_key else edge_threshold
        
        signal = "PASS"
        if edge < -req_edge: signal = f"BET {h_tm}"
        elif edge > req_edge: signal = f"BET {a_tm}"

        # --- TOTALS CALC ---
        # Get O/U Ratings
        t_a_tm = ou_team_dict.get(a_tm, 0)
        t_h_tm = ou_team_dict.get(h_tm, 0)
        t_a_qb = ou_qb_dict.get(a_qb, 0)
        t_h_qb = ou_qb_dict.get(h_qb, 0)
        
        # Formula: Intercept + Home + Away
        model_total = base_total_intercept + t_h_tm + t_a_tm + t_h_qb + t_a_qb
        
        # Edge Logic: (Model - Vegas)
        # If Model (50) > Vegas (45) -> Edge +5 -> BET OVER
        total_edge = model_total - vegas_total
        
        # Total Signal (Uses same edge threshold as Spread for simplicity)
        total_signal = "PASS"
        if total_edge > edge_threshold:
            total_signal = "BET OVER"
        elif total_edge < -edge_threshold:
            total_signal = "BET UNDER"

        results_data.append({
            "Matchup": f"{a_tm} @ {h_tm}",
            "Model Line": round(model_line, 1),
            "Vegas Line": vegas_line,
            "Edge": round(edge, 1),
            "SIGNAL": signal,
            "Model Total": round(model_total, 1),
            "Vegas Total": vegas_total,
            "Total Edge": round(total_edge, 1),
            "TOTAL PICK": total_signal
        })
        
    results_df = pd.DataFrame(results_data)

    # 4. RENDER RESULTS TABLE
    st.subheader("2. Live Projections")
    
    def highlight_picks(row):
        styles = [''] * len(row)
        # Highlight Spread Pick
        if 'BET' in str(row['SIGNAL']):
            styles[4] = 'background-color: #d4edda; color: #155724; font-weight: bold'
        # Highlight Total Pick
        if 'BET' in str(row['TOTAL PICK']):
            styles[8] = 'background-color: #cce5ff; color: #004085; font-weight: bold'
        return styles

    st.dataframe(
        results_df.style.apply(highlight_picks, axis=1),
        hide_index=True,
        use_container_width=True
    )
    
    # 5. POWER RATINGS (Spread Only - for clarity)
    st.divider()
    st.subheader("3. Team Power Ratings (Spread)")
    st.caption("These ratings determine the Spread. (Totals ratings are calculated separately in the background).")

    # A. Build the Base Table
    power_data = []
    for team in all_teams:
        default_qb = last_qb_map.get(team, "(Generic Backup)")
        power_data.append({
            "Team": team,
            "Quarterback": default_qb,
        })
    
    power_df_base = pd.DataFrame(power_data)

    # B. Render Data Editor
    edited_power_df = st.data_editor(
        power_df_base,
        column_config={
            "Quarterback": st.column_config.SelectboxColumn(
                "Quarterback", options=qb_options, required=True, width="medium"
            ),
            "Team": st.column_config.TextColumn("Team", disabled=True)
        },
        hide_index=True,
        use_container_width=True,
        key="power_ratings_editor"
    )

    # C. Calculate Ratings
    def get_total_rating(row):
        t_rate = team_dict.get(row['Team'], 0)
        q_rate = qb_dict.get(row['Quarterback'], 0)
        return t_rate + q_rate

    edited_power_df['Team Rating'] = edited_power_df['Team'].map(team_dict)
    edited_power_df['QB Rating'] = edited_power_df['Quarterback'].map(qb_dict).fillna(0)
    edited_power_df['Total Power Rating'] = edited_power_df.apply(get_total_rating, axis=1)
    
    # Sort
    final_power_display = edited_power_df.sort_values('Total Power Rating', ascending=True)

    # D. Style
    def get_rating_color(val):
        color = '#d4edda' if val < 0 else '#f8d7da'
        text_color = '#155724' if val < 0 else '#721c24'
        return f'background-color: {color}; color: {text_color}'

    st.dataframe(
        final_power_display.style.map(get_rating_color, subset=['Team Rating', 'QB Rating', 'Total Power Rating'])
                                 .format("{:.2f}", subset=['Team Rating', 'QB Rating', 'Total Power Rating']),
        hide_index=True,
        use_container_width=True,
        height=600
    )

    # 6. EXCEL DOWNLOAD
    st.divider()
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
        edited_df.to_excel(writer, sheet_name='Settings', index=False)
        results_df.to_excel(writer, sheet_name='Projections', index=False)
        final_power_display.to_excel(writer, sheet_name='Spread_Ratings', index=False)
        
    st.download_button(
        label="Download All Data to Excel",
        data=buffer,
        file_name=f"NFL_Projections_Week_{current_week}.xlsx"
    )

except Exception as e:
    st.error(f"Error: {e}")
