import streamlit as st
import pandas as pd
from datetime import datetime, time, timedelta
import re
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

st.set_page_config(page_title="Business Clarity Workshop - Attendance Matrix", layout="wide")

st.title("Workshop Engagement & Clustering Data Prep")

# Default exclude list
default_exclude_list = [
    "ashutosh.goenka123@gmail.com",
    "admin@yourdomain.com",
    "bewithruchi@gmail.com",
    "ruchigoenka1@gmail.com"
]
default_exclude_str = "\n".join(default_exclude_list)

# Default tracked keywords
default_keywords_list = ["BO", "BO1", "BO2", "BO3", "BO4", "AW", "AW1", "AW2", "AW3", "AW4", "AW5", "Leap"]
default_keywords_str = ", ".join(default_keywords_list)

col1, col2, col3, col4, col5, col6 = st.columns([1.1, 1.1, 0.85, 0.85, 1.2, 1.2])
with col1:
    uploaded_files = st.file_uploader("Upload Zoom Attendance Data", type=['csv', 'xlsx'], accept_multiple_files=True)
with col2:
    uploaded_chat_files = st.file_uploader("Upload Zoom Chat File (Optional)", type=['txt', 'csv', 'xlsx'], accept_multiple_files=True)
with col3:
    official_start_time = st.time_input("Official Start Time", value=time(10, 0))
with col4:
    # Default pitch time: 2.5 hours after 10:00 AM -> 12:30 PM
    pitch_start_time = st.time_input(
        "Pitching Start Time",
        value=time(12, 30),
        help="Defaults to 12:30 PM (2.5 hours after 10:00 AM start). Participants who left before this time are moved to Early Dropouts."
    )
with col5:
    exclude_emails_input = st.text_area(
        "Emails to Exclude (comma/line separated)", 
        value=default_exclude_str,
        placeholder="host@example.com\nadmin@example.com"
    )
with col6:
    keywords_input = st.text_area(
        "Keywords to Track (comma/line separated)",
        value=default_keywords_str,
        placeholder="BO, BO1, AW, Leap, WA, worth attending",
        help="Case-insensitive whole-word/phrase matching in Zoom chat messages."
    )

# Parse user-defined keywords (preserving order, removing duplicates case-insensitively)
raw_kw_tokens = [k.strip() for k in re.split(r'[,\n]+', keywords_input) if k.strip()]
TARGET_KEYWORDS = []
seen_kw_lower = set()
for kw in raw_kw_tokens:
    if kw.lower() not in seen_kw_lower:
        seen_kw_lower.add(kw.lower())
        TARGET_KEYWORDS.append(kw)

# Identify which tracked keywords belong to BO, AW, Leap, or Custom groups
bo_kws = [k for k in TARGET_KEYWORDS if re.fullmatch(r'bo\d*', k, re.IGNORECASE)]
aw_kws = [k for k in TARGET_KEYWORDS if re.fullmatch(r'aw\d*', k, re.IGNORECASE)]
leap_kws = [k for k in TARGET_KEYWORDS if k.lower() == 'leap']
custom_kws = [k for k in TARGET_KEYWORDS if k not in bo_kws + aw_kws + leap_kws]


def normalize_name(name_str):
    return " ".join(str(name_str).strip().split()).title()


def align_headers(df):
    cols_str = df.columns.astype(str).str.lower()
    if any('join' in c for c in cols_str) and any('time' in c for c in cols_str):
        return df
    
    for i, row in df.head(15).iterrows():
        row_str = row.astype(str).str.lower()
        if any('join' in val and 'time' in val for val in row_str):
            df.columns = row.tolist()
            return df.iloc[i+1:].reset_index(drop=True)
            
    return df


def calc_max_simultaneous(group_df):
    events = []
    for _, row in group_df.iterrows():
        events.append((row['Join Time'], 1))
        events.append((row['Leave Time'], -1))
        
    events.sort(key=lambda x: (x[0], x[1]))
    
    current_logins = 0
    max_logins = 0
    for t, event_type in events:
        current_logins += event_type
        if current_logins > max_logins:
            max_logins = current_logins
            
    return max_logins


def get_merged_intervals(group_df):
    """
    Merges overlapping time intervals and returns a list of (start, end) tuples.
    """
    intervals = group_df[['Join Time', 'Leave Time']].dropna().values.tolist()
    if not intervals:
        return []
        
    intervals.sort(key=lambda x: x[0])
    
    merged = [(pd.Timestamp(intervals[0][0]), pd.Timestamp(intervals[0][1]))]
    for current in intervals[1:]:
        curr_start = pd.Timestamp(current[0])
        curr_end = pd.Timestamp(current[1])
        last_start, last_end = merged[-1]
        if curr_start <= last_end:
            merged[-1] = (last_start, max(last_end, curr_end))
        else:
            merged.append((curr_start, curr_end))
            
    return merged


def calc_actual_duration_merged(group_df):
    """
    Merges overlapping time intervals to calculate the true active duration 
    without double-counting time if a user is logged in on multiple devices.
    """
    merged = get_merged_intervals(group_df)
    if not merged:
        return 0
    total_seconds = sum((iv[1] - iv[0]).total_seconds() for iv in merged)
    return total_seconds / 60.0


def build_kw_regex(kw):
    # Support multi-word phrases (flexible whitespace) with word/alphanumeric boundaries
    escaped = r'\s+'.join(re.escape(part) for part in kw.split())
    return re.compile(rf'(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])', re.IGNORECASE)


def parse_zoom_chat_files(chat_files, target_keywords, exclude_emails=None):
    """
    Parses Zoom .txt chat exports (both 'From Name :' and 'From Name To Recipient :' formats)
    as well as structured .csv/.xlsx chat logs.
    - Counts occurrences of all user-specified target_keywords per participant.
    - Counts `other_messages`: messages that are NOT purely tracked keyword responses.
    """
    records = []
    exclude_emails_set = set(exclude_emails or [])
    pattern_zoom_header = re.compile(
        r'^\s*(?:\d{4}-\d{2}-\d{2}\s+)?\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM)?\s+From\s+(.+?)(?:\s+To\s+.+?)?\s*:(.*)$',
        re.IGNORECASE
    )

    for cf in chat_files:
        fname = cf.name.lower()
        if fname.endswith('.txt'):
            raw_text = cf.getvalue().decode('utf-8', errors='replace')
            current_sender = None
            current_msg_parts = []

            for line in raw_text.splitlines():
                m = pattern_zoom_header.match(line)
                if m:
                    if current_sender is not None:
                        records.append((current_sender, " ".join(current_msg_parts).strip()))
                    current_sender = normalize_name(m.group(1))
                    first_part = m.group(2).strip()
                    current_msg_parts = [first_part] if first_part else []
                else:
                    if current_sender is not None and line.strip():
                        current_msg_parts.append(line.strip())

            if current_sender is not None:
                records.append((current_sender, " ".join(current_msg_parts).strip()))

        elif fname.endswith(('.csv', '.xlsx')):
            cdf = pd.read_csv(cf) if fname.endswith('.csv') else pd.read_excel(cf)
            cdf.columns = cdf.columns.astype(str).str.strip().str.lower()
            sender_col = next((c for c in cdf.columns if any(k in c for k in ['sender', 'from', 'name', 'user'])), None)
            email_col = next((c for c in cdf.columns if 'email' in c), None)
            msg_col = next((c for c in cdf.columns if any(k in c for k in ['message', 'chat', 'text', 'content'])), None)
            if sender_col and msg_col:
                for _, r in cdf.dropna(subset=[sender_col, msg_col]).iterrows():
                    if email_col and pd.notna(r.get(email_col)):
                        if str(r[email_col]).strip().lower() in exclude_emails_set:
                            continue
                    records.append((normalize_name(r[sender_col]), str(r[msg_col]).strip()))

    if not records:
        return pd.DataFrame()

    kw_patterns = {kw: build_kw_regex(kw) for kw in target_keywords}
    if target_keywords:
        # Sort longer phrases first so multi-word phrases match before partial sub-words
        sorted_kws = sorted(target_keywords, key=len, reverse=True)
        joined_patterns = '|'.join(r'\s+'.join(re.escape(p) for p in k.split()) for k in sorted_kws)
        any_kw_pattern = re.compile(
            rf'(?<![A-Za-z0-9])(?:{joined_patterns})(?![A-Za-z0-9])',
            re.IGNORECASE
        )
    else:
        any_kw_pattern = None

    rows = []
    for sender, msg in records:
        residual_text = any_kw_pattern.sub('', msg) if any_kw_pattern else msg
        residual_text = re.sub(r'[\s\.,\-:;!?\(\)\[\]/\\]+', '', residual_text)
        is_non_kw_msg = 1 if len(residual_text) > 0 else 0

        row_data = {
            'User Name': sender,
            'other_messages': is_non_kw_msg
        }
        for kw, pat in kw_patterns.items():
            row_data[kw] = len(pat.findall(msg))
        rows.append(row_data)

    chat_df = pd.DataFrame(rows)
    agg_cols = ['other_messages'] + target_keywords
    chat_summary = chat_df.groupby('User Name', as_index=False)[agg_cols].sum()

    # Compute dynamic group totals (always guaranteed to exist)
    active_bo = [k for k in target_keywords if re.fullmatch(r'bo\d*', k, re.IGNORECASE)]
    active_aw = [k for k in target_keywords if re.fullmatch(r'aw\d*', k, re.IGNORECASE)]
    active_leap = [k for k in target_keywords if k.lower() == 'leap']
    active_custom = [k for k in target_keywords if k not in active_bo + active_aw + active_leap]

    chat_summary['BO_Total'] = chat_summary[active_bo].sum(axis=1).astype(int) if active_bo else 0
    chat_summary['AW_Total'] = chat_summary[active_aw].sum(axis=1).astype(int) if active_aw else 0
    chat_summary['Leap_Total'] = chat_summary[active_leap].sum(axis=1).astype(int) if active_leap else 0
    chat_summary['Custom_Keywords_Total'] = chat_summary[active_custom].sum(axis=1).astype(int) if active_custom else 0
    chat_summary['total_keyword_hits'] = chat_summary[target_keywords].sum(axis=1).astype(int) if target_keywords else 0

    return chat_summary


def style_chart_transparent(fig, ax):
    """
    Matches chart background to the Streamlit page and adapts text/axis colors 
    so charts remain readable in both Light and Dark themes.
    """
    bg_color = st.get_option("theme.backgroundColor")
    text_color = st.get_option("theme.textColor")
    
    if bg_color:
        fig.patch.set_facecolor(bg_color)
        ax.set_facecolor(bg_color)
    else:
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")
        
    fg = text_color if text_color else "#808495"
    ax.title.set_color(fg)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)
    ax.tick_params(colors=fg)
    for spine in ax.spines.values():
        spine.set_edgecolor(fg)
        spine.set_alpha(0.4)


if uploaded_files:
    try:
        exclude_list = []
        if exclude_emails_input:
            exclude_list = [e.strip().lower() for e in re.split(r'[,\n]+', exclude_emails_input) if e.strip()]

        all_data = []
        all_raw_data = []
        excluded_display_names = set()
        
        for uploaded_file in uploaded_files:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file, index_col=False) 
            elif uploaded_file.name.endswith('.xlsx'):
                df = pd.read_excel(uploaded_file)
            else:
                continue
            
            df = align_headers(df)
            df.columns = df.columns.astype(str).str.strip().str.lower()
            
            name_col = next((col for col in df.columns if 'name' in col), None)
            email_col = next((col for col in df.columns if 'email' in col), None)
            join_col = next((col for col in df.columns if 'join' in col and 'time' in col), None)
            leave_col = next((col for col in df.columns if 'leave' in col and 'time' in col), None)
            
            if not join_col: join_col = next((col for col in df.columns if 'join' in col), None)
            if not leave_col: leave_col = next((col for col in df.columns if 'leave' in col), None)
            
            if not all([name_col, join_col, leave_col]):
                st.warning(f"File '{uploaded_file.name}' is missing standard Zoom columns. Skipping.")
                continue
                
            df['User Name'] = df[name_col].apply(normalize_name)
            if email_col:
                df['User Email'] = df[email_col].astype(str).str.strip().str.lower()
            else:
                df['User Email'] = "No Email"
                
            if email_col and exclude_list:
                excluded_mask = df['User Email'].isin(exclude_list)
                excluded_display_names.update(df.loc[excluded_mask, 'User Name'].dropna().unique())
                df = df[~excluded_mask]
            
            df['Join Time'] = pd.to_datetime(df[join_col], errors='coerce')
            df['Leave Time'] = pd.to_datetime(df[leave_col], errors='coerce')
            df = df.dropna(subset=['Join Time', 'Leave Time'])
            
            if df.empty:
                continue
                
            df['Workshop Date'] = df['Join Time'].dt.date
            df['Session Duration Mins'] = (df['Leave Time'] - df['Join Time']).dt.total_seconds() / 60
            
            all_raw_data.append(df[['User Name', 'User Email', 'Workshop Date', 'Join Time', 'Leave Time', 'Session Duration Mins']])
            
            group_cols = ['User Name', 'User Email']
            
            summary = df.groupby(group_cols).agg(
                first_join=('Join Time', 'min'),
                last_leave=('Leave Time', 'max')
            ).reset_index()
            
            actual_dur_df = df.groupby(group_cols).apply(calc_actual_duration_merged).reset_index(name='actual_duration_mins')
            summary = pd.merge(summary, actual_dur_df, on=group_cols)
            
            concurrency_df = df.groupby(group_cols).apply(calc_max_simultaneous).reset_index(name='max_simultaneous_logins')
            summary = pd.merge(summary, concurrency_df, on=group_cols)
            
            summary['Workshop Date'] = summary['first_join'].dt.date
            
            summary['total_span_mins'] = (summary['last_leave'] - summary['first_join']).dt.total_seconds() / 60
            summary['time_away_mins'] = (summary['total_span_mins'] - summary['actual_duration_mins']).round(2).clip(lower=0)
            
            date_str = summary['Workshop Date'].astype(str)
            time_str = official_start_time.strftime("%H:%M:%S")
            summary['official_start_dt'] = pd.to_datetime(date_str + " " + time_str)
            
            summary['effective_start'] = summary[['first_join', 'official_start_dt']].max(axis=1)
            summary['span_from_official_start_mins'] = (summary['last_leave'] - summary['effective_start']).dt.total_seconds() / 60
            summary['span_from_official_start_mins'] = summary['span_from_official_start_mins'].clip(lower=0).round(2)
            
            summary['minutes_late'] = (summary['first_join'] - summary['official_start_dt']).dt.total_seconds() / 60
            summary['minutes_late'] = summary['minutes_late'].round(2)
            
            def categorize_arrival(mins):
                if mins < -5: return "Early"
                elif mins <= 5: return "On Time"
                else: return "Late"
                
            summary['arrival_category'] = summary['minutes_late'].apply(categorize_arrival)
            
            summary = summary.drop(columns=['official_start_dt', 'effective_start'])
            all_data.append(summary)
            
        if all_data:
            final_matrix = pd.concat(all_data, ignore_index=True)
            master_raw_df = pd.concat(all_raw_data, ignore_index=True)

            # Parse optional chat files and filter out excluded host/team names
            chat_summary_df = pd.DataFrame()
            has_chat_data = False
            if uploaded_chat_files:
                chat_summary_df = parse_zoom_chat_files(
                    uploaded_chat_files,
                    target_keywords=TARGET_KEYWORDS,
                    exclude_emails=exclude_list
                )
                if not chat_summary_df.empty:
                    excluded_names = {"Team Ashutosh"} | excluded_display_names
                    if exclude_list:
                        for em in exclude_list:
                            raw_prefix = em.split('@')[0].replace('.', ' ').replace('_', ' ')
                            alpha_prefix = re.sub(r'\d+', '', raw_prefix)
                            excluded_names.add(normalize_name(raw_prefix))
                            if alpha_prefix.strip():
                                excluded_names.add(normalize_name(alpha_prefix))

                    def is_excluded_chat_sender(sender_name):
                        norm = normalize_name(sender_name)
                        base_name = normalize_name(re.sub(r'\s*\(.*?\)\s*', ' ', norm))
                        return norm in excluded_names or base_name in excluded_names

                    chat_summary_df = chat_summary_df[
                        ~chat_summary_df['User Name'].apply(is_excluded_chat_sender)
                    ].reset_index(drop=True)
                    has_chat_data = not chat_summary_df.empty

            # Merge chat metrics into final_matrix (case-insensitive normalized key)
            if has_chat_data:
                final_matrix['_merge_key'] = final_matrix['User Name'].apply(normalize_name)
                chat_merge = chat_summary_df.copy()
                chat_merge['_merge_key'] = chat_merge['User Name'].apply(normalize_name)
                chat_merge = chat_merge.drop(columns=['User Name'])

                final_matrix = pd.merge(final_matrix, chat_merge, on='_merge_key', how='left').drop(columns=['_merge_key'])
                chat_numeric_cols = [
                    'other_messages', 'BO_Total', 'AW_Total', 'Leap_Total',
                    'Custom_Keywords_Total', 'total_keyword_hits'
                ] + TARGET_KEYWORDS
                for c in chat_numeric_cols:
                    if c not in final_matrix.columns:
                        final_matrix[c] = 0
                    else:
                        final_matrix[c] = final_matrix[c].fillna(0).astype(int)
            
            cols = final_matrix.columns.tolist()
            if 'Workshop Date' in cols:
                cols.insert(2, cols.pop(cols.index('Workshop Date')))
                final_matrix = final_matrix[cols]
            
            # ----------------- SECTION 1: MAIN MATRIX -----------------
            st.subheader("Processed Participant Matrix")
            st.dataframe(final_matrix, use_container_width=True)
            
            csv_export = final_matrix.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download Master Data for Clustering",
                data=csv_export,
                file_name="master_workshop_clustering_matrix.csv",
                mime="text/csv",
            )

            # ----------------- SECTION 1B: CHAT ENGAGEMENT BREAKDOWN (IF UPLOADED) -----------------
            if has_chat_data:
                st.divider()
                st.subheader("Chat Box Engagement & Keyword Tracker")
                tracked_preview = ", ".join(f"`{k}`" for k in TARGET_KEYWORDS) if TARGET_KEYWORDS else "*None*"
                st.markdown(
                    f"Tracks **General Messages** (excluding pure tracked keyword replies) alongside exact counts for: {tracked_preview}."
                )
                
                display_chat_cols = ['User Name', 'other_messages', 'total_keyword_hits']
                if leap_kws:
                    display_chat_cols.extend(leap_kws)
                if bo_kws:
                    display_chat_cols.append('BO_Total')
                    display_chat_cols.extend(bo_kws)
                if aw_kws:
                    display_chat_cols.append('AW_Total')
                    display_chat_cols.extend(aw_kws)
                if custom_kws:
                    display_chat_cols.append('Custom_Keywords_Total')
                    display_chat_cols.extend(custom_kws)

                valid_display_cols = [c for c in display_chat_cols if c in chat_summary_df.columns]
                sort_by_cols = [c for c in ['Leap_Total', 'total_keyword_hits', 'other_messages'] if c in chat_summary_df.columns]
                chat_sorted = chat_summary_df[valid_display_cols].sort_values(
                    by=sort_by_cols, ascending=[False] * len(sort_by_cols)
                ).reset_index(drop=True)
                st.dataframe(chat_sorted, use_container_width=True)

            # ----------------- SECTION 1C: POTENTIAL PEOPLE TO CALL (PITCH-ANCHORED ENGINE) -----------------
            st.divider()
            st.subheader("Recommended Leads to Call")

            date_end_map = master_raw_df.groupby('Workshop Date')['Leave Time'].max().to_dict()

            def evaluate_pitch_attendance(row):
                w_date = row['Workshop Date']
                w_end = date_end_map[w_date]
                w_start = pd.to_datetime(f"{w_date} {official_start_time.strftime('%H:%M:%S')}")
                pitch_dt = pd.to_datetime(f"{w_date} {pitch_start_time.strftime('%H:%M:%S')}")

                total_workshop_mins = max((w_end - w_start).total_seconds() / 60.0, 1.0)

                user_sessions = master_raw_df[
                    (master_raw_df['Workshop Date'] == w_date) &
                    (master_raw_df['User Name'] == row['User Name']) &
                    (master_raw_df['User Email'] == row['User Email'])
                ]
                merged_blocks = get_merged_intervals(user_sessions)

                stayed_for_pitch = any(end_dt >= pitch_dt for _, end_dt in merged_blocks)

                pitch_active_secs = 0.0
                for s_dt, e_dt in merged_blocks:
                    if e_dt > pitch_dt:
                        overlap_start = max(s_dt, pitch_dt)
                        pitch_active_secs += (e_dt - overlap_start).total_seconds()
                pitch_active_mins = round(pitch_active_secs / 60.0, 1)

                mins_before_pitch = round(max((pitch_dt - row['last_leave']).total_seconds() / 60.0, 0.0), 1)
                completion_pct = round(min((row['actual_duration_mins'] / total_workshop_mins) * 100.0, 100.0), 1)
                attended_complete = completion_pct >= 85.0

                return pd.Series([stayed_for_pitch, pitch_active_mins, mins_before_pitch, attended_complete, completion_pct])

            leads_df = final_matrix.copy()
            leads_df[[
                'stayed_for_pitch',
                'pitch_active_mins',
                'mins_left_before_pitch',
                'attended_complete',
                'completion_pct'
            ]] = leads_df.apply(evaluate_pitch_attendance, axis=1)

            pitch_audience_df = leads_df[leads_df['stayed_for_pitch']].copy()
            pre_pitch_dropouts_df = leads_df[~leads_df['stayed_for_pitch']].copy()

            pitch_str = pitch_start_time.strftime("%I:%M %p").lstrip("0")

            if has_chat_data:
                st.markdown(
                    f"**Mode: Chat + Pitch Attendance Intelligence** — Qualified leads include only participants who stayed "
                    f"into the **pitching window (at or after {pitch_str})**, ranked by tracked keyword hits, "
                    f"general messages, and time spent during pitching."
                )

                leap_series = pitch_audience_df['Leap_Total'] if 'Leap_Total' in pitch_audience_df.columns else 0
                bo_series = pitch_audience_df['BO_Total'] if 'BO_Total' in pitch_audience_df.columns else 0
                aw_series = pitch_audience_df['AW_Total'] if 'AW_Total' in pitch_audience_df.columns else 0
                custom_series = pitch_audience_df['Custom_Keywords_Total'] if 'Custom_Keywords_Total' in pitch_audience_df.columns else 0
                other_series = pitch_audience_df['other_messages'] if 'other_messages' in pitch_audience_df.columns else 0

                pitch_audience_df['call_priority_score'] = (
                    leap_series * 25
                    + (bo_series + aw_series + custom_series) * 15
                    + other_series * 5
                    + (pitch_audience_df['pitch_active_mins'] * 0.5)
                    + (pitch_audience_df['completion_pct'] * 0.3)
                ).round(1)

                def assign_tier_with_chat(r):
                    if r.get('Leap_Total', 0) >= 1:
                        return "Immediate Call (Replied 'Leap' During Pitch)"
                    elif r.get('total_keyword_hits', 0) >= 2:
                        return "Hot Lead (High Keyword Hits + Stayed for Pitch)"
                    elif r.get('total_keyword_hits', 0) >= 1 or r.get('other_messages', 0) >= 2:
                        return "Warm Lead (Engaged in Chat + Stayed for Pitch)"
                    elif r['attended_complete']:
                        return "Silent Finisher (Full Session + Stayed for Pitch)"
                    else:
                        return "Low Priority"

                pitch_audience_df['Call Priority'] = pitch_audience_df.apply(assign_tier_with_chat, axis=1)
                recommended_calls = pitch_audience_df[pitch_audience_df['Call Priority'] != "Low Priority"].sort_values(
                    by=['call_priority_score', 'pitch_active_mins', 'actual_duration_mins'], ascending=[False, False, False]
                ).reset_index(drop=True)

                rec_cols = ['Call Priority', 'User Name', 'User Email', 'Workshop Date']
                if leap_kws:
                    rec_cols.extend(leap_kws)
                rec_cols.append('total_keyword_hits')
                if bo_kws:
                    rec_cols.append('BO_Total')
                if aw_kws:
                    rec_cols.append('AW_Total')
                if custom_kws:
                    rec_cols.append('Custom_Keywords_Total')
                    rec_cols.extend(custom_kws)
                rec_cols.extend(['other_messages', 'pitch_active_mins', 'actual_duration_mins', 'completion_pct'])

                valid_rec_cols = [c for c in rec_cols if c in recommended_calls.columns]
                st.write(f"**Identified {len(recommended_calls)} qualified leads who stayed for pitching (after {pitch_str}):**")
                st.dataframe(recommended_calls[valid_rec_cols], use_container_width=True)

                with st.expander(f"Early Dropouts — Left Before Pitching at {pitch_str} ({len(pre_pitch_dropouts_df)} participants)", expanded=False):
                    st.markdown(f"Excluded from the main lead list because they left before pitching began at **{pitch_str}**.")
                    if not pre_pitch_dropouts_df.empty:
                        early_sorted = pre_pitch_dropouts_df.sort_values(
                            by=['total_keyword_hits', 'other_messages', 'actual_duration_mins'],
                            ascending=[False, False, False]
                        ).reset_index(drop=True)
                        early_cols = [
                            'User Name', 'User Email', 'Workshop Date',
                            'last_leave', 'mins_left_before_pitch', 'actual_duration_mins'
                        ]
                        if leap_kws:
                            early_cols.extend(leap_kws)
                        early_cols.extend(['total_keyword_hits', 'other_messages'])
                        valid_early_cols = [c for c in early_cols if c in early_sorted.columns]
                        st.dataframe(early_sorted[valid_early_cols], use_container_width=True)
                    else:
                        st.info(f"No participants left before {pitch_str}.")

            else:
                st.markdown(
                    f"**Mode: Attendance-Only Fallback** *(No chat file uploaded)* — Recommends participants who "
                    f"**attended the complete workshop (≥85% of session duration)** AND **stayed into the pitching window (after {pitch_str})**."
                )

                recommended_calls = pitch_audience_df[
                    pitch_audience_df['attended_complete']
                ].sort_values(
                    by=['pitch_active_mins', 'actual_duration_mins'], ascending=[False, False]
                ).reset_index(drop=True)

                recommended_calls['Call Priority'] = f"High Intent (Complete Workshop + Stayed After {pitch_str})"
                rec_cols = [
                    'Call Priority', 'User Name', 'User Email', 'Workshop Date',
                    'pitch_active_mins', 'actual_duration_mins', 'completion_pct', 'first_join', 'last_leave'
                ]
                st.write(f"**Identified {len(recommended_calls)} qualified leads who completed the workshop and stayed for pitching:**")
                st.dataframe(recommended_calls[rec_cols], use_container_width=True)

                with st.expander(f"Early Dropouts — Left Before Pitching at {pitch_str} ({len(pre_pitch_dropouts_df)} participants)", expanded=False):
                    st.markdown(f"Excluded from the main lead list because they left before pitching began at **{pitch_str}**.")
                    if not pre_pitch_dropouts_df.empty:
                        early_sorted = pre_pitch_dropouts_df.sort_values(
                            by=['actual_duration_mins'], ascending=False
                        ).reset_index(drop=True)
                        early_cols = [
                            'User Name', 'User Email', 'Workshop Date',
                            'first_join', 'last_leave', 'mins_left_before_pitch', 'actual_duration_mins'
                        ]
                        st.dataframe(early_sorted[early_cols], use_container_width=True)
                    else:
                        st.info(f"No participants left before {pitch_str}.")
            
            # ----------------- SECTION 2: HISTOGRAM -----------------
            st.divider()
            st.subheader("Distribution of True Active Time Spent")
            st.markdown("Shows how long participants actively remained in the session (excluding overlapping devices and breaks).")
            
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.hist(final_matrix['actual_duration_mins'], bins=20, color='#4CAF50', edgecolor='#2E7D32')
            ax.set_title("Histogram of Actual Duration")
            ax.set_xlabel("Minutes Actively Spent in Workshop")
            ax.set_ylabel("Number of Participants")
            style_chart_transparent(fig, ax)
            st.pyplot(fig)

            # ----------------- SECTION 3: PARTICIPANT GANTT CHART (COLLAPSIBLE) -----------------
            st.divider()
            with st.expander("Participant Attendance Timeline (Gantt Chart)", expanded=False):
                st.markdown("Visualizes exact active session blocks for each participant. Slide or type a time to inspect who stayed at or after that time.")

                available_dates = sorted(master_raw_df['Workshop Date'].unique())
                gc1, gc2 = st.columns([1, 2])
                with gc1:
                    selected_date = st.selectbox("Select Workshop Date", available_dates, key="gantt_date")
                with gc2:
                    sort_option = st.selectbox(
                        "Sort Participants By",
                        ["Total Active Duration (Longest First)", "First Join Time (Earliest First)", "Alphabetical (A-Z)"],
                        key="gantt_sort"
                    )

                date_raw_df = master_raw_df[master_raw_df['Workshop Date'] == selected_date]
                date_summary_df = final_matrix[final_matrix['Workshop Date'] == selected_date].copy()

                if sort_option == "Total Active Duration (Longest First)":
                    date_summary_df = date_summary_df.sort_values(by=['actual_duration_mins', 'User Name'], ascending=[True, False])
                elif sort_option == "First Join Time (Earliest First)":
                    date_summary_df = date_summary_df.sort_values(by=['first_join', 'User Name'], ascending=[False, False])
                else:
                    date_summary_df = date_summary_df.sort_values(by='User Name', ascending=False)

                ordered_users = date_summary_df[['User Name', 'User Email', 'actual_duration_mins']].values.tolist()

                if ordered_users:
                    min_dt = date_raw_df['Join Time'].min().floor('min').to_pydatetime()
                    max_dt = date_raw_df['Leave Time'].max().ceil('min').to_pydatetime()
                    if min_dt >= max_dt:
                        max_dt = min_dt + timedelta(minutes=1)

                    default_cutoff = datetime.combine(selected_date, pitch_start_time)
                    if default_cutoff < min_dt or default_cutoff > max_dt:
                        default_cutoff = min_dt + (max_dt - min_dt) / 2

                    if st.session_state.get("gantt_active_date") != selected_date:
                        st.session_state["gantt_active_date"] = selected_date
                        st.session_state["gantt_time_slider"] = default_cutoff
                        st.session_state["gantt_time_input"] = default_cutoff.time()
                    else:
                        curr_dt = st.session_state.get("gantt_time_slider", default_cutoff)
                        clamped_dt = max(min_dt, min(max_dt, curr_dt))
                        st.session_state["gantt_time_slider"] = clamped_dt
                        st.session_state["gantt_time_input"] = clamped_dt.time()

                    def sync_from_slider():
                        st.session_state["gantt_time_input"] = st.session_state["gantt_time_slider"].time()

                    def sync_from_input():
                        typed_t = st.session_state["gantt_time_input"]
                        combined_dt = datetime.combine(selected_date, typed_t)
                        clamped_dt = max(min_dt, min(max_dt, combined_dt))
                        st.session_state["gantt_time_slider"] = clamped_dt
                        st.session_state["gantt_time_input"] = clamped_dt.time()

                    sc1, sc2 = st.columns([3, 1])
                    with sc1:
                        cutoff_dt = st.slider(
                            "Inspect Attendance At / After Time",
                            min_value=min_dt,
                            max_value=max_dt,
                            step=timedelta(minutes=1),
                            format="HH:mm",
                            key="gantt_time_slider",
                            on_change=sync_from_slider
                        )
                    with sc2:
                        st.time_input(
                            "Enter Exact Time",
                            step=timedelta(minutes=1),
                            key="gantt_time_input",
                            on_change=sync_from_input
                        )

                    cutoff_ts = pd.Timestamp(cutoff_dt)

                    fig_height = max(4, len(ordered_users) * 0.35 + 1.5)
                    fig_gantt, ax_gantt = plt.subplots(figsize=(12, fig_height))

                    y_labels = []
                    active_at_or_after_users = []

                    for idx, (u_name, u_email, u_dur) in enumerate(ordered_users):
                        user_sessions = date_raw_df[(date_raw_df['User Name'] == u_name) & (date_raw_df['User Email'] == u_email)]
                        merged_blocks = get_merged_intervals(user_sessions)

                        stayed_after = any(end_dt >= cutoff_ts for _, end_dt in merged_blocks)
                        if stayed_after:
                            active_at_or_after_users.append((u_name, u_email, u_dur))

                        bars = []
                        for start_dt, end_dt in merged_blocks:
                            start_num = mdates.date2num(start_dt)
                            width_num = mdates.date2num(end_dt) - start_num
                            if width_num <= 0:
                                width_num = 1 / (24 * 60)
                            bars.append((start_num, width_num))

                        bar_face = '#2196F3' if stayed_after else '#90A4AE'
                        bar_edge = '#0D47A1' if stayed_after else '#546E7A'
                        bar_alpha = 0.95 if stayed_after else 0.45

                        ax_gantt.broken_barh(
                            bars,
                            (idx - 0.35, 0.7),
                            facecolors=bar_face,
                            edgecolors=bar_edge,
                            linewidth=0.8,
                            alpha=bar_alpha
                        )
                        y_labels.append(f"{u_name} ({int(round(u_dur))}m)")

                    official_dt = pd.to_datetime(f"{selected_date} {official_start_time.strftime('%H:%M:%S')}")
                    ax_gantt.axvline(
                        mdates.date2num(official_dt),
                        color='#E53935',
                        linestyle='--',
                        linewidth=1.5,
                        label=f"Official Start ({official_start_time.strftime('%H:%M')})"
                    )

                    pitch_line_dt = pd.to_datetime(f"{selected_date} {pitch_start_time.strftime('%H:%M:%S')}")
                    ax_gantt.axvline(
                        mdates.date2num(pitch_line_dt),
                        color='#9C27B0',
                        linestyle='-.',
                        linewidth=1.5,
                        label=f"Pitching Start ({pitch_start_time.strftime('%H:%M')})"
                    )

                    ax_gantt.axvline(
                        mdates.date2num(cutoff_ts),
                        color='#FF9800',
                        linestyle='-',
                        linewidth=2.0,
                        label=f"Slider Marker ({cutoff_ts.strftime('%H:%M')})"
                    )

                    ax_gantt.set_yticks(range(len(ordered_users)))
                    ax_gantt.set_yticklabels(y_labels, fontsize=9)
                    ax_gantt.set_ylim(-0.8, len(ordered_users) - 0.2)

                    ax_gantt.xaxis_date()
                    ax_gantt.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
                    fig_gantt.autofmt_xdate()

                    ax_gantt.set_xlabel("Time of Day")
                    ax_gantt.set_title(f"Participant Time Spent Timeline — {selected_date}")
                    ax_gantt.grid(axis='x', linestyle=':', alpha=0.4)
                    
                    style_chart_transparent(fig_gantt, ax_gantt)
                    legend = ax_gantt.legend(loc='upper right', frameon=True)
                    legend.get_frame().set_alpha(0.25)

                    plt.tight_layout()
                    st.pyplot(fig_gantt)

                    st.markdown(
                        f"**Participants present at or after {cutoff_ts.strftime('%H:%M')}:** "
                        f"`{len(active_at_or_after_users)}` of `{len(ordered_users)}`"
                    )
                    if active_at_or_after_users:
                        stayed_df = pd.DataFrame(
                            reversed(active_at_or_after_users),
                            columns=["User Name", "User Email", "Total Active Mins"]
                        )
                        st.dataframe(stayed_df, use_container_width=True)
            
            # ----------------- SECTION 4: PRESENCE FILTER -----------------
            st.divider()
            st.subheader("Presence Filter: Who was there?")
            st.markdown("Find out which participants were actively logged in during a specific time window.")
            
            pc1, pc2, pc3 = st.columns(3)
            with pc1:
                filter_start = st.time_input("Target Start Time", value=pd.to_datetime("11:00").time())
            with pc2:
                use_end_time = st.checkbox("Check a Time Window (End Time)", value=False)
                if use_end_time:
                    filter_end = st.time_input("Target End Time", value=pd.to_datetime("11:30").time())
                else:
                    filter_end = filter_start
            
            def check_presence(row):
                date_str = str(row['Workshop Date'])
                t_start = pd.to_datetime(f"{date_str} {filter_start.strftime('%H:%M:%S')}")
                t_end = pd.to_datetime(f"{date_str} {filter_end.strftime('%H:%M:%S')}")
                
                return (row['Join Time'] <= t_end) and (row['Leave Time'] >= t_start)
                
            present_mask = master_raw_df.apply(check_presence, axis=1)
            present_users_df = master_raw_df[present_mask]
            
            present_summary = present_users_df[['User Name', 'User Email', 'Workshop Date']].drop_duplicates().reset_index(drop=True)
            
            st.write(f"**Found {len(present_summary)} participants present during this time window.**")
            st.dataframe(present_summary, use_container_width=True)
            
        else:
            st.warning("No valid data found after applying exclusions.")
            
    except Exception as e:
        st.error(f"Error processing files. Details: {e}")
