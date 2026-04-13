"""
Haifa ABM — Add derived columns to activities1 and activities2.

New columns added to both sheets:
  Activity level:
    1. Mandatory_and_separate
    2. Tour_Act_Seq
    3. Activity_duration
    4. Mandatory_and_sufficient_calc_duration
    5. TOOH
    6. Activity_time_diff_from_11  (MAMTD)
    7. Mand_Act_Score
  Person-day level (repeated on every row):
    8. Mandatory_and_sufficient
    9. Person_main_daily_purpose

All other sheets are copied unchanged.
Output: THS_Haifa_Raw_V1.xlsx  (overwrites in place)
"""

import pandas as pd
import numpy as np
import gc

INPUT  = "THS_Haifa_Raw_V1.xlsx"
OUTPUT = "THS_Haifa_Raw_V2.xlsx"

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading data...")
COLS = ['HHID','INDIVID','personid','DAY','START_MIN','END_MIN','ACT_CLASS',
        'LOC','NEXT_START','ACT_SEQ','TOUR_ID']

act1 = pd.read_excel(INPUT, sheet_name='activities1', usecols=COLS)
act2 = pd.read_excel(INPUT, sheet_name='activities2', usecols=COLS)

person_df = pd.read_excel(INPUT, sheet_name='person',
                          usecols=['INDIVID','employment','education','Age'])

act1['_sheet'] = 1
act2['_sheet'] = 2
df = pd.concat([act1, act2], ignore_index=True)
df = df.sort_values(['INDIVID','DAY','ACT_SEQ']).reset_index(drop=True)
df = df.merge(person_df, on='INDIVID', how='left')

# ── Person-level flags ────────────────────────────────────────────────────────
# Student: education='yes' AND age < 24, OR age < 16
df['_is_student'] = (
    ((df['education'] == 'yes') & (df['Age'] < 24)) |
    (df['Age'] < 16)
)
# Employed: full or part, and NOT overridden by student rule
df['_is_employed'] = (
    df['employment'].isin(['full','part']) & ~df['_is_student']
)

# W and WR are treated as the same purpose class
MAND = {'W', 'WR', 'E'}
mand_mask = df['ACT_CLASS'].isin(MAND)

# ── 1. Activity_duration ──────────────────────────────────────────────────────
df['Activity_duration'] = df['END_MIN'] - df['START_MIN']

# ── 2. Tour_Act_Seq ───────────────────────────────────────────────────────────
df['Tour_Act_Seq'] = 0
mask_tour = df['TOUR_ID'] != 0
df.loc[mask_tour, 'Tour_Act_Seq'] = (
    df[mask_tour].groupby(['INDIVID','DAY','TOUR_ID']).cumcount() + 1
)

# ── 3. Activity_time_diff_from_11 (MAMTD) ────────────────────────────────────
df['Activity_time_diff_from_11'] = abs((df['START_MIN'] + df['END_MIN']) / 2 - 480)

# ── 4. Mandatory_and_separate ─────────────────────────────────────────────────
# W and WR share the same purpose group.
# Same normalised purpose + same LOC + same TOUR_ID on same person-day → same number.
# "normalised purpose": WR → W, E stays E.
df['_norm_purpose'] = df['ACT_CLASS'].replace({'WR': 'W'})

mand_uniq = (
    df[mand_mask][['INDIVID','DAY','TOUR_ID','LOC','_norm_purpose','ACT_SEQ']]
    .groupby(['INDIVID','DAY','TOUR_ID','LOC','_norm_purpose'], sort=False)
    .agg(first_seq=('ACT_SEQ','min'))
    .reset_index()
    .sort_values(['INDIVID','DAY','first_seq'])
)
mand_uniq['Mandatory_and_separate'] = (
    mand_uniq.groupby(['INDIVID','DAY']).cumcount() + 1
).astype(float)

df = df.merge(
    mand_uniq[['INDIVID','DAY','TOUR_ID','LOC','_norm_purpose','Mandatory_and_separate']],
    on=['INDIVID','DAY','TOUR_ID','LOC','_norm_purpose'], how='left'
)
df.loc[~mand_mask, 'Mandatory_and_separate'] = np.nan

# ── 5. TOOH ───────────────────────────────────────────────────────────────────
# Forward-fill the last home END_MIN seen so far within each person-day.
# This gives the departure reference for the start of each tour.
df['_home_end'] = np.where(df['ACT_CLASS'] == 'H', df['END_MIN'], np.nan)
df['_home_ref'] = df.groupby(['INDIVID','DAY'])['_home_end'].transform('ffill')

tn = df[df['TOUR_ID'] != 0]
last_idx  = tn.groupby(['INDIVID','DAY','TOUR_ID'])['ACT_SEQ'].idxmax()
first_idx = tn.groupby(['INDIVID','DAY','TOUR_ID'])['ACT_SEQ'].idxmin()

tour_end_ns  = (tn.loc[last_idx,  ['INDIVID','DAY','TOUR_ID','NEXT_START']]
                  .rename(columns={'NEXT_START': '_te'}))
tour_start_r = tn.loc[first_idx, ['INDIVID','DAY','TOUR_ID','_home_ref','START_MIN']].copy()
# If no home activity preceded the tour, fall back to the tour's own first START_MIN
tour_start_r['_ref'] = tour_start_r['_home_ref'].fillna(tour_start_r['START_MIN'])

tooh_df = tour_end_ns.merge(
    tour_start_r[['INDIVID','DAY','TOUR_ID','_ref']],
    on=['INDIVID','DAY','TOUR_ID'], how='left'
)
tooh_df['TOOH'] = tooh_df['_te'] - tooh_df['_ref']

df = df.merge(tooh_df[['INDIVID','DAY','TOUR_ID','TOOH']],
              on=['INDIVID','DAY','TOUR_ID'], how='left')
df.loc[df['TOUR_ID'] == 0, 'TOOH'] = np.nan
df = df.drop(columns=['_home_end','_home_ref'])

# ── 6. Mandatory_and_sufficient_calc_duration ─────────────────────────────────
# Detect whether person-day is mixed (W/WR and E both present)
pd_classes = (df[mand_mask]
              .groupby(['INDIVID','DAY'])['ACT_CLASS']
              .apply(set).reset_index(name='_mc'))
pd_classes['_mixed'] = pd_classes['_mc'].apply(
    lambda s: bool(s & {'W','WR'}) and ('E' in s)
)
df = df.merge(pd_classes[['INDIVID','DAY','_mixed']], on=['INDIVID','DAY'], how='left')

# Determine factor per activity row
# Student (age<24 & education=yes, or age<16): E gets ×2.0
# Employed (full/part, not student): W/WR gets ×2.0
# Else: no factor (×1.0)
def get_factor(row):
    if not row['_mixed']:
        return 1.0
    if row['_is_student'] and row['ACT_CLASS'] == 'E':
        return 2.0
    if row['_is_employed'] and row['ACT_CLASS'] in ('W','WR'):
        return 2.0
    return 1.0

df['_factor'] = df.apply(get_factor, axis=1)

grp = df[mand_mask].copy()
grp['_weighted'] = grp['Activity_duration'] * grp['_factor']
grp_sum = (grp.groupby(['INDIVID','DAY','Mandatory_and_separate'])['_weighted']
              .sum().reset_index(name='_grp_dur'))

df = df.merge(grp_sum, on=['INDIVID','DAY','Mandatory_and_separate'], how='left')
df['Mandatory_and_sufficient_calc_duration'] = np.where(
    mand_mask & (df['_grp_dur'] > 180),
    df['Activity_duration'],
    np.nan
)
df = df.drop(columns=['_mixed','_grp_dur'])

# ── 7. Mand_Act_Score ─────────────────────────────────────────────────────────
# Same factor as above applies here too
df['Mand_Act_Score'] = np.where(
    df['Mandatory_and_sufficient_calc_duration'].notna(),
    1.5 * df['Activity_duration'] * df['_factor']
    + df['TOOH'].fillna(0)
    - 0.2 * df['Activity_time_diff_from_11'],
    np.nan
)
df = df.drop(columns=['_factor'])

# ── 8. Mandatory_and_sufficient (person-day) ──────────────────────────────────
pd_ms = (
    df[df['Mandatory_and_sufficient_calc_duration'].notna()]
    .groupby(['INDIVID','DAY'])['Mandatory_and_separate']
    .nunique()
    .reset_index(name='Mandatory_and_sufficient')
)
df = df.merge(pd_ms, on=['INDIVID','DAY'], how='left')
df['Mandatory_and_sufficient'] = df['Mandatory_and_sufficient'].fillna(0).astype(int)

# ── 9. Person_main_daily_purpose (person-day) ─────────────────────────────────
# Tier 1: mandatory_and_sufficient > 0 → purpose of highest Mand_Act_Score
scored = df[df['Mand_Act_Score'].notna()]
best_idx = scored.groupby(['INDIVID','DAY'])['Mand_Act_Score'].idxmax()
best = scored.loc[best_idx, ['INDIVID','DAY','ACT_CLASS']].copy()
best = best.rename(columns={'ACT_CLASS': '_best'})

# Tier 3 fallback: W and WR combined ×1.5, E ×1.5, M ×1.0, A ×1.0
dur_w = (df[df['ACT_CLASS'].isin(['W','WR'])]
         .groupby(['INDIVID','DAY'])['Activity_duration'].sum() * 1.5).rename('_dw')
dur_e = (df[df['ACT_CLASS'] == 'E']
         .groupby(['INDIVID','DAY'])['Activity_duration'].sum() * 1.5).rename('_de')
dur_m = (df[df['ACT_CLASS'] == 'M']
         .groupby(['INDIVID','DAY'])['Activity_duration'].sum()).rename('_dm')
dur_a = (df[df['ACT_CLASS'] == 'A']
         .groupby(['INDIVID','DAY'])['Activity_duration'].sum()).rename('_da')

pd_dur = pd.concat([dur_w, dur_e, dur_m, dur_a], axis=1).fillna(0).reset_index()
pd_dur['_fb'] = (pd_dur[['_dw','_de','_dm','_da']]
                 .idxmax(axis=1)
                 .map({'_dw':'W','_de':'E','_dm':'M','_da':'A'}))
pd_dur.loc[pd_dur[['_dw','_de','_dm','_da']].max(axis=1) == 0, '_fb'] = 'D'

# All-discretionary flag
nh = df[df['ACT_CLASS'] != 'H']
all_disc = (nh.groupby(['INDIVID','DAY'])['ACT_CLASS']
              .apply(lambda s: s.isin(['D','Discretionary']).all())
              .reset_index(name='_all_disc'))

pd_frame = df[['INDIVID','DAY','Mandatory_and_sufficient']].drop_duplicates()
pd_frame = pd_frame.merge(best,                              on=['INDIVID','DAY'], how='left')
pd_frame = pd_frame.merge(pd_dur[['INDIVID','DAY','_fb']], on=['INDIVID','DAY'], how='left')
pd_frame = pd_frame.merge(all_disc,                         on=['INDIVID','DAY'], how='left')

pd_frame['Person_main_daily_purpose'] = np.where(
    pd_frame['Mandatory_and_sufficient'] > 0,
    pd_frame['_best'].fillna('D'),
    np.where(
        pd_frame['_all_disc'].fillna(True),
        'D',
        pd_frame['_fb'].fillna('D')
    )
)

df = df.merge(pd_frame[['INDIVID','DAY','Person_main_daily_purpose']],
              on=['INDIVID','DAY'], how='left')

# ── Clean up helper columns ───────────────────────────────────────────────────
df = df.drop(columns=['employment','education','Age',
                       '_is_student','_is_employed','_norm_purpose'])

# ── Extract new columns only (merge back onto full sheets) ────────────────────
NEW_COLS = [
    'Activity_duration',
    'Tour_Act_Seq',
    'Activity_time_diff_from_11',
    'Mandatory_and_separate',
    'TOOH',
    'Mandatory_and_sufficient_calc_duration',
    'Mand_Act_Score',
    'Mandatory_and_sufficient',
    'Person_main_daily_purpose',
]

comp = df[['INDIVID','DAY','ACT_SEQ','_sheet'] + NEW_COLS].copy()
del df, act1, act2, person_df
gc.collect()
print("Computation complete.")

# ── Merge back onto full sheets ───────────────────────────────────────────────
print("Loading full activity sheets...")
act1_full = pd.read_excel(INPUT, sheet_name='activities1')
out1 = act1_full.merge(
    comp[comp['_sheet'] == 1].drop(columns=['_sheet']),
    on=['INDIVID','DAY','ACT_SEQ'], how='left'
)
print(f"  activities1: {act1_full.shape[1]} → {out1.shape[1]} columns, {out1.shape[0]} rows")
del act1_full
gc.collect()

act2_full = pd.read_excel(INPUT, sheet_name='activities2')
out2 = act2_full.merge(
    comp[comp['_sheet'] == 2].drop(columns=['_sheet']),
    on=['INDIVID','DAY','ACT_SEQ'], how='left'
)
print(f"  activities2: {act2_full.shape[1]} → {out2.shape[1]} columns, {out2.shape[0]} rows")
del act2_full, comp
gc.collect()

# ── Write output ──────────────────────────────────────────────────────────────
print("Writing output...")
OTHER_SHEETS = ['hh','person','tripsday1','tripsday2',
                'person_with_chains_withLocation','tours_by_day']

with pd.ExcelWriter(OUTPUT, engine='openpyxl') as writer:
    for sheet in OTHER_SHEETS:
        pd.read_excel(INPUT, sheet_name=sheet).to_excel(
            writer, sheet_name=sheet, index=False)
    out1.to_excel(writer, sheet_name='activities1', index=False)
    out2.to_excel(writer, sheet_name='activities2', index=False)

print(f"\nDone. Saved to: {OUTPUT}")
print(f"New columns added: {NEW_COLS}")