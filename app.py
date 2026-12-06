import time, io
import pandas as pd, numpy as np, streamlit as st, matplotlib.pyplot as plt, seaborn as sns
from core import Predictor, check_columns, clean_episode, bin_shares, REQUIRED_COLUMNS

st.set_page_config(page_title='Urdu Podcast Emotion Analyzer', page_icon='🎙️', layout='wide')
st.title('🎙️ Urdu Podcast Emotion Analyzer')
st.write('Upload a transcribed podcast episode (CSV with at least `start_s` and `transcript`) to get an emotion for every clip and the emotion trend over the episode.')

@st.cache_resource(show_spinner='Loading the text encoder and classifier (once)…')
def get_predictor(): return Predictor('emotion_model.pt')

up = st.file_uploader('Episode CSV', type=['csv'])
if up is None: st.stop()
try:
    raw = pd.read_csv(up, encoding='utf-8-sig')
except Exception as e:
    st.error(f'Could not read the file as CSV: {e}'); st.stop()
missing = check_columns(raw)
if missing:
    st.error(f'Missing required column(s): {missing}. The CSV must contain at least {REQUIRED_COLUMNS}. Found: {list(raw.columns)}'); st.stop()
df, bad = clean_episode(raw)
if bad: st.warning(f'{bad} row(s) with a non-numeric start_s were dropped.')
if df.empty: st.error('No usable rows.'); st.stop()
st.success(f'{len(df)} clips loaded · episode length ≈ {df.start_s.max()/60:.1f} min')

pred = get_predictor(); bar = st.progress(0.0, text='Embedding transcripts…'); t0 = time.time()
res, probs = pred.predict(df, progress=lambda f: bar.progress(f, text=f'Embedding transcripts… {int(f*100)}%'))
bar.progress(1.0, text=f'Done in {time.time()-t0:.1f}s'); st.caption(f'Processed in {time.time()-t0:.1f} s on CPU')

cols = ['start_min', 'transcript', 'emotion', 'confidence']
st.subheader('Predicted emotion per clip'); st.dataframe(res[cols], use_container_width=True, height=320)
st.download_button('⬇️ Download predictions (CSV)', res[cols].to_csv(index=False).encode('utf-8-sig'), 'predicted_emotions.csv', 'text/csv')

classes = pred.classes; pal = dict(zip(classes, sns.color_palette('tab20', len(classes))))
st.subheader('Emotion trend (share of each emotion per 5-minute bin)')
sh = bin_shares(res)
fig, ax = plt.subplots(figsize=(11, 4))
for e in sh.columns: ax.plot(sh.index, sh[e], marker='o', label=e, color=pal.get(e), lw=2 if e != 'neutral' else 1.2, ls='-' if e != 'neutral' else '--')
ax.set_xlabel('minutes from start'); ax.set_ylabel('share of clips'); ax.legend(ncol=4, fontsize=8); st.pyplot(fig)
with st.expander('Stacked view'):
    fig2, ax2 = plt.subplots(figsize=(11, 3.5)); sh.plot.bar(stacked=True, ax=ax2, color=[pal.get(e) for e in sh.columns], width=.9); ax2.set_xlabel('bin start (min)'); ax2.legend(ncol=6, fontsize=7); st.pyplot(fig2)

st.subheader('Per-clip emotion timeline')
shown = [c for c in classes if c in set(res.emotion)]; order = {e: i for i, e in enumerate(shown)}
fig3, ax3 = plt.subplots(figsize=(11, 4)); r = res[res.emotion.isin(order)]
ax3.scatter(r.start_min, r.emotion.map(order), c=[pal[e] for e in r.emotion], s=22 + 60 * r.confidence.fillna(0))
ax3.set_yticks(range(len(shown))); ax3.set_yticklabels(shown); ax3.set_xlabel('minutes from start'); ax3.grid(alpha=.3); st.pyplot(fig3)
