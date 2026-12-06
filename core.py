"""Inference helpers for the Urdu podcast emotion app (no Streamlit imports, so they are unit-testable)."""
import numpy as np, pandas as pd, torch, torch.nn as nn

REQUIRED_COLUMNS = ['start_s', 'transcript']

class Net(nn.Module):
    def __init__(self, d, K, hidden=(512, 128), drop=0.3):
        super().__init__(); L = []; p = d
        for h in hidden: L += [nn.Linear(p, h), nn.ReLU(), nn.Dropout(drop)]; p = h
        self.f = nn.Sequential(*L, nn.Linear(p, K))
    def forward(self, x): return self.f(x)

def check_columns(df):
    """Return the list of required columns that are missing."""
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]

def clean_episode(df):
    df = df.copy()
    df['start_s'] = pd.to_numeric(df['start_s'], errors='coerce')
    bad = int(df['start_s'].isna().sum())
    df = df.dropna(subset=['start_s']).sort_values('start_s').reset_index(drop=True)
    df['transcript'] = df['transcript'].fillna('').astype(str)
    return df, bad

class Predictor:
    def __init__(self, artifact_path='emotion_model.pt'):
        from transformers import AutoTokenizer, AutoModel
        art = torch.load(artifact_path, map_location='cpu', weights_only=False)
        self.classes, self.prefix, self.max_len = art['classes'], art['prefix'], art['max_len']
        self.tok = AutoTokenizer.from_pretrained(art['hf_name'])
        self.enc = AutoModel.from_pretrained(art['hf_name']).eval()
        self.mu, self.sd = art['mu'], art['sd']
        self.net = Net(len(self.mu), len(self.classes), tuple(art['hidden'])); self.net.load_state_dict(art['state_dict']); self.net.eval()

    @torch.inference_mode()
    def embed(self, texts, bs=32, progress=None):
        texts = [self.prefix + t for t in texts]; order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), self.enc.config.hidden_size), np.float32)
        for s in range(0, len(texts), bs):
            ids = order[s:s + bs]
            b = self.tok([texts[i] for i in ids], return_tensors='pt', padding=True, truncation=True, max_length=self.max_len)
            h = self.enc(**b).last_hidden_state; m = b['attention_mask'].unsqueeze(-1).float()
            out[ids] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).numpy()          # mean pooling (same as training)
            if progress: progress(min(s + bs, len(texts)) / len(texts))
        return out

    @torch.inference_mode()
    def predict(self, df, progress=None):
        has = df['transcript'].str.split().str.len().fillna(0) >= 1
        probs = np.full((len(df), len(self.classes)), np.nan, np.float32)
        if has.any():
            X = self.embed(df.loc[has, 'transcript'].tolist(), progress=progress)
            probs[has.values] = torch.softmax(self.net(torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)), 1).numpy()
        res = df.copy(); res['start_min'] = (res['start_s'] / 60).round(2)
        res['emotion'] = [self.classes[i] if h else 'no_text' for i, h in zip(np.nan_to_num(probs, nan=-1).argmax(1), has)]
        res['confidence'] = np.where(has, np.nanmax(np.where(np.isnan(probs), -1, probs), axis=1), np.nan).round(3)
        return res, probs

def bin_shares(res, bin_min=5):
    d = res[res.emotion != 'no_text'].copy(); d['bin'] = (d['start_s'] / 60 // bin_min * bin_min).astype(int)
    c = d.groupby(['bin', 'emotion']).size().unstack('emotion').fillna(0)
    return c.div(c.sum(1), axis=0)
