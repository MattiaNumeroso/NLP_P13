"""Controllo sulla formattazione e sulla tipografia.

Due fasi (eseguire dalla radice del repo):
  python controlli/controllo_formattazione.py baseline
      riproduce il Random Forest sulle 163 feature (CV e test) e confronta le baseline
      di sola lunghezza e di sola formattazione (11 conteggi)
  python controlli/controllo_formattazione.py normalizzazione
      normalizza tipografia e markdown, rigenera le feature StyloMetrix e rifa il Random Forest

Richiede le dipendenze di requirements.txt e il modello spaCy en_core_web_trf.
La prima esecuzione della normalizzazione ricalcola StyloMetrix (alcuni minuti); i risultati
intermedi vanno in controlli/cache/, che non e' versionata.
"""
import os
import re
import sys
from pathlib import Path

os.environ.setdefault('OTEL_SDK_DISABLED', 'true')

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

REPO = Path(__file__).resolve().parents[1]
CACHE = Path(__file__).resolve().parent / 'cache'

# stessi gruppi di src/config.py (corrispondenza per sottostringa, come in src/analysis.py)
PREFIXES = ['POS_', 'ST_', 'SY_', 'PUNCT', 'PS_', 'VT_', 'G_', 'L_']
META = {'modello', 'prompt_id', 'topic', 'prompt', 'output', 'text'}


def feature_cols(df):
    return [c for c in df.columns if c not in META and any(p in c for p in PREFIXES)]


def groups(df):
    """Gruppo = genere + prompt: lo stesso prompt non finisce mai sia in train sia in validazione."""
    return (df['topic'] + '_' + df['prompt_id'].astype(str)).values


def grouped_eval(X_tr, y_tr, g_tr, X_te, y_te, label):
    """Random Forest con CV raggruppata per prompt e test set; stessa logica del notebook 01."""
    X_tr = X_tr.fillna(0)
    X_te = X_te.fillna(0)
    keep = X_tr.columns[X_tr.std() > 0]
    X_tr, X_te = X_tr[keep], X_te[keep]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    cvs = cross_val_score(rf, X_tr, y_tr, groups=g_tr, cv=cv)
    rf.fit(X_tr, y_tr)
    acc = (rf.predict(X_te) == y_te).mean()
    print(f'{label:45s} n_feat={X_tr.shape[1]:4d}  CV={cvs.mean():.4f}  test={acc:.4f}', flush=True)
    return cvs.mean(), acc


def load_base():
    tr = pd.read_csv(REPO / 'corpus_training.csv')
    te = pd.read_csv(REPO / 'test_set.csv')
    ftr = pd.read_csv(REPO / 'corpus_training_features.csv')
    fte = pd.read_csv(REPO / 'test_set_features.csv')
    return tr, te, ftr, fte


def length_df(d):
    t = d['output'].fillna('')
    return pd.DataFrame({'n_parole': t.str.split().str.len(), 'n_char': t.str.len()})


def fmt_df(d):
    """Undici conteggi di formattazione e tipografia, per 1000 caratteri."""
    t = d['output'].fillna('')
    n = t.str.len().clip(lower=1) / 1000
    return pd.DataFrame({
        'apostrofo_curvo': t.str.count('’') / n,
        'apostrofo_dritto': t.str.count("'") / n,
        'virgolette_curve': t.str.count('[“”]') / n,
        'trattino_lungo': t.str.count('—') / n,
        'trattino_medio': t.str.count('–') / n,
        'trattino_non_breaking': t.str.count('‑') / n,
        'spazio_stretto': t.str.count(' ') / n,
        'markdown_grassetto': t.str.count(r'\*\*') / n,
        'titolo_hash': t.str.count(r'(?m)^#') / n,
        'a_capo_doppio': t.str.count('\n\n') / n,
        'finale_senza_punt': (~t.str.strip().str[-1:].isin(list('.!?"”’'))).astype(float),
    })


def baseline():
    tr, te, ftr, fte = load_base()
    y_tr, y_te = ftr['modello'].values, fte['modello'].values
    g_tr = groups(ftr)

    cols = feature_cols(ftr)
    grouped_eval(ftr[cols], y_tr, g_tr, fte[cols], y_te, 'A. StyloMetrix (163 feature, testo intero)')
    grouped_eval(length_df(tr), y_tr, g_tr, length_df(te), y_te, 'B. solo lunghezza (parole, caratteri)')
    grouped_eval(fmt_df(tr), y_tr, g_tr, fmt_df(te), y_te, 'C. solo formattazione/tipografia')


def normalize(t):
    """Unifica apostrofi, virgolette, trattini e spazi; rimuove ** e i titoli #.
    Nota: il trattino lungo diventa ', ', quindi cambia anche la punteggiatura."""
    if not isinstance(t, str):
        return ''
    t = t.replace('’', "'").replace('‘', "'")
    t = t.replace('“', '"').replace('”', '"')
    t = t.replace('—', ', ').replace('–', '-').replace('‑', '-')
    t = t.replace(' ', ' ').replace(' ', ' ')
    t = t.replace('**', '')
    t = re.sub(r'(?m)^#+\s*', '', t)
    t = re.sub(r'(?m)^\s*(---+|\*\*\*+)\s*$', '', t)
    t = re.sub(r'[ \t]+', ' ', t)
    t = re.sub(r'\n{3,}', '\n\n', t)
    return t.strip()


def extract(texts):
    import stylo_metrix as sm
    return sm.StyloMetrix('en').transform(list(texts))


def normalizzazione():
    tr, te, ftr, fte = load_base()
    y_tr, y_te = ftr['modello'].values, fte['modello'].values
    g_tr = groups(ftr)
    ntr = tr.assign(output=tr['output'].map(normalize))
    nte = te.assign(output=te['output'].map(normalize))

    CACHE.mkdir(exist_ok=True)
    cache_tr, cache_te = CACHE / 'normalizzato_train.csv', CACHE / 'normalizzato_test.csv'
    if cache_tr.exists() and cache_te.exists():
        ntr_f, nte_f = pd.read_csv(cache_tr), pd.read_csv(cache_te)
    else:
        ntr_f = extract(ntr['output']); ntr_f.to_csv(cache_tr, index=False)
        nte_f = extract(nte['output']); nte_f.to_csv(cache_te, index=False)
    cols = [c for c in feature_cols(ntr_f) if c in nte_f.columns]
    grouped_eval(ntr_f[cols], y_tr, g_tr, nte_f[cols], y_te, 'D. StyloMetrix su testo normalizzato')


if __name__ == '__main__':
    fase = sys.argv[1] if len(sys.argv) > 1 else 'baseline'
    {'baseline': baseline, 'normalizzazione': normalizzazione}[fase]()
