"""Controllo con lunghezza fissa: tutti i testi troncati alle prime 200 parole.

Si tengono solo i testi con almeno 200 parole; nel training si bilanciano i modelli
(192 testi per modello), nel test restano 40 per modello. Esecuzione dalla radice del repo:
  python controlli/controllo_lunghezza_fissa.py

Confronti:
  E. solo lunghezza (sul set troncato): deve essere vicino al caso (25%)
  F. solo formattazione (11 conteggi) sul testo troncato
  G. StyloMetrix sul testo troncato, tipografia originale
  H. StyloMetrix sul testo troncato e normalizzato (stessa normalizzazione di controllo_formattazione.py)

Richiede le dipendenze di requirements.txt e il modello spaCy en_core_web_trf.
Le feature intermedie vanno in controlli/cache/, che non e' versionata.
"""
import os
import re
from pathlib import Path

os.environ.setdefault('OTEL_SDK_DISABLED', 'true')

import pandas as pd
from controllo_formattazione import (REPO, CACHE, feature_cols, grouped_eval, groups,
                                     normalize, extract, fmt_df, length_df)

N = 200


def cut_words(text, n=N):
    """Taglia il testo grezzo dopo la n-esima parola, senza toccare il resto (incluse le a-capo)."""
    ends = [m.end() for m in re.finditer(r'\S+', text)]
    if len(ends) <= n:
        return text
    return text[:ends[n - 1]]


def keep_long(df):
    nw = df['output'].str.split().str.len()
    return df[nw >= N].copy()


def balance(df):
    m = df['modello'].value_counts().min()
    return pd.concat([g.head(m) for _, g in df.groupby('modello')]).reset_index(drop=True)


def main():
    tr = balance(keep_long(pd.read_csv(REPO / 'corpus_training.csv')))
    te = keep_long(pd.read_csv(REPO / 'test_set.csv'))
    print('train', tr['modello'].value_counts().to_dict(), 'test', te['modello'].value_counts().to_dict(), flush=True)

    tr['output_t'] = tr['output'].map(cut_words)
    te['output_t'] = te['output'].map(cut_words)
    y_tr, y_te = tr['modello'].values, te['modello'].values
    g_tr = groups(tr)

    tmp_tr = tr.assign(output=tr['output_t'])
    tmp_te = te.assign(output=te['output_t'])
    grouped_eval(length_df(tmp_tr), y_tr, g_tr, length_df(tmp_te), y_te, 'E. solo lunghezza (set troncato)')
    grouped_eval(fmt_df(tmp_tr), y_tr, g_tr, fmt_df(tmp_te), y_te, 'F. solo formattazione (set troncato)')

    CACHE.mkdir(exist_ok=True)
    cache_g = (CACHE / 'troncato_train.csv', CACHE / 'troncato_test.csv')
    if all(p.exists() for p in cache_g):
        gtr, gte = pd.read_csv(cache_g[0]), pd.read_csv(cache_g[1])
    else:
        gtr = extract(tmp_tr['output']); gtr.to_csv(cache_g[0], index=False)
        gte = extract(tmp_te['output']); gte.to_csv(cache_g[1], index=False)
    cols = [c for c in feature_cols(gtr) if c in gte.columns]
    grouped_eval(gtr[cols], y_tr, g_tr, gte[cols], y_te, 'G. StyloMetrix, troncato (tipografia originale)')

    ntr = tr.assign(output=tr['output_t'].map(normalize).map(cut_words))
    nte = te.assign(output=te['output_t'].map(normalize).map(cut_words))
    cache_h = (CACHE / 'troncato_normalizzato_train.csv', CACHE / 'troncato_normalizzato_test.csv')
    if all(p.exists() for p in cache_h):
        htr, hte = pd.read_csv(cache_h[0]), pd.read_csv(cache_h[1])
    else:
        htr = extract(ntr['output']); htr.to_csv(cache_h[0], index=False)
        hte = extract(nte['output']); hte.to_csv(cache_h[1], index=False)
    cols = [c for c in feature_cols(htr) if c in hte.columns]
    grouped_eval(htr[cols], y_tr, g_tr, hte[cols], y_te, 'H. StyloMetrix, troncato e normalizzato')


if __name__ == '__main__':
    main()
