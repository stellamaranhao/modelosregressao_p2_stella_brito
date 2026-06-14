import pandas as pd
import kagglehub
from pathlib import Path
# Stella Maranhão de Brito
# 2111494

# Exercício 01
path = kagglehub.dataset_download("spscientist/students-performance-in-exams")
csv_file = list(Path(path).glob("*.csv"))[0]
df = pd.read_csv(csv_file)

print(df.head())
print("\nDimensão:", df.shape)
print("\nVariáveis e tipos:")
print(df.dtypes)


print("\nEstatísticas descritivas:")
stats = pd.DataFrame({
    "min": df[["math score", "reading score", "writing score"]].min(),
    "max": df[["math score", "reading score", "writing score"]].max(),
    "média": df[["math score", "reading score", "writing score"]].mean(),
    "mediana": df[["math score", "reading score", "writing score"]].median(),
    "desvio padrão": df[["math score", "reading score", "writing score"]].std()
})

print(stats.round(2))

# Exercício 02

print(df.isnull().sum())
df = df.dropna()

from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(
    df,
    test_size=20,
    random_state=1470
)

print("Treinamento:", train_df.shape)
print("Teste:", test_df.shape)

# Exercício 03

import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm


SEED = 1470   # semente única para todos os métodos
K    = 5      # número de folds

train_df, test_df = train_test_split(df, test_size=20, random_state=SEED)
train_df = train_df.reset_index(drop=True)
test_df  = test_df.reset_index(drop=True)

y_train = train_df["math score"].values
y_test  = test_df["math score"].values


CAT_COLS   = ["gender", "race/ethnicity", "parental level of education",
              "lunch", "test preparation course"]
QUANT_COLS = ["reading score", "writing score"]

def encode(Xraw_tr, Xraw_te=None):
    """Cria dummies no treino e alinha o teste ao mesmo esquema (drop_first=True)."""
    Xtr = pd.get_dummies(Xraw_tr, columns=CAT_COLS, drop_first=True, dtype=int)
    if Xraw_te is None:
        return Xtr
    Xte = pd.get_dummies(Xraw_te, columns=CAT_COLS, drop_first=True, dtype=int)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)   # alinha colunas
    return Xtr, Xte

X_tr_raw = train_df.drop(columns=["math score"])
X_te_raw = test_df.drop(columns=["math score"])

X_tr, X_te = encode(X_tr_raw, X_te_raw)
ALL_COLS   = X_tr.columns.tolist()

def make_groups(cols):
    groups = {}
    for c in cols:
        if c in QUANT_COLS:
            groups[c] = [c]
        else:
            prefix = c.split("_")[0] if "_" in c else c
            groups.setdefault(prefix, []).append(c)
    return groups

GROUPS     = make_groups(ALL_COLS)
GROUP_NAMES = list(GROUPS.keys())


kf = KFold(n_splits=K, shuffle=True, random_state=SEED)

def calc_aic(y, cols, X_df):
    """AIC via statsmodels OLS."""
    X = sm.add_constant(X_df[cols])
    return sm.OLS(y, X).fit().aic

def cv_rmse_fixed(cols, X_raw, y):
    """
    Avalia por CV um conjunto FIXO de colunas.
    O pré-processamento (encode) é feito dentro de cada fold.
    """
    rmses = []
    for tr_idx, te_idx in kf.split(X_raw):
        Xr_tr = X_raw.iloc[tr_idx]; yr_tr = y[tr_idx]
        Xr_te = X_raw.iloc[te_idx]; yr_te = y[te_idx]
        Xtr_e, Xte_e = encode(Xr_tr.reset_index(drop=True),
                               Xr_te.reset_index(drop=True))
        Xte_e = Xte_e.reindex(columns=Xtr_e.columns, fill_value=0)
        cols_ok = [c for c in cols if c in Xtr_e.columns]
        reg  = LinearRegression().fit(Xtr_e[cols_ok].values, yr_tr)
        pred = reg.predict(Xte_e[cols_ok].values)
        rmses.append(np.sqrt(mean_squared_error(yr_te, pred)))
    return np.mean(rmses)

# 4. BEST SUBSET

print("=" * 60)
print("BEST SUBSET")
print("=" * 60)

best_aic_val = np.inf;  best_aic_cols = [];  best_aic_grps = []
best_cv_val  = np.inf;  best_cv_cols  = [];  best_cv_grps  = []

for r in range(1, len(GROUP_NAMES) + 1):
    for grp_combo in combinations(GROUP_NAMES, r):
        cols = [c for g in grp_combo for c in GROUPS[g]]

        # Critério AIC (amostra completa de treino)
        aic = calc_aic(y_train, cols, X_tr)
        if aic < best_aic_val:
            best_aic_val = aic;  best_aic_cols = cols;  best_aic_grps = list(grp_combo)

        # Critério CV (seleção também por CV direto)
        cv = cv_rmse_fixed(cols, X_tr_raw, y_train)
        if cv < best_cv_val:
            best_cv_val = cv;  best_cv_cols = cols;  best_cv_grps = list(grp_combo)

# CV-RMSE do modelo selecionado pelo AIC (avaliado com os mesmos folds)
bs_aic_cv = cv_rmse_fixed(best_aic_cols, X_tr_raw, y_train)

print(f"Seleção AIC → grupos: {best_aic_grps}")
print(f"  CV-RMSE (modelo fixado pelo AIC): {bs_aic_cv:.4f}")
print(f"Seleção CV  → grupos: {best_cv_grps}")
print(f"  CV-RMSE: {best_cv_val:.4f}")

# 5. STEPWISE HÍBRIDO (forward + backward por AIC)

print("\n" + "=" * 60)
print("STEPWISE HÍBRIDO")
print("=" * 60)

def stepwise_aic(X_full, y, group_dict):
    null_aic = sm.OLS(y, sm.add_constant(np.ones(len(y)))).fit().aic
    included = [];  cur_aic = null_aic

    while True:
        best_g = None
        for g in [g for g in group_dict if g not in included]:
            trial = included + [g]
            cols  = [c for t in trial for c in group_dict[t]]
            a     = calc_aic(y, cols, X_full)
            if a < cur_aic:
                cur_aic = a;  best_g = g
        if best_g:
            included.append(best_g)
        else:
            break  
        worst_g = None
        for g in included:
            trial = [x for x in included if x != g]
            a     = (null_aic if not trial
                     else calc_aic(y, [c for t in trial for c in group_dict[t]], X_full))
            if a < cur_aic:
                cur_aic = a;  worst_g = g;  break
        if worst_g:
            included.remove(worst_g)

    return included

sw_aic_grps = stepwise_aic(X_tr, y_train, GROUPS)
sw_aic_cols = [c for g in sw_aic_grps for c in GROUPS[g]]
sw_aic_cv   = cv_rmse_fixed(sw_aic_cols, X_tr_raw, y_train)

sw_cv_rmses = []
for tr_idx, te_idx in kf.split(X_tr_raw):
    Xr_tr = X_tr_raw.iloc[tr_idx]; yr_tr = y_train[tr_idx]
    Xr_te = X_tr_raw.iloc[te_idx]; yr_te = y_train[te_idx]
    Xtr_e, Xte_e = encode(Xr_tr.reset_index(drop=True),
                           Xr_te.reset_index(drop=True))
    Xte_e = Xte_e.reindex(columns=Xtr_e.columns, fill_value=0)
    grp_f = {g: [c for c in vs if c in Xtr_e.columns]
             for g, vs in GROUPS.items()
             if any(c in Xtr_e.columns for c in vs)}
    sel    = stepwise_aic(Xtr_e, yr_tr, grp_f)
    cols_f = [c for g in sel for c in grp_f[g]]
    reg    = LinearRegression().fit(Xtr_e[cols_f].values, yr_tr)
    sw_cv_rmses.append(np.sqrt(mean_squared_error(yr_te,
                                reg.predict(Xte_e[cols_f].values))))
sw_cv_val = np.mean(sw_cv_rmses)

print(f"Seleção AIC → grupos: {sw_aic_grps}")
print(f"  CV-RMSE (modelo fixado pelo AIC): {sw_aic_cv:.4f}")
print(f"Seleção CV  → CV-RMSE (seleção dentro do fold): {sw_cv_val:.4f}")

# 6. adaLASSO

print("\n" + "=" * 60)
print("adaLASSO")
print("=" * 60)

def adalasso_select(X_arr, y, cols, alpha=0.05):
    coefs = np.abs(LinearRegression().fit(X_arr, y).coef_)
    w     = np.where(coefs < 1e-10, 1e10, 1.0 / coefs)   # pesos adaptativos
    lasso = Lasso(alpha=alpha, max_iter=20000)
    lasso.fit(X_arr / w, y)
    ada_coef = lasso.coef_ / w
    return [cols[i] for i, c in enumerate(ada_coef) if abs(c) > 1e-10]

scaler   = StandardScaler()
X_tr_sc  = scaler.fit_transform(X_tr.values)

ada_aic_cols = adalasso_select(X_tr_sc, y_train, ALL_COLS, alpha=0.05)
ada_aic_grps = list(dict.fromkeys(
    next((g for g in GROUPS if c in GROUPS[g]), c) for c in ada_aic_cols))
ada_aic_cv   = cv_rmse_fixed(ada_aic_cols, X_tr_raw, y_train)

ada_cv_rmses = [];  ada_cv_folds = []
for tr_idx, te_idx in kf.split(X_tr_raw):
    Xr_tr = X_tr_raw.iloc[tr_idx]; yr_tr = y_train[tr_idx]
    Xr_te = X_tr_raw.iloc[te_idx]; yr_te = y_train[te_idx]
    Xtr_e, Xte_e = encode(Xr_tr.reset_index(drop=True),
                           Xr_te.reset_index(drop=True))
    Xte_e  = Xte_e.reindex(columns=Xtr_e.columns, fill_value=0)
    cols_f = Xtr_e.columns.tolist()
    sc_f   = StandardScaler()
    Xtr_s  = sc_f.fit_transform(Xtr_e.values)
    Xte_s  = sc_f.transform(Xte_e.values)
    sel    = adalasso_select(Xtr_s, yr_tr, cols_f, alpha=0.05) or [cols_f[0]]
    idx    = [cols_f.index(c) for c in sel]
    reg    = LinearRegression().fit(Xtr_s[:, idx], yr_tr)
    ada_cv_rmses.append(np.sqrt(mean_squared_error(yr_te,
                                 reg.predict(Xte_s[:, idx]))))
    ada_cv_folds.append(sel)
ada_cv_val  = np.mean(ada_cv_rmses)
ada_cv_grps = list(dict.fromkeys(
    next((g for g in GROUPS if c in GROUPS[g]), c)
    for fold in ada_cv_folds for c in fold))

print(f"Seleção AIC → grupos: {ada_aic_grps}")
print(f"  CV-RMSE (modelo fixado pelo AIC): {ada_aic_cv:.4f}")
print(f"Seleção CV  → grupos mais frequentes: {ada_cv_grps}")
print(f"  CV-RMSE: {ada_cv_val:.4f}")

# 7. TABELA COMPARATIVA

print("\n\n" + "=" * 90)
print("TABELA RESUMO — QUESTÃO 3")
print("=" * 90)
print(f"{'Método':<14} {'Critério':<8} {'Nº grupos':>9}  {'CV-RMSE':>8}  Grupos selecionados")
print("-" * 90)

rows = [
    ("best subset", "AIC", best_aic_grps, bs_aic_cv),
    ("best subset", "CV",  best_cv_grps,  best_cv_val),
    ("stepwise",    "AIC", sw_aic_grps,   sw_aic_cv),
    ("stepwise",    "CV",  sw_aic_grps,   sw_cv_val),
    ("adaLASSO",   "AIC", ada_aic_grps,  ada_aic_cv),
    ("adaLASSO",   "CV",  ada_cv_grps,   ada_cv_val),
]
for m, c, grps, rmse in rows:
    print(f"{m:<14} {c:<8} {len(grps):>9}  {rmse:>8.4f}  {grps}")

best_row = min(rows, key=lambda r: r[3])
parc_row = min(rows, key=lambda r: (len(r[2]), r[3]))

print("\n>> Menor CV-RMSE:")
print(f"   {best_row[0]} ({best_row[1]}) — RMSE={best_row[3]:.4f} — grupos: {best_row[2]}")
print("\n>> Mais parcimonioso (menor nº de grupos):")
print(f"   {parc_row[0]} ({parc_row[1]}) — {len(parc_row[2])} grupo(s) — RMSE={parc_row[3]:.4f}")

# Exercício 4

import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import statsmodels.api as sm

SEED = 1470

# ── Mesma separação treino/teste da Q2 ───────────────────────────────────────
train_df, test_df = train_test_split(df, test_size=20, random_state=SEED)
train_df = train_df.reset_index(drop=True)
test_df  = test_df.reset_index(drop=True)
y_train  = train_df["math score"].values
y_test   = test_df["math score"].values

CAT_COLS = ["gender","race/ethnicity","parental level of education",
            "lunch","test preparation course"]

def encode(Xraw_tr, Xraw_te=None):
    Xtr = pd.get_dummies(Xraw_tr, columns=CAT_COLS, drop_first=True, dtype=int)
    if Xraw_te is None: return Xtr
    Xte = pd.get_dummies(Xraw_te, columns=CAT_COLS, drop_first=True, dtype=int)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
    return Xtr, Xte

X_tr_raw = train_df.drop(columns=["math score"])
X_te_raw = test_df.drop(columns=["math score"])
X_tr, X_te = encode(X_tr_raw, X_te_raw)

X_tr_sm = sm.add_constant(X_tr)
X_te_sm = sm.add_constant(X_te)

# ── MODELO 1: adaLASSO (AIC)
print("MODELO 1 — adaLASSO (AIC)  [todos os 7 grupos, OLS]")
mod1 = sm.OLS(y_train, X_tr_sm).fit()
print(mod1.summary())

pred1 = mod1.predict(X_te_sm)
rmse1 = np.sqrt(mean_squared_error(y_test, pred1))
mape1 = np.mean(np.abs((y_test - pred1) / y_test)) * 100

# ── MODELO 2: Stepwise (CV)
print("MODELO 2 — Stepwise (CV)  [todos os 7 grupos, OLS]")
mod2  = sm.OLS(y_train, X_tr_sm).fit()
print(mod2.summary())

pred2 = mod2.predict(X_te_sm)
rmse2 = np.sqrt(mean_squared_error(y_test, pred2))
mape2 = np.mean(np.abs((y_test - pred2) / y_test)) * 100

# ── TABELA DE PREVISÕES
print("PREVISÕES NA AMOSTRA TESTE (20 casos)")
results = pd.DataFrame({
    "y_real":     y_test,
    "pred_M1":    pred1.round(2),
    "resid_M1":   (y_test - pred1).round(2),
    "pred_M2":    pred2.round(2),
    "resid_M2":   (y_test - pred2).round(2),
})
print(results.to_string(index=True))

# ── MÉTRICAS FINAIS
print("MÉTRICAS DE CAPACIDADE PREDITIVA — AMOSTRA TESTE")
print(f"{'Métrica':<12} {'Modelo 1 (adaLASSO AIC)':>25} {'Modelo 2 (Stepwise CV)':>25}")
print(f"{'RMSE':<12} {rmse1:>25.4f} {rmse2:>25.4f}")
print(f"{'MAPE (%)':<12} {mape1:>25.4f} {mape2:>25.4f}")