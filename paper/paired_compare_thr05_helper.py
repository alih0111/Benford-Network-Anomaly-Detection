import numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_transfer_2018_merged as M

def fit_and_score(tr, te, cols_fn):
    cols = cols_fn(tr)
    Xtr = np.nan_to_num(tr[cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Xte = np.nan_to_num(te.reindex(columns=cols).to_numpy(dtype=np.float64),
                        nan=0.0, posinf=0.0, neginf=0.0)
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-12] = 1.0
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ytr, gtr = tr["y"].to_numpy(), tr["__grp"].to_numpy()
    thr = M.pick_threshold_oof(Xtr, ytr, gtr)
    return M.predict(M.fit_logreg(Xtr, ytr), Xte), thr
