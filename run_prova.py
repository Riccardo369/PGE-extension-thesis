import types
import pandas as pd
import yaml
import warnings

from pypge.search import PGE
from pypge import evaluate


if __name__ == "__main__":

    warnings.filterwarnings("ignore", message="ignoring `maxfev` argument", category=RuntimeWarning)

    df = pd.read_csv("data/benchmarks/explicit/nguyen_01_clean.csv")
    df.columns = df.columns.str.strip()
    
    X_labels = ["x"]
    Y_label = "out"

    X = df[X_labels].values.T
    y = df[Y_label].values

    with open("test_prova.yaml", "r") as f:
        config = yaml.safe_load(f)

    config["workers"] = 0
    config["usable_vars"] = X_labels
    config["search_vars"] = X_labels

    pge = PGE(**config)

    # Override temporaneo in memoria (non modifica search.py su disco)
    def safe_eval_local(self, models, peek=False, progress=False):
        for modl in models:
            passed = evaluate.eval_model(modl, self.vars, self.X_train, self.Y_train, self.err_method)
            if passed and modl.error is None:
                if peek:
                    modl.peek_score, modl.peek_r2, modl.peek_evar = modl.score, modl.r2, modl.evar
                    modl.peek_aic, modl.peek_bic = modl.aic, modl.bic
                    modl.peek_chisqr, modl.peek_redchi = modl.chisqr, modl.redchi
                    modl.peek_nfev = 1
                    self.peek_nfev += 1
                    self.peekd_models += 1
                    modl.peeked = True
                else:
                    modl.eval_nfev += 1
                    self.eval_nfev += 1
                    self.evald_models += 1
                    modl.evaluated = True
                modl.improve_score = -0.000001 * modl.score
                modl.improve_r2 = -0.000001 * modl.r2
                modl.improve_evar = -0.000001 * modl.evar
                modl.improve_aic = -0.000001 * modl.aic
                modl.improve_bic = -0.000001 * modl.bic
                modl.improve_redchi = -0.000001 * modl.redchi

    pge.eval_models_local = types.MethodType(safe_eval_local, pge)
    pge.fit(X, y)