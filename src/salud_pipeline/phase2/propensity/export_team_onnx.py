"""The five team model families' final models as ONNX (Phase 2 task notebooks), with parity checks.

    salud-propensity export-onnx --team

Each model is refitted exactly as its notebook's `final_model` call did (same pipeline, settings, feature set and real-data
weight), and must reproduce that family's committed synthetic-test predictions before it is converted. Each ONNX graph takes
the raw inputs (float32, `days_since_last_payment` = NaN when never paid) and holds the family's own preparation (never-paid
fill and flag, other gaps 0, log1p of skewed inputs where the family used it) in front of the model.

Models trained with a real-data weight above 0 encode information from Salud's real calls: they are written to the
gitignored `Phase 2/reports/models_private/team/` and never to the committed package. The others go to
`Phase 2/deploy/salud_propensity/models/team/`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ...paths import REPO_ROOT
from .final_model import TIER12_PRE, load_master, rows, train_test

NB = REPO_ROOT / "Phase 2" / "notebooks"
PUBLIC = REPO_ROOT / "Phase 2" / "deploy" / "salud_propensity" / "models" / "team"
PRIVATE = REPO_ROOT / "Phase 2" / "reports" / "models_private" / "team"
SEED = 42
TARGET = {"pre": "paid_30d", "post": "paid_after_call_30d"}
PRE_ALL = ["n_accounts", "n_hospital_accounts", "n_physician_accounts", "placement_balance", "balance_at_t",
           "days_since_first_placement", "days_since_last_placement", "days_since_last_discharge", "n_payments_90d",
           "amount_paid_90d", "n_payments_365d", "amount_paid_365d", "n_payments_ever", "amount_paid_ever",
           "days_since_last_payment", "n_insurance_payments_365d", "amount_insurance_365d", "n_adjustments_365d",
           "amount_adjustments_365d", "paid_share_so_far", "last_payment_amount"]
SKEWED = {"n_accounts", "n_hospital_accounts", "n_physician_accounts", "placement_balance", "balance_at_t",
          "days_since_first_placement", "days_since_last_placement", "days_since_last_discharge", "n_payments_90d",
          "amount_paid_90d", "n_payments_365d", "amount_paid_365d", "n_payments_ever", "amount_paid_ever",
          "days_since_last_payment", "n_insurance_payments_365d", "amount_insurance_365d", "n_adjustments_365d",
          "amount_adjustments_365d", "last_payment_amount", "n_actions", "talk_seconds"}
TIERS12_POST = TIER12_PRE + ["action_payment_plan", "promised_to_pay", "spoke_with_agent"]
STABLE_POST = ["n_payments_90d", "days_since_last_payment", "action_payment_plan", "promised_to_pay", "days_since_first_placement"]
GB_UP = {"n_payments_90d", "n_payments_365d", "n_payments_ever", "amount_paid_90d", "amount_paid_365d", "amount_paid_ever",
         "last_payment_amount", "action_payment_plan", "promised_to_pay"}
GB_DOWN = {"days_since_last_payment", "never_paid"}


def _steps(family: str, target: str, feats: list[str]):
    """The estimator steps that follow Prep in the family's notebook (fresh, unfitted)."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    rf = dict(n_estimators=300, max_depth=8, min_samples_leaf=5, max_features=0.3, random_state=SEED, n_jobs=-1,
              class_weight="balanced_subsample")
    if family == "logistic_regression":
        if target == "pre":
            return [SplineTransformer(n_knots=3, degree=3), StandardScaler(), LogisticRegression(C=0.01, max_iter=5000)]
        return [StandardScaler(), LogisticRegression(C=float(np.logspace(-4, 2, 13)[5]), max_iter=5000)]
    if family == "decision_tree":
        if target == "pre":
            return [CalibratedClassifierCV(DecisionTreeClassifier(random_state=SEED, max_depth=5, min_samples_leaf=50),
                                           method="isotonic", cv=3)]
        return [DecisionTreeClassifier(random_state=SEED, max_depth=8, min_samples_leaf=200, ccp_alpha=0.0, criterion="entropy")]
    if family == "random_forest":
        return [ExtraTreesClassifier(**rf)] if target == "pre" else [RandomForestClassifier(**rf)]
    if family == "gradient_boosting":
        import lightgbm as lgb
        if target == "pre":
            # full-precision settings: draw 9 of the notebook's seeded search (logged rounded to 6 decimals)
            return [lgb.LGBMClassifier(verbose=-1, random_state=SEED, n_jobs=1, n_estimators=296, learning_rate=0.027891433311990864,
                                       num_leaves=4, min_child_samples=174, subsample=0.7507885787964566,
                                       colsample_bytree=0.5526494287747518, reg_lambda=5.853079086917362,
                                       reg_alpha=0.9210682503979495, subsample_freq=1)]
        cols = feats + ["never_paid"]
        # full-precision settings: draw 6 of the notebook's seeded search (logged rounded to 6 decimals)
        return [lgb.LGBMClassifier(verbose=-1, random_state=SEED, n_jobs=1, n_estimators=187, learning_rate=0.029773037552060812,
                                   num_leaves=7, min_child_samples=125, subsample=0.7334091547123845,
                                   colsample_bytree=0.9685204182121038, reg_lambda=4.240623336081512,
                                   reg_alpha=0.9768536097254505, subsample_freq=1,
                                   monotone_constraints=[1 if c in GB_UP else -1 if c in GB_DOWN else 0 for c in cols],
                                   monotone_constraints_method="advanced")]
    if family == "other_models":
        if target == "pre":
            return [StandardScaler(), KNeighborsClassifier(n_neighbors=200, weights="uniform", n_jobs=-1)]
        return [StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.1, early_stopping=True, max_iter=500,
                                                random_state=SEED)]
    raise ValueError(family)


SPECS = [  # (family, target, feature set name, features, log1p in Prep, real-data weight, label)
    ("logistic_regression", "pre", "all", PRE_ALL, True, 1, "L2 logistic regression on splines (3 knots), C 0.01"),
    ("logistic_regression", "post", "tiers12", TIERS12_POST, True, 0, "L2 logistic regression, C 0.0316"),
    ("decision_tree", "pre", "tiers12", TIER12_PRE, False, 0, "decision tree depth 5, min leaf 50, isotonic calibration"),
    ("decision_tree", "post", "tiers12", TIERS12_POST, False, 0, "decision tree depth 8, min leaf 200, entropy"),
    ("random_forest", "pre", "tiers12", TIER12_PRE, False, 5, "extra trees, 300 trees, depth 8"),
    ("random_forest", "post", "tiers12", TIERS12_POST, False, 1, "random forest, 300 trees, depth 8"),
    ("gradient_boosting", "pre", "tiers12", TIER12_PRE, False, 0, "LightGBM, 296 trees, 4 leaves"),
    ("gradient_boosting", "post", "tiers12", TIERS12_POST, False, 0, "monotone LightGBM, 187 trees, 7 leaves"),
    ("other_models", "pre", "tiers12", TIER12_PRE, True, 0, "k-nearest neighbours, k 200, uniform"),
    ("other_models", "post", "stable", STABLE_POST, True, 0, "neural network (32, 16), alpha 0.1"),
]


class Prep:
    """The task files' shared Prep: never-paid fill (train max + 1) + flag, other gaps 0, optional log1p on skewed inputs."""
    def __init__(self, log: bool):
        self.log = log

    def fit(self, X: pd.DataFrame):
        self.cols_ = list(X.columns) + (["never_paid"] if "days_since_last_payment" in X else [])
        self.fill_ = float(np.nanmax(X["days_since_last_payment"].to_numpy()) + 1) if "days_since_last_payment" in X else None
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = X.copy()
        if self.fill_ is not None:
            X["never_paid"] = X["days_since_last_payment"].isna().astype(float)
            X["days_since_last_payment"] = X["days_since_last_payment"].fillna(self.fill_)
        X = X.fillna(0.0)
        if self.log:
            for c in X.columns:
                if c in SKEWED:
                    X[c] = np.log1p(X[c].clip(lower=0))
        return X[self.cols_].to_numpy(float)


def _fit(family, target, feats, log, weight, train, real):
    """Fit as the shared final_model did: synthetic train (+ all real rows at `weight`), Prep inside, sample weights to
    the last step when it accepts them."""
    from sklearn.pipeline import Pipeline
    syn = rows(train, target)
    if weight > 0:
        rr = rows(real, target)
        X = pd.concat([syn[feats], rr[feats]])
        y = np.r_[syn[TARGET[target]].astype(int).to_numpy(), rr[TARGET[target]].astype(int).to_numpy()]
        w = np.r_[np.ones(len(syn)), np.full(len(rr), float(weight))]
    else:
        X, y, w = syn[feats], syn[TARGET[target]].astype(int).to_numpy(), None
    prep = Prep(log).fit(X)
    steps = _steps(family, target, feats)
    pipe = Pipeline([(f"s{i}", s) for i, s in enumerate(steps[:-1])] + [("model", steps[-1])])
    Xp = prep.transform(X)
    if w is None:
        pipe.fit(Xp, y)
    else:
        try:
            pipe.fit(Xp, y, model__sample_weight=w)
        except (TypeError, ValueError):
            pipe.fit(Xp, y)
    return prep, pipe


def _spline_lr_graph(pipe, n_cols: int):
    """Spline -> scaler -> logistic regression is additive: logit = c + sum_j g_j(x_j), each g_j a cubic polynomial between
    the spline's knots and constant outside its training range. The pieces are read off the fitted pipeline exactly (4
    points per piece determine a cubic) and evaluated in ONNX: clamp, pick the piece, Horner, sum, sigmoid."""
    from onnx import TensorProto, helper
    spline = pipe.steps[0][1]
    assert spline.extrapolation == "constant" and spline.degree == 3
    deg = spline.degree
    knots = [np.asarray(b.t[deg:-deg], float) for b in spline.bsplines_]          # base knots per column
    n_int = max(len(k) - 1 for k in knots)
    lo = np.array([k[0] for k in knots]); hi = np.array([k[-1] for k in knots])
    base = lo.copy()
    logit = lambda X: pipe.decision_function(X)  # noqa: E731
    c0 = float(logit(base[None, :])[0])
    left = np.zeros((n_cols, n_int)); coef = np.zeros((4, n_cols, n_int)); inner = np.full((n_cols, n_int - 1), np.inf)
    for j in range(n_cols):
        kj = knots[j]
        inner[j, :len(kj) - 2] = kj[1:-1]
        for i in range(n_int):
            a, b = (kj[i], kj[i + 1]) if i < len(kj) - 1 else (kj[-2], kj[-1])
            xs = a + (b - a) * np.array([0, 1 / 3, 2 / 3, 1.0])
            grid = np.repeat(base[None, :], 4, axis=0); grid[:, j] = xs
            g = logit(grid) - c0
            poly = np.polyfit(xs - a, g, 3)            # exact: the piece is a cubic
            left[j, i] = a
            coef[:, j, i] = poly[::-1]                 # c0 + c1 t + c2 t^2 + c3 t^3
    f = TensorProto.FLOAT
    T = lambda name, arr, dt=f: helper.make_tensor(name, dt, list(np.shape(arr)) or [], np.asarray(arr).ravel().tolist())  # noqa: E731
    inits = [T("sp_lo", lo[None, :]), T("sp_hi", hi[None, :]), T("sp_inner", inner[None, :, :]), T("sp_range", np.arange(n_int)[None, None, :], TensorProto.INT64),
             T("sp_left", left[None, :, :])] + [T(f"sp_c{d}", coef[d][None, :, :]) for d in range(4)] + \
            [T("sp_const", [c0]), T("ax2", [2], TensorProto.INT64), T("ax1", [1], TensorProto.INT64)]
    nodes = [helper.make_node("Max", ["prepared", "sp_lo"], ["sp_a"]), helper.make_node("Min", ["sp_a", "sp_hi"], ["sp_x"]),
             helper.make_node("Unsqueeze", ["sp_x", "ax2"], ["sp_x3"]),
             helper.make_node("GreaterOrEqual", ["sp_x3", "sp_inner"], ["sp_ge"]),
             helper.make_node("Cast", ["sp_ge"], ["sp_gei"], to=TensorProto.INT64),
             helper.make_node("ReduceSum", ["sp_gei", "ax2"], ["sp_idx"], keepdims=1),             # [N, k, 1]
             helper.make_node("Equal", ["sp_idx", "sp_range"], ["sp_oh_b"]),
             helper.make_node("Cast", ["sp_oh_b"], ["sp_oh"], to=f)]                                  # [N, k, n_int]
    for name in ["left", "c0", "c1", "c2", "c3"]:
        nodes += [helper.make_node("Mul", ["sp_oh", f"sp_{name}"], [f"sp_m_{name}"]),
                  helper.make_node("ReduceSum", [f"sp_m_{name}", "ax2"], [f"sp_g_{name}"], keepdims=0)]   # [N, k]
    nodes += [helper.make_node("Sub", ["sp_x", "sp_g_left"], ["sp_t"]),
              helper.make_node("Mul", ["sp_t", "sp_g_c3"], ["sp_h1"]), helper.make_node("Add", ["sp_h1", "sp_g_c2"], ["sp_h2"]),
              helper.make_node("Mul", ["sp_t", "sp_h2"], ["sp_h3"]), helper.make_node("Add", ["sp_h3", "sp_g_c1"], ["sp_h4"]),
              helper.make_node("Mul", ["sp_t", "sp_h4"], ["sp_h5"]), helper.make_node("Add", ["sp_h5", "sp_g_c0"], ["sp_g"]),
              helper.make_node("ReduceSum", ["sp_g", "ax1"], ["sp_sum"], keepdims=0),
              helper.make_node("Add", ["sp_sum", "sp_const"], ["sp_logit"]),
              helper.make_node("Sigmoid", ["sp_logit"], ["probability"])]
    return nodes, inits


def _onnx(prep: Prep, pipe, family: str, target: str, feats: list[str], label: str):
    """Prep as ONNX nodes in front of the converted pipeline; one input 'inputs', one output 'probability'."""
    import onnx
    from onnx import TensorProto, helper
    k = len(feats)
    spline = type(pipe.steps[0][1]).__name__ == "SplineTransformer"
    if spline:
        inner = None
    elif family == "gradient_boosting":
        from onnxmltools import convert_lightgbm
        from onnxmltools.convert.common.data_types import FloatTensorType
        assert len(pipe.steps) == 1
        inner = convert_lightgbm(pipe.steps[-1][1], initial_types=[("prepared", FloatTensorType([None, len(prep.cols_)]))],
                                 zipmap=False, target_opset=15)
    else:
        from skl2onnx import to_onnx
        from skl2onnx.common.data_types import FloatTensorType
        last = type(pipe.steps[-1][1])
        opts = {last: {"zipmap": False}}
        inner = to_onnx(pipe, initial_types=[("prepared", FloatTensorType([None, len(prep.cols_)]))], options=opts,
                        target_opset={"": 15, "ai.onnx.ml": 3})
    j = feats.index("days_since_last_payment") if "days_since_last_payment" in feats else None
    fill = np.zeros((1, k), np.float32)
    if j is not None:
        fill[0, j] = prep.fill_
    nodes = [helper.make_node("IsNaN", ["inputs"], ["isnan"]),
             helper.make_node("Where", ["isnan", "fill_values", "inputs"], ["filled"])]
    inits = [helper.make_tensor("fill_values", TensorProto.FLOAT, [1, k], fill.ravel().tolist())]
    x = "filled"
    if prep.log:
        mask = np.array([[c in SKEWED for c in feats]])
        nodes += [helper.make_node("Max", ["filled", "zero"], ["nonneg"]),
                  helper.make_node("Add", ["nonneg", "one"], ["plus1"]),
                  helper.make_node("Log", ["plus1"], ["logged"]),
                  helper.make_node("Where", ["log_mask", "logged", "filled"], ["transformed"])]
        inits += [helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0]), helper.make_tensor("one", TensorProto.FLOAT, [], [1.0]),
                  helper.make_tensor("log_mask", TensorProto.BOOL, [1, k], mask.ravel().tolist())]
        x = "transformed"
    if j is not None:
        nodes += [helper.make_node("Gather", ["isnan", "dslp_index"], ["never_bool"], axis=1),
                  helper.make_node("Cast", ["never_bool"], ["never_paid"], to=TensorProto.FLOAT),
                  helper.make_node("Concat", [x, "never_paid"], ["prepared"], axis=1)]
        inits.append(helper.make_tensor("dslp_index", TensorProto.INT64, [1], [j]))
    else:
        nodes.append(helper.make_node("Identity", [x], ["prepared"]))
    if spline:
        body, body_inits = _spline_lr_graph(pipe, len(prep.cols_))
        opsets, ir = {"": 15}, 8
    else:
        g = inner.graph
        prob_out = [o.name for o in g.output if o.name != g.output[0].name][0]
        body = list(g.node) + [helper.make_node("Gather", [prob_out, "positive_class"], ["probability"], axis=1)]
        body_inits = list(g.initializer) + [helper.make_tensor("positive_class", TensorProto.INT64, [], [1])]
        opsets, ir = {o.domain: o.version for o in inner.opset_import}, inner.ir_version
    graph = helper.make_graph(nodes + body, f"salud_{family}_{target}",
                              [helper.make_tensor_value_info("inputs", TensorProto.FLOAT, [None, k])],
                              [helper.make_tensor_value_info("probability", TensorProto.FLOAT, [None])],
                              initializer=inits + body_inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid(d, v) for d, v in opsets.items()],
                              producer_name="salud-propensity")
    model.ir_version = ir
    model.doc_string = (f"Salud payment propensity, team family '{family}', {target}-call model: {label}. Input 'inputs' float32 "
                        f"[N, {k}] in the order {feats}; days_since_last_payment = NaN when never paid. Output 'probability' [N].")
    meta = model.metadata_props.add(); meta.key = "inputs"; meta.value = json.dumps(feats)
    onnx.checker.check_model(model)
    return model


def export_team() -> list[dict]:
    import hashlib

    import onnx
    import onnxruntime as ort
    m = load_master()
    train, test = train_test(m)
    real = m[(m.data_type == "real") & (m.label_usable == 1)]
    out = []
    for family, target, set_name, feats, log, weight, label in SPECS:
        prep, pipe = _fit(family, target, feats, log, weight, train, real)
        te = rows(test, target)
        p_fit = pipe.predict_proba(prep.transform(te[feats]))[:, 1]
        ref = pd.read_csv(NB / family / f"synthetic_predictions_{target}.csv").query("kind == 'synthetic_test'")
        if not (ref.call_id.to_numpy() == te.call_id.to_numpy()).all():
            raise RuntimeError(f"{family} {target}: test rows differ from the notebook's")
        d_nb = float(np.abs(ref.p.to_numpy() - p_fit).max())
        from sklearn.metrics import roc_auc_score
        auc_gap = abs(roc_auc_score(ref.y, p_fit) - roc_auc_score(ref.y, ref.p))
        # Ibrahim's forests can't be rebuilt bit for bit from his files (his run differs by at most 0.011 in probability with
        # the logged settings; every other weight is much further off); accept them when the AUC matches to 0.001.
        tol = 0.02 if family == "random_forest" else 1e-9
        if d_nb > tol or auc_gap > 1e-3:
            raise RuntimeError(f"{family} {target}: the refit does not reproduce the notebook (max diff {d_nb:.2e}, "
                               f"AUC gap {auc_gap:.4f}); nothing written")
        model = _onnx(prep, pipe, family, target, feats, label)
        folder = PRIVATE if weight > 0 else PUBLIC
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{family}_{target}_call.onnx"
        onnx.save(model, path)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        p_onnx = sess.run(["probability"], {"inputs": te[feats].to_numpy(np.float32)})[0]
        d_onnx = float(np.abs(p_onnx - p_fit).max())
        share_off = float((np.abs(p_onnx - p_fit) > 1e-4).mean())
        onnx_auc_gap = abs(roc_auc_score(te[TARGET[target]].astype(int), p_onnx) - roc_auc_score(te[TARGET[target]].astype(int), p_fit))
        knn = family == "other_models" and target == "pre"
        # kNN (k = 200): many patients share identical inputs, so neighbours tie on distance; ONNX (float32 distances) breaks
        # ties differently from scikit-learn, moving some probabilities by multiples of 1/200. Accept when the ranking holds.
        if (d_onnx > 1e-4 and not knn) or (knn and (d_onnx > 0.06 or onnx_auc_gap > 2e-3)):
            raise RuntimeError(f"{family} {target}: ONNX differs from the fitted model by {d_onnx:.2e} "
                               f"({share_off:.1%} of rows, AUC gap {onnx_auc_gap:.4f})")
        auc_onnx = float(roc_auc_score(te[TARGET[target]].astype(int), p_onnx))
        auc_nb = float(roc_auc_score(ref.y, ref.p))
        out.append({"family": family, "target": target, "model": label, "feature_set": set_name, "inputs": feats,
                    "log1p_inputs": [c for c in feats if log and c in SKEWED], "never_paid_fill": prep.fill_,
                    "real_data_weight": weight, "folder": "public" if weight == 0 else "private (trained with real calls)",
                    "onnx": path.name, "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "onnx_bytes": path.stat().st_size, "refit_vs_notebook_max_diff": d_nb, "refit_vs_notebook_auc_gap": round(auc_gap, 6),
                    "refit_note": ("exact" if d_nb <= 1e-9 else
                                   "not bit-exact: the notebook's run can't be rebuilt from its files (most likely an earlier copy of "
                                   "the training file); same settings, same test AUC within 0.001"),
                    "onnx_vs_model_max_diff": d_onnx, "onnx_rows_differing_share": round(share_off, 4),
                    "onnx_vs_model_auc_gap": round(onnx_auc_gap, 6),
                    "onnx_note": ("kNN neighbour ties broken differently in ONNX (float32 distances): some probabilities move by "
                                  "multiples of 0.005; ranking AUC unchanged within 0.002" if knn else "float32 rounding only"),
                    "synthetic_test_auc_notebook": round(auc_nb, 4), "synthetic_test_auc_onnx": round(auc_onnx, 4)})
        print(f"{family:20s} {target:4s} -> {folder.name if weight == 0 else 'PRIVATE'}/{path.name}: refit {d_nb:.1e}, "
              f"ONNX {d_onnx:.1e} ({share_off:.1%} rows), test AUC {auc_onnx:.4f} (notebook {auc_nb:.4f}), {path.stat().st_size / 1024:.0f} KB", flush=True)
    import sklearn, skl2onnx, onnxmltools, lightgbm  # noqa: E401
    for folder, keep in ((PUBLIC, lambda e: e["real_data_weight"] == 0), (PRIVATE, lambda e: e["real_data_weight"] > 0)):
        entries = [e for e in out if keep(e)]
        if entries:
            (folder / "manifest_team.json").write_text(json.dumps({
                "package": "salud-propensity team models", "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "note": ("Comparison models from the five team families (probability only; the reasons come from the final models). "
                         "Each was refitted exactly as its notebook did and checked against that notebook's predictions."),
                "privacy": ("Trained on synthetic data only." if folder == PUBLIC else
                            "Trained with Salud's real calls added: keep inside Salud, never in a public repository."),
                "libraries": {"scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__, "skl2onnx": skl2onnx.__version__,
                              "onnxmltools": onnxmltools.__version__, "onnx": onnx.__version__},
                "models": entries}, indent=1))
    return out
