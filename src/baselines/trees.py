def tree(name, seed):
    params = dict(n_estimators=80, max_depth=6, random_state=seed, n_jobs=2)
    if name == "XGBoost":
        from xgboost import XGBClassifier

        return XGBClassifier(**params, tree_method="hist")
    if name == "LightGBM":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(**params, verbosity=-1)
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=80, max_depth=6, early_stopping=False, random_state=seed
    )
