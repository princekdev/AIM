import production_model, quality_model
for name, module in [("Linear Regression", production_model), ("Decision Tree", quality_model)]:
    print(name, {k: round(float(v), 3) for k, v in module.train()["metrics"].items()})
