FINAL_EPOCH = 50

TRAINING = {
    "validation_fraction": 0.15,
    "epochs": FINAL_EPOCH,
    "batch_size": 32,
    "learning_rate": 0.001,
    "weight_decay": 0.002,
    "momentum": 0.9,
    "nesterov": True,
    "step_size": 20,
    "gamma": 0.1,
    "clip_norm": 5,
    "shift_seed": 20261125,
    "threshold": 0.5,
}

COHORTS = {
    "child": {"seed": 58, "template_seed": 2026},
    "adult": {"seed": 42, "template_seed": 42},
}


def configuration(cohort):
    return {"cohort": cohort, **TRAINING, **COHORTS[cohort]}
