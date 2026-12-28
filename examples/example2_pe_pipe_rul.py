"""Paper summary checks and an independent recalibration on simulated inputs."""

from jsd_consistency import consistency_front, evaluate_models, rank_models, validate
from jsd_consistency.cases.pe_pipe import (
    FAMILIES,
    PRIORS,
    fit_bayes,
    fit_ls,
    operating_conditions,
    published_evidence,
    synthetic_data,
)


def main():
    for dataset in (1, 2):
        for oc in ("OC1", "OC2"):
            rows = published_evidence(dataset, oc)
            print(
                f"Reported shortlist {dataset}, {oc} — consistency front {consistency_front(rows)}"
            )
    data = synthetic_data()
    print(data.source)
    models = {}
    for family in FAMILIES:
        models[family + " LS"] = fit_ls(family, data.x_train, data.y_train)
        bi = fit_bayes(family, data.x_train, data.y_train)
        print(f"{family} posterior move rate {bi.acceptance_rate:.1%}")
        models[family + " BI"] = bi
    costs = {name: len(PRIORS[model.family]) for name, model in models.items()}
    for label, model in models.items():
        v = validate(model, data.x_valid, data.y_valid)
        print(label, round(v.reliability, 3), v.criteria(costs[label]))
    for oc in ("OC1", "OC2"):
        ref, xs = operating_conditions(oc, n=64)
        evidence = evaluate_models(
            models,
            costs=costs,
            validation_inputs=data.x_valid,
            observations=data.y_valid,
            reference_input=ref,
            input_samples=xs,
        )
        print(f"\n{oc} simulated data, equal weights")
        print(rank_models(evidence, complexity_scale=3).summary())


if __name__ == "__main__":
    main()
