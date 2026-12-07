import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mot_bayesian_optimisation.acquisition import (
    propose_next_candidate,
)
from mot_bayesian_optimisation.dataset import (
    build_training_arrays,
)
from mot_bayesian_optimisation.experiment import (
    EvaluationResult,
    InterleavedExperiment,
)
from mot_bayesian_optimisation.gaussian_process import (
    fit_gaussian_process,
)
from mot_bayesian_optimisation.parameters import (
    N_PARAMETERS,
    PARAMETER_NAMES,
    ParameterVector,
)
from mot_bayesian_optimisation.simulation import MOTSimulator
from mot_bayesian_optimisation.sobol import (
    generate_sobol_parameters,
)

# --------------------------------------------------
# Run configuration
# --------------------------------------------------

INITIAL_SOBOL_POWER = 5
INITIAL_SOBOL_SEED = 42

NUMBER_OF_BO_ITERATIONS = 60
ACQUISITION_SOBOL_POWER = 12
ACQUISITION_SEED_BASE = 10_000

CANDIDATE_REPEATS = 3
REFERENCE_VALUE = 0.5
SIMULATOR_SEED = 11
TORCH_SEED = 12_345

VALIDATION_SOBOL_POWER = 15
VALIDATION_SOBOL_SEED = 9999

NUMBER_OF_VERIFICATION_CANDIDATES = 3
VERIFICATION_REPEATS = 20
MINIMUM_CANDIDATE_DISTANCE = 0.15

OUTPUT_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "outputs"
)


@dataclass(frozen=True)
class RecordedEvaluation:
    phase: str
    iteration: int
    shots_after_evaluation: int
    result: EvaluationResult


def record_evaluation(
    records: list[RecordedEvaluation],
    phase: str,
    iteration: int,
    simulator: MOTSimulator,
    result: EvaluationResult,
) -> None:
    records.append(
        RecordedEvaluation(
            phase=phase,
            iteration=iteration,
            shots_after_evaluation=simulator.shot_index,
            result=result,
        )
    )


def validate_training_arrays(
    X: np.ndarray,
    Y: np.ndarray,
    Y_variance: np.ndarray,
) -> None:
    number_of_observations = X.shape[0]

    if X.shape != (number_of_observations, N_PARAMETERS):
        raise ValueError(f"Unexpected X shape: {X.shape}")
    if Y.shape != (number_of_observations, 1):
        raise ValueError(f"Unexpected Y shape: {Y.shape}")
    if Y_variance.shape != (number_of_observations, 1):
        raise ValueError(
            f"Unexpected Y variance shape: {Y_variance.shape}"
        )

    if not np.all(np.isfinite(X)):
        raise ValueError("X contains non-finite values")
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y contains non-finite values")
    if not np.all(np.isfinite(Y_variance)):
        raise ValueError("Y variance contains non-finite values")
    if np.any(Y_variance < 0.0):
        raise ValueError("Y variance must be non-negative")
    if np.any(X < 0.0) or np.any(X > 1.0):
        raise ValueError("Normalized parameters must lie in [0, 1]")


def select_final_candidates(
    results: list[EvaluationResult],
) -> tuple[list[ParameterVector], float, float]:
    """Choose separated finalists using the final GP and measurements."""
    X, Y, Y_variance = build_training_arrays(results)
    validate_training_arrays(X, Y, Y_variance)

    model = fit_gaussian_process(
        X=X,
        Y=Y,
        Y_variance=Y_variance,
    )

    validation_parameters = generate_sobol_parameters(
        power=VALIDATION_SOBOL_POWER,
        seed=VALIDATION_SOBOL_SEED,
    )
    validation_pool = torch.as_tensor(
        validation_parameters,
        dtype=torch.double,
    )

    with torch.no_grad():
        posterior = model.posterior(
            validation_pool.unsqueeze(-2)
        )
        posterior_means = posterior.mean.reshape(-1)
        posterior_standard_deviations = (
            posterior.variance.sqrt().reshape(-1)
        )

    ranked_indices = torch.argsort(
        posterior_means,
        descending=True,
    )
    best_posterior_index = int(ranked_indices[0].item())

    posterior_recommendation = (
        validation_pool[best_posterior_index]
        .cpu()
        .numpy()
        .astype(np.float64, copy=True)
    )
    posterior_mean = float(
        posterior_means[best_posterior_index].item()
    )
    posterior_standard_deviation = float(
        posterior_standard_deviations[
            best_posterior_index
        ].item()
    )

    best_observed_index = int(np.argmax(Y[:, 0]))
    best_observed_candidate = results[
        best_observed_index
    ].candidate_parameters.copy()

    finalists: list[ParameterVector] = [
        posterior_recommendation
    ]

    if (
        np.linalg.norm(
            best_observed_candidate
            - posterior_recommendation
        )
        >= MINIMUM_CANDIDATE_DISTANCE
    ):
        finalists.append(best_observed_candidate)

    for index_tensor in ranked_indices[1:]:
        index = int(index_tensor.item())
        candidate = (
            validation_pool[index]
            .cpu()
            .numpy()
            .astype(np.float64, copy=True)
        )

        sufficiently_separated = all(
            np.linalg.norm(candidate - selected)
            >= MINIMUM_CANDIDATE_DISTANCE
            for selected in finalists
        )

        if sufficiently_separated:
            finalists.append(candidate)

        if len(finalists) == NUMBER_OF_VERIFICATION_CANDIDATES:
            break

    if len(finalists) != NUMBER_OF_VERIFICATION_CANDIDATES:
        raise RuntimeError(
            "Could not find enough separated verification candidates"
        )

    return (
        finalists,
        posterior_mean,
        posterior_standard_deviation,
    )


def verify_finalists(
    experiment: InterleavedExperiment,
    simulator: MOTSimulator,
    finalists: list[ParameterVector],
    records: list[RecordedEvaluation],
) -> tuple[ParameterVector, EvaluationResult]:
    """Remeasure every finalist and return the best verified setting."""
    verified: list[
        tuple[ParameterVector, EvaluationResult]
    ] = []

    print("\nHigh-statistics final verification")

    for index, candidate in enumerate(finalists, start=1):
        result = experiment.evaluate(
            candidate_parameters=candidate,
            repeats=VERIFICATION_REPEATS,
        )
        record_evaluation(
            records=records,
            phase="verification",
            iteration=index,
            simulator=simulator,
            result=result,
        )
        verified.append((candidate, result))

        print(
            f"  Finalist {index}: "
            f"log improvement={result.log_improvement:+.4f}, "
            f"standard error={result.objective_standard_error:.4f}"
        )

    best_candidate, best_result = max(
        verified,
        key=lambda item: item[1].log_improvement,
    )

    return best_candidate.copy(), best_result


def save_evaluations(
    records: list[RecordedEvaluation],
) -> Path:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIRECTORY / "final_bo_run.csv"

    fieldnames = [
        "phase",
        "iteration",
        "shots_after_evaluation",
        *PARAMETER_NAMES,
        "candidate_mean",
        "reference_mean",
        "log_improvement",
        "objective_standard_error",
    ]

    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for record in records:
            result = record.result
            row: dict[str, str | int | float] = {
                "phase": record.phase,
                "iteration": record.iteration,
                "shots_after_evaluation": (
                    record.shots_after_evaluation
                ),
                "candidate_mean": result.candidate_mean,
                "reference_mean": result.reference_mean,
                "log_improvement": result.log_improvement,
                "objective_standard_error": (
                    result.objective_standard_error
                ),
            }

            row.update(
                {
                    name: float(value)
                    for name, value in zip(
                        PARAMETER_NAMES,
                        result.candidate_parameters,
                        strict=True,
                    )
                }
            )
            writer.writerow(row)

    return output_path


def print_parameters(
    title: str,
    parameters: ParameterVector,
) -> None:
    print(f"\n{title}")
    for name, value in zip(
        PARAMETER_NAMES,
        parameters,
        strict=True,
    ):
        print(f"  {name}: {value:.6f}")


def run_bayesian_optimisation() -> ParameterVector:
    """Run one complete simulated BO experiment."""
    torch.manual_seed(TORCH_SEED)

    simulator = MOTSimulator(seed=SIMULATOR_SEED)
    reference_parameters: ParameterVector = np.full(
        N_PARAMETERS,
        REFERENCE_VALUE,
        dtype=np.float64,
    )
    experiment = InterleavedExperiment(
        simulator=simulator,
        reference_parameters=reference_parameters,
    )

    records: list[RecordedEvaluation] = []
    results: list[EvaluationResult] = []

    reference_result = experiment.evaluate(
        candidate_parameters=reference_parameters,
        repeats=CANDIDATE_REPEATS,
    )
    results.append(reference_result)
    record_evaluation(
        records=records,
        phase="reference_candidate",
        iteration=0,
        simulator=simulator,
        result=reference_result,
    )

    initial_candidates = generate_sobol_parameters(
        power=INITIAL_SOBOL_POWER,
        seed=INITIAL_SOBOL_SEED,
    )

    print(
        f"Measuring {len(initial_candidates)} initial Sobol candidates"
    )

    for index, candidate in enumerate(
        initial_candidates,
        start=1,
    ):
        result = experiment.evaluate(
            candidate_parameters=candidate,
            repeats=CANDIDATE_REPEATS,
        )
        results.append(result)
        record_evaluation(
            records=records,
            phase="initial_sobol",
            iteration=index,
            simulator=simulator,
            result=result,
        )

    X, Y, Y_variance = build_training_arrays(results)
    validate_training_arrays(X, Y, Y_variance)

    print(
        f"Initial design complete: {len(results)} observations, "
        f"{simulator.shot_index} shots"
    )

    for iteration in range(1, NUMBER_OF_BO_ITERATIONS + 1):
        next_candidate = propose_next_candidate(
            X=X,
            Y=Y,
            Y_variance=Y_variance,
            acquisition_sobol_power=ACQUISITION_SOBOL_POWER,
            acquisition_sobol_seed=(
                ACQUISITION_SEED_BASE + iteration - 1
            ),
        )
        next_result = experiment.evaluate(
            candidate_parameters=next_candidate,
            repeats=CANDIDATE_REPEATS,
        )
        results.append(next_result)
        record_evaluation(
            records=records,
            phase="bayesian_optimisation",
            iteration=iteration,
            simulator=simulator,
            result=next_result,
        )

        X, Y, Y_variance = build_training_arrays(results)
        validate_training_arrays(X, Y, Y_variance)

        print(
            f"BO {iteration:02d}/{NUMBER_OF_BO_ITERATIONS}: "
            f"measured={next_result.log_improvement:+.4f}, "
            f"SE={next_result.objective_standard_error:.4f}, "
            f"best={float(np.max(Y[:, 0])):+.4f}, "
            f"shots={simulator.shot_index}"
        )

    search_shots = simulator.shot_index
    (
        finalists,
        posterior_mean,
        posterior_standard_deviation,
    ) = select_final_candidates(results)

    print(
        "\nFinal GP recommendation: "
        f"predicted log improvement={posterior_mean:+.4f}, "
        f"uncertainty={posterior_standard_deviation:.4f}"
    )

    verified_candidate, verified_result = verify_finalists(
        experiment=experiment,
        simulator=simulator,
        finalists=finalists,
        records=records,
    )

    output_path = save_evaluations(records)

    print("\nBayesian optimisation complete")
    print("Search observations:", len(results))
    print("Search shots:", search_shots)
    print(
        "Verification shots:",
        simulator.shot_index - search_shots,
    )
    print("Total shots:", simulator.shot_index)
    print(
        "Verified log improvement:",
        f"{verified_result.log_improvement:+.4f}",
    )
    print(
        "Verified signal ratio:",
        f"{np.exp(verified_result.log_improvement):.3f}",
    )
    print(
        "Verified standard error:",
        f"{verified_result.objective_standard_error:.4f}",
    )
    print_parameters(
        "Final verified normalized parameters",
        verified_candidate,
    )
    print("\nSaved measurements to:", output_path)

    return verified_candidate


def main() -> None:
    run_bayesian_optimisation()


if __name__ == "__main__":
    main()
