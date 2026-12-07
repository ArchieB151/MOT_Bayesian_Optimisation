import numpy as np
import torch
from botorch.acquisition.logei import (
    qLogNoisyExpectedImprovement,
)
from botorch.sampling.normal import (
    SobolQMCNormalSampler,
)

from mot_bayesian_optimisation.gaussian_process import (
    fit_gaussian_process,
)
from mot_bayesian_optimisation.parameters import (
    N_PARAMETERS,
)
from mot_bayesian_optimisation.sobol import (
    generate_sobol_parameters,
)


def propose_next_candidate(
    X: np.ndarray,
    Y: np.ndarray,
    Y_variance: np.ndarray,
    acquisition_sobol_power: int,
    acquisition_sobol_seed: int,
) -> np.ndarray:
    model = fit_gaussian_process(
            X=X,
            Y=Y,
            Y_variance=Y_variance,
        )
    train_X = torch.as_tensor(
            X,
            dtype=torch.double,
        )

        # Generate a separate Sobol pool for acquisition search.
    acquisition_sobol_parameters = generate_sobol_parameters(
        power=acquisition_sobol_power,
        seed=acquisition_sobol_seed,
    )


    acquisition_pool = torch.as_tensor(
        acquisition_sobol_parameters,
        dtype=torch.double,
    )

    # qLogNEI expects:
    # batch size x q candidates x dimensions.
    # Here q = 1.
    acquisition_input = acquisition_pool.unsqueeze(-2)

    print(
        "Acquisition pool shape:",
        acquisition_pool.shape,
    )
    print(
        "Acquisition input shape:",
        acquisition_input.shape,
    )

    # Construct noisy expected improvement.
    sampler = SobolQMCNormalSampler(
        sample_shape=torch.Size([256]),
    )

    acquisition_function = qLogNoisyExpectedImprovement(
        model=model,
        X_baseline=train_X,
        sampler=sampler,
        prune_baseline=True,
    )

    # Evaluate every computational candidate.
    with torch.no_grad():
        acquisition_values = acquisition_function(acquisition_input)

    assert acquisition_values.shape == (2**acquisition_sobol_power,)
    assert torch.all(torch.isfinite(acquisition_values))

    # Select the point with the largest acquisition value.
    best_acquisition_index = int(torch.argmax(acquisition_values).item())

    next_candidate_tensor = acquisition_pool[best_acquisition_index]

    next_candidate = (
        next_candidate_tensor.detach().cpu().numpy().astype(np.float64, copy=True)
    )
    assert next_candidate.shape == (N_PARAMETERS,)
    assert np.all(next_candidate >= 0.0)
    assert np.all(next_candidate <= 1.0)
    best_acquisition_value = float(acquisition_values[best_acquisition_index].item())
    
    # Query the GP at the selected candidate.
    next_candidate_query = next_candidate_tensor.unsqueeze(0)

    with torch.no_grad():
        next_posterior = model.posterior(next_candidate_query)

        predicted_mean = float(next_posterior.mean[0, 0].item())
        predicted_standard_deviation = float(
            next_posterior.variance[
                0,
                0,
            ]
            .sqrt()
            .item()
        )

    print("\nSelected acquisition index:", best_acquisition_index)
    print("Next candidate:")
    print(next_candidate)
    print(
        "Log acquisition value:",
        f"{best_acquisition_value:.4f}",
    )
    print(
        "Predicted log improvement:",
        f"{predicted_mean:.4f}",
    )
    print(
        "Predicted standard deviation:",
        f"{predicted_standard_deviation:.4f}",
    )
    
    return next_candidate