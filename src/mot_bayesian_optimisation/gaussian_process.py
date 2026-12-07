import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood


def fit_gaussian_process(X, Y, Y_variance) -> SingleTaskGP:
    train_X = torch.as_tensor(
        X,
        dtype=torch.double,
    )
    train_Y = torch.as_tensor(
        Y,
        dtype=torch.double,
    )
    train_Yvar = torch.as_tensor(
        Y_variance,
        dtype=torch.double,
    ).clamp_min(1e-8)

    model = SingleTaskGP(
        train_X=train_X,
        train_Y=train_Y,
        train_Yvar=train_Yvar,
        outcome_transform=Standardize(m=1),
    )

    mll = ExactMarginalLogLikelihood(
        model.likelihood,
        model,
    )

    fit_gpytorch_mll(mll)

    model.eval()
    model.likelihood.eval()

    return model
