"""Clustered binary reports with rare events and controllable provider errors."""

from numbers import Integral, Real

import numpy as np
from scipy.special import expit, roots_hermitenorm

from fusionbench.scenarios.base import Scenario

_SCENE_SD, _ROW_SD = 0.9, 0.8
_SIGNAL_VAR = _SCENE_SD**2 + _ROW_SD**2
_EVENT_SLOPE = 1.8


def _event_probability(mean, variance):
    """Average the event sigmoid over a univariate normal posterior."""
    if variance == 0:
        return expit(_EVENT_SLOPE * mean)

    # Refine each row independently, bounding temporary storage for large banks.
    result = np.empty_like(mean)
    remaining = np.arange(len(mean))
    for order in (16, 32, 64, 128, 256):
        nodes, weights = roots_hermitenorm(order)
        offsets = np.sqrt(variance) * nodes
        weights /= np.sqrt(2 * np.pi)
        previous = result[remaining] if order > 16 else None
        for start in range(0, len(remaining), 4096):
            ids = remaining[start : start + 4096]
            grid = mean[ids, None] + offsets
            result[ids] = np.einsum("ij,j->i", expit(_EVENT_SLOPE * grid), weights)
        if previous is not None:
            remaining = remaining[np.abs(result[remaining] - previous) > 1e-12]
            if not len(remaining):
                return result
    raise FloatingPointError("Gaussian quadrature did not converge")


def _condition(logits, slope, noise_cov, prior_mean):
    """Condition S on L = slope*S + noise. Return P(Y=1|L) and log p(L)
    up to the normalizing constant common to both specialist regimes.
    """
    cov = noise_cov + _SIGNAL_VAR * np.outer(slope, slope)
    if np.linalg.cond(cov) > 1e12:
        raise FloatingPointError("Ill-conditioned report covariance")
    factor = np.linalg.cholesky(cov)
    whitened = np.linalg.solve(factor, (logits - prior_mean * slope).T)
    log_density = -np.log(np.diag(factor)).sum() - 0.5 * np.einsum(
        "ij,ij->j", whitened, whitened
    )
    exact = np.flatnonzero(np.diag(noise_cov) == 0)
    if exact.size:
        # A fully active specialist reports the true event logit.
        return expit(logits[:, exact[0]]), log_density
    loading = np.linalg.solve(factor, _SIGNAL_VAR * slope)
    mean = prior_mean + np.einsum("i,ij->j", loading, whitened)
    variance = _SIGNAL_VAR - loading @ loading
    if variance < -1e-12:
        raise FloatingPointError("Invalid posterior variance")
    return _event_probability(mean, max(0.0, variance)), log_density


class GroupedRareEvent(Scenario):
    """Generate independent scenes, each containing one or more dependent reports.

    A shared scene signal and private row signal determine a latent event probability.
    Providers observe noisy logits. Their noise can persist across a scene and be
    common across providers. One provider can approach the latent probability in a
    subset of scenes. The prediction tensor contains only the eight provider reports.
    """

    n_classes = 2
    primary_metric = "brier"
    evaluation_group_fields = ("scene_id", "specialist_region")
    oracle_description = (
        "Pointwise posterior given the reports under the known generator law. "
        "Gaussian conditioning and Gauss-Hermite integration marginalize the "
        "signal and specialist activity. Unavailable for saturated reports or "
        "numerically unstable settings."
    )
    scenario_id = "grouped_rare_event"
    n_providers = 8
    specialist_index = 3

    def __init__(
        self,
        scene_size=8,
        event_offset=2.0,
        heterogeneity=0.5,
        common_error_share=0.35,
        specialist_strength=0.75,
        specialist_rate=0.2,
        scene_error_share=0.85,
        bloc_size=8,
        name=None,
        *,
        provider_order_seed=None,
        provider_signal_slope=1.3,
    ):
        if (
            isinstance(scene_size, (bool, np.bool_))
            or not isinstance(scene_size, Integral)
            or scene_size < 1
        ):
            raise ValueError("scene_size must be a positive integer")
        if (
            isinstance(event_offset, (bool, np.bool_))
            or not isinstance(event_offset, Real)
            or not np.isfinite(event_offset)
        ):
            raise ValueError("event_offset must be a finite real number")
        if (
            isinstance(bloc_size, (bool, np.bool_))
            or not isinstance(bloc_size, Integral)
            or not 0 <= bloc_size <= self.n_providers
        ):
            raise ValueError("bloc_size must be an integer from zero through eight")
        if (
            isinstance(provider_signal_slope, (bool, np.bool_))
            or not isinstance(provider_signal_slope, Real)
            or not np.isfinite(provider_signal_slope)
            or provider_signal_slope <= 0
        ):
            raise ValueError("provider_signal_slope must be positive and finite")
        self.provider_signal_slope = float(provider_signal_slope)
        if provider_order_seed is None:
            self._provider_order = tuple(range(self.n_providers))
        else:
            if (
                isinstance(provider_order_seed, (bool, np.bool_))
                or not isinstance(provider_order_seed, Integral)
                or provider_order_seed < 0
            ):
                raise ValueError(
                    "provider_order_seed must be None or a nonnegative integer"
                )
            order_rng = np.random.default_rng(int(provider_order_seed))
            self._provider_order = tuple(
                int(role) for role in order_rng.permutation(self.n_providers)
            )
        shares = {
            "heterogeneity": heterogeneity,
            "common_error_share": common_error_share,
            "specialist_strength": specialist_strength,
            "specialist_rate": specialist_rate,
            "scene_error_share": scene_error_share,
        }
        for key, value in shares.items():
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{key} must be in [0, 1]")
        super().__init__(
            name=name or self.scenario_id,
            bloc_size=int(bloc_size),
            scene_size=int(scene_size),
            event_offset=float(event_offset),
            **{k: float(v) for k, v in shares.items()},
        )

        if self.provider_signal_slope != 1.3:
            self.knobs["provider_signal_slope"] = self.provider_signal_slope
        if provider_order_seed is not None:
            self.knobs["provider_order_seed"] = int(provider_order_seed)

    @property
    def provider_order(self) -> tuple[int, ...]:
        """Latent provider index at each anonymous output column, shared across splits."""
        return self._provider_order

    def model_ids(self):
        return [f"provider_{i}" for i in range(self.n_providers)]

    def _noise_sd(self):
        relative_sd = np.exp(
            self.knobs["heterogeneity"] * np.linspace(-1.0, 1.0, self.n_providers)
        )
        relative_sd /= np.sqrt(np.mean(relative_sd**2))
        # Match the marginal residual variance of the earlier scene-pool control.
        sigma = np.sqrt(0.5**2 + 0.5**2 + 0.85**2 + 0.5**2)
        return sigma * relative_sd

    def sample(self, n, rng):
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 1:
            raise ValueError("n must be a positive integer")
        k = self.knobs
        scene_id = np.arange(n) // k["scene_size"]
        n_scenes = int(scene_id[-1]) + 1
        signal = (
            _SCENE_SD * rng.standard_normal(n_scenes)[scene_id]
            + _ROW_SD * rng.standard_normal(n)
            - k["event_offset"]
        )
        true_logit = _EVENT_SLOPE * signal
        posterior = expit(true_logit)
        labels = (rng.random(n) < posterior).astype(np.int64)
        region = (rng.random(n_scenes) < k["specialist_rate"])[scene_id]

        # Unit-variance components. Draw all components even when a switch is zero
        # so fixed-seed interventions share the same signals and noise realizations.
        def residual(columns):
            across_scene = rng.standard_normal((n_scenes, columns))[scene_id]
            within_scene = rng.standard_normal((n, columns))
            share = k["scene_error_share"]
            return np.sqrt(share) * across_scene + np.sqrt(1 - share) * within_scene

        common = k["common_error_share"]
        shared = residual(1)
        private = residual(self.n_providers)
        noise = private.copy()
        bloc = slice(0, k["bloc_size"])
        noise[:, bloc] = (
            np.sqrt(common) * shared + np.sqrt(1 - common) * private[:, bloc]
        )
        with np.errstate(over="ignore"):
            logits = (
                self.provider_signal_slope * signal[:, None] + self._noise_sd() * noise
            )
        specialist = self.specialist_index
        strength = k["specialist_strength"]
        if strength == 1:
            logits[region, specialist] = true_logit[region]
        elif strength > 0:
            logits[region, specialist] = (1 - strength) * logits[
                region, specialist
            ] + strength * true_logit[region]
        p = expit(logits)
        reports = np.stack((1 - p, p), axis=-1)
        if "provider_order_seed" in k:
            reports = reports[:, self.provider_order, :]
        return (
            reports,
            labels,
            {
                "scene_id": scene_id,
                "posterior": posterior,
                "specialist_region": region,
                "signal": signal,
            },
        )

    def bayes_oracle(self, preds: np.ndarray, latent: dict) -> np.ndarray | None:
        """P(Y | one row of reports), without scene identifiers or latent fields.

        A scene component and a private component sum to a Gaussian for each
        row. Their dependence across rows never enters this calculation. A
        split has no reference if log odds are lost to saturation, a solve is
        ill-conditioned, or the quadrature fails its convergence check.
        """
        reports = np.asarray(preds, dtype=float)[:, np.argsort(self.provider_order)]
        if not np.all(np.isfinite(reports) & (reports > 0)):
            return None
        logits = np.log(reports[:, :, 1]) - np.log(reports[:, :, 0])
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                q = self._pointwise_probability(logits)
        except (FloatingPointError, np.linalg.LinAlgError):
            return None
        if not np.isfinite(q).all():
            return None
        return np.column_stack((1 - q, q))

    def _pointwise_probability(self, logits):
        k = self.knobs
        size = k["bloc_size"]
        rho = k["common_error_share"]
        sd = self._noise_sd()
        if rho == 1 and size >= 2:
            return self._perfect_bloc(logits, sd)

        corr = np.eye(self.n_providers)
        corr[:size, :size] = rho
        np.fill_diagonal(corr, 1.0)
        return self._mix_regimes(logits, sd, corr, self.specialist_index)

    def _mix_regimes(self, logits, sd, corr, j):
        """Average predictions using posterior odds of specialist activity."""

        def regime(strength):
            slope = np.full(len(sd), self.provider_signal_slope)
            slope[j] = (1 - strength) * slope[j] + strength * _EVENT_SLOPE
            scale = sd.copy()
            scale[j] *= 1 - strength
            # At strength one the noise is singular, but the observed logits
            # still have a density. The specialist then reveals S exactly.
            covariance = corr * np.outer(scale, scale)
            return _condition(logits, slope, covariance, -self.knobs["event_offset"])

        rate = self.knobs["specialist_rate"]
        strength = self.knobs["specialist_strength"]
        if not rate or not strength:
            return regime(0)[0]
        active, log_active = regime(strength)
        if rate == 1:
            return active
        inactive, log_inactive = regime(0)
        log_odds = np.log(rate) - np.log1p(-rate) + (log_active - log_inactive)
        weight = expit(log_odds)
        return weight * active + (1 - weight) * inactive

    def _perfect_bloc(self, logits, sd):
        """Condition on the support of a perfectly shared innovation."""
        k = self.knobs
        size = k["bloc_size"]
        j = self.specialist_index
        slope = self.provider_signal_slope
        if k["heterogeneity"] > 0:
            # Two ordinary members with different loadings on the *same*
            # innovation determine S, regardless of specialist activity.
            last = size - 1 if size - 1 != j else size - 2
            matrix = np.array([[slope, sd[0]], [slope, sd[last]]])
            if np.linalg.cond(matrix) > 1e10:
                raise FloatingPointError("Cannot separate signal from shared noise")
            signal = np.linalg.solve(matrix, logits[:, [0, last]].T)[0]
            return expit(_EVENT_SLOPE * signal)

        # Equal noise scales make ordinary bloc members exact duplicates.
        # If the specialist lies outside the bloc, retain it for the mixture.
        keep = np.r_[0, size : self.n_providers]
        reduced = logits[:, keep]
        if j >= size:
            return self._mix_regimes(reduced, sd[keep], np.eye(len(keep)), j - size + 1)

        rate, strength = k["specialist_rate"], k["specialist_strength"]
        slopes = np.full(len(keep), slope)
        noise = np.diag(sd[keep] ** 2)
        inactive, _ = _condition(reduced, slopes, noise, -k["event_offset"])
        if not rate or not strength:
            return inactive

        # Inactive rows lie on the diagonal, which has zero mass under the
        # active law. Densities on these different supports cannot be compared.
        if strength < 1e-10:
            raise FloatingPointError("Cannot resolve the specialist contribution")
        observed = logits[:, j]
        active = expit((observed - (1 - strength) * logits[:, 0]) / strength)
        if rate == 1:
            return active
        return np.where(observed == logits[:, 0], inactive, active)


class SharedErrorBloc(GroupedRareEvent):
    """Six equally accurate providers share a residual; two offer independent evidence."""

    scenario_id = "shared_error_bloc"

    def __init__(
        self,
        heterogeneity=0.0,
        common_error_share=0.85,
        specialist_strength=0.0,
        bloc_size=6,
        **kwargs,
    ):
        super().__init__(
            heterogeneity=heterogeneity,
            common_error_share=common_error_share,
            specialist_strength=specialist_strength,
            bloc_size=bloc_size,
            **kwargs,
        )


class RareSceneSpecialist(GroupedRareEvent):
    """One provider is conditionally exact on a minority of the independent scenes."""

    scenario_id = "rare_scene_specialist"

    def __init__(
        self,
        heterogeneity=0.0,
        common_error_share=0.0,
        specialist_strength=1.0,
        **kwargs,
    ):
        super().__init__(
            heterogeneity=heterogeneity,
            common_error_share=common_error_share,
            specialist_strength=specialist_strength,
            **kwargs,
        )
