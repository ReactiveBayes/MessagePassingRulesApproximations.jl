"""
    MessagePassingRulesApproximations

Numerics for propagating Gaussian moments through a function, and for expectations under a
normal: the unscented transform, linearisation, Gauss–Hermite cubature and `smoothRTS`. Since
1.1 this package re-exports `ExpectationApproximations.MPRACompat`, where the code now lives;
new code uses the expectation protocol of BayesBase and the backends of ExpectationApproximations.
"""
module MessagePassingRulesApproximations

using Compat: @compat
using ExpectationApproximations.MPRACompat
# helpers that callers and the tests reach into
import ExpectationApproximations.MPRACompat: sigma_point_parameters, joint_mean_cov, statistic_estimation,
    __as_vec, __splitjoin, __starts_at, __unscented_parameters_zero_covariance,
    UnscentedExtra, getextra, getα, getβ, getκ, getL, getλ, getWm, getWc

export AbstractApproximationMethod, approximation_name, approximation_short_name
export Unscented, UT, UnscentedTransform
export approximate, unscented_statistics, sigma_points_weights, smoothRTS
export Linearization, local_linearization
export GaussHermiteCubature, ghcubature, getweights, getpoints, approximate_meancov

@compat public sigma_point_parameters

end
