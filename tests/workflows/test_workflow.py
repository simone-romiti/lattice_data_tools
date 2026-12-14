"""Test the experimental AnalysisWorkflow on an Ornstein-Uhlenbeck process.

Generates a synthetic AR(1) chain in one step and analyses it in a second step;
the estimated variance of the stationary distribution is compared with the
analytic value, and a second run is checked to be bit-identical.
"""

import os
import tempfile

import numpy as np
from scipy.signal import lfilter

from lattice_data_tools.io import with_dill
from lattice_data_tools.workflow import AnalysisWorkflow


def test_workflow_ou_variance():
    # Ornstein-Uhlenbeck, discretised: x_n = a x_{n-1} + b xi_n, xi ~ N(0,1);
    # stationary variance = b^2 / (1 - a^2).
    theta, sigma, dt, n = 0.5, 1.0, 1.0, 200_000
    a = 1.0 - theta * dt
    b = sigma * np.sqrt(dt)
    var_true = b ** 2 / (1.0 - a ** 2)

    workdir = tempfile.mkdtemp(prefix="ou-workflow-")

    def build_workflow():
        wf = AnalysisWorkflow("ou-test", folders={"data": workdir})

        @wf.step("generate", outputs={"chain": "data/chain.pkl"})
        def generate(ctx):
            np.random.seed(2026)
            ctx.save("chain", lfilter([b], [1.0, -a], np.random.randn(n)))

        @wf.step("analyse",
                 inputs={"chain": "data/chain.pkl"},
                 outputs={"result": "data/result.pkl"})
        def analyse(ctx):
            x = np.asarray(ctx.chain)
            ctx.save("result", {"mean": x.mean(), "var": x.var(ddof=1)})

        return wf

    build_workflow().run()
    first = with_dill.load(os.path.join(workdir, "result.pkl"))
    build_workflow().run()
    second = with_dill.load(os.path.join(workdir, "result.pkl"))

    assert first == second, "workflow is not deterministic"
    assert abs(first["mean"]) < 0.01, "OU mean should be ~0"
    assert abs(first["var"] - var_true) / var_true < 0.02, "OU variance is off"
