"""Experimental analysis-workflow framework.

Motivation
----------
An analysis is a sequence of *steps* that pass data to each other through files.
Today every step is a small script that re-loads the YAML configuration, rebuilds
the paths, loads its input ``.pkl`` files and saves its output — the same
boilerplate every time.

``AnalysisWorkflow`` centralises this: the workflow owns the configuration, the
folders, and the named inputs/outputs, and runs a list of *steps*.  A step is a
plain Python function that receives a :class:`Context`; the context gives access
to the configuration, to the loaded inputs, and to the places where outputs are
saved.  The step function therefore contains only the analysis logic.

Example
-------
.. code-block:: python

    wf = AnalysisWorkflow(
        "gflow",
        config="ensembles.yaml",
        folders={"auxiliary": "./auxiliary_data", "plots": "./plots"},
    )

    @wf.step("read_gflow", outputs={"gflow_confs": "auxiliary/gflow_confs.pkl"})
    def read_gflow(ctx):
        info = ctx.config
        data = ...                       # compute
        ctx.save("gflow_confs", data)

    @wf.step("extract_scales",
             inputs={"gflow_confs": "auxiliary/gflow_confs.pkl"},
             outputs={"scales_confs": "auxiliary/scales_confs.pkl"})
    def extract_scales(ctx):
        gflow_confs = ctx.gflow_confs   # declared input, loaded automatically
        scales = ...                     # compute
        ctx.save("scales_confs", scales)

    wf.run()

A path spec is either ``"<folder>/<file>"`` (resolved against the workflow
folders) or an explicit path.  ``ctx.<name>`` returns a declared input (loaded
once and cached); ``ctx.save(name, obj)`` writes a declared output.  A step thus
always has ``ctx.config``, ``ctx.folder(name)`` and its declared inputs/outputs
available, and nothing else implicit.

This module is experimental: the API may change.  It is tested in
``test/workflow/test_workflow.py`` (an Ornstein-Uhlenbeck chain whose stationary
variance is recovered by a two-step workflow).
"""

import os

import dill
import yaml


class Context:
    """What a step function receives: config, inputs and output places."""

    def __init__(self, workflow, step):
        self._wf = workflow
        self._step = step

    @property
    def config(self):
        """The merged YAML configuration of the workflow."""
        return self._wf.config

    def folder(self, name):
        """Path of a named folder."""
        return self._wf.folders[name]

    def load(self, name):
        """Load (and cache) a declared input by name."""
        return self._wf._load(name)

    def save(self, name, obj):
        """Save a declared output by name."""
        self._wf._save(name, obj)

    def __getattr__(self, name):
        # ctx.<input_name> == ctx.load(<input_name>) for declared inputs
        if name in self._wf.inputs:
            return self._wf._load(name)
        raise AttributeError(name)


class AnalysisWorkflow:
    """A named, ordered sequence of steps sharing config, folders and files."""

    def __init__(self, name, config=None, folders=None):
        self.name = name
        self.config = {}
        config = [] if config is None else ([config] if isinstance(config, str) else config)
        for path in config:
            with open(path) as f:
                self.config.update(yaml.safe_load(f))
        self.folders = {}
        for key, path in (folders or {}).items():
            os.makedirs(path, exist_ok=True)
            self.folders[key] = path
        self.inputs = {}
        self.outputs = {}
        self._cache = {}
        self._steps = []

    # -- registration ------------------------------------------------------
    def step(self, name, inputs=None, outputs=None):
        """Register a step: a name, and dicts {variable: path} for I/O."""
        def decorator(func):
            self.inputs.update(inputs or {})
            self.outputs.update(outputs or {})
            self._steps.append((name, func))
            return func
        return decorator

    # -- path and I/O helpers ---------------------------------------------
    def _resolve(self, spec):
        if os.path.dirname(spec) and os.path.dirname(spec) in self.folders:
            return os.path.join(self.folders[os.path.dirname(spec)], os.path.basename(spec))
        if "/" not in spec:
            raise ValueError(f"path spec {spec!r} needs a folder or an explicit path")
        return spec

    def _load(self, name):
        if name not in self._cache:
            self._cache[name] = dill.load(open(self._resolve(self.inputs[name]), "rb"))
        return self._cache[name]

    def _save(self, name, obj):
        dill.dump(obj, open(self._resolve(self.outputs[name]), "wb"))

    # -- execution ---------------------------------------------------------
    def run(self):
        for name, func in self._steps:
            print(f"[{self.name}] {name}")
            func(Context(self, name))
