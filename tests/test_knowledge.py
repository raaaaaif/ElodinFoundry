"""Tests for Versioned Elodin v0.21.1 Runtime Knowledge Base & AWM Workflow Library."""

import json
import shutil
import typing as ty
from dataclasses import field
from pathlib import Path

import pytest

from elodin_workbench.knowledge import (
    KnowledgeBase,
    KnowledgeDoc,
    PlaybookBullet,
    PlaybookStore,
    WorkflowLibrary,
    WorkflowSpec,
    WorkflowStep,
)

EXPECTED_DOC_IDS = [
    "01_sdk_core",
    "02_spatial_math_and_6dof",
    "03_systems_queries_and_graphs",
    "04_db_eql_and_analysis",
    "05_schematics_and_visualization",
    "06_monte_carlo_and_sweeps",
    "07_numerical_verification_playbooks",
    "08_common_pitfalls_and_fixes",
    "09_custom_rigid_body_and_orbital_dynamics",
    "10_estimation_control_and_gnc",
    "11_multibody_graphs_and_monte_carlo",
    "12_design_optimization_and_ontology",
]

EXPECTED_WORKFLOW_IDS = [
    "inspect_and_verify_sim",
    "orbital_mission_study",
    "projectile_ballistics_study",
    "attitude_or_altitude_control_study",
    "parameter_sweep_trade_study",
    "debug_and_repair_sim",
    "monte_carlo_dispersion_campaign",
    "custom_physics_authoring_and_verify",
    "closed_loop_gnc_and_estimation",
]


def test_all_twelve_docs_load_with_valid_metadata_and_line_budget() -> None:
    kb = KnowledgeBase()
    index = kb.list_index()
    assert [entry["id"] for entry in index] == EXPECTED_DOC_IDS

    for doc_id in EXPECTED_DOC_IDS:
        doc = kb.get_doc(doc_id)
        assert isinstance(doc, KnowledgeDoc)
        assert doc.id == doc_id
        assert doc.elodin_version == "0.21.1"
        assert doc.title
        assert len(doc.tags) >= 5
        assert doc.summary
        assert doc.content

        raw_path = Path(doc.path)
        assert raw_path.exists()
        line_count = len(raw_path.read_text(encoding="utf-8").splitlines())
        assert line_count <= 160, f"{doc_id} exceeded 160 lines ({line_count})"


def test_progressive_disclosure_index_is_compact() -> None:
    kb = KnowledgeBase()
    index = kb.list_index()
    assert len(index) == 12
    for entry in index:
        assert set(entry.keys()) == {"id", "title", "elodin_version", "tags", "summary"}
        assert "content" not in entry

    serialized = json.dumps(index)
    # Entire catalog must stay lightweight for cheap-model progressive disclosure
    assert len(serialized) < 6000


def test_get_doc_lookup_and_missing() -> None:
    kb = KnowledgeBase()
    doc = kb.get_doc("02_spatial_math_and_6dof")
    assert doc is not None
    assert doc.id == "02_spatial_math_and_6dof"
    assert kb.get_doc("02_spatial_math_and_6dof.md") is doc
    assert kb.get_doc("09_custom_rigid_body_and_orbital_dynamics") is not None
    assert kb.get_doc("10_estimation_control_and_gnc") is not None
    assert kb.get_doc("11_multibody_graphs_and_monte_carlo") is not None
    assert kb.get_doc("12_design_optimization_and_ontology") is not None
    assert kb.get_doc("nonexistent_doc") is None


@pytest.mark.parametrize(
    ("query", "expected_top_doc"),
    [
        # Original 8 docs
        ("SpatialTransform quaternion", "02_spatial_math_and_6dof"),
        ("elodin-db query eql", "04_db_eql_and_analysis"),
        ("NaN norm division pitfall", "08_common_pitfalls_and_fixes"),
        ("Monte Carlo params_spec", "06_monte_carlo_and_sweeps"),
        ("GraphQuery edge_fold", "03_systems_queries_and_graphs"),
        ("ui.viewport schematic kdl", "05_schematics_and_visualization"),
        ("SciPy DOP853 energy conservation convergence", "07_numerical_verification_playbooks"),
        ("World.run max_ticks cranelift backend", "01_sdk_core"),
        # New doc 09: asymmetric 6DOF, Dzhanibekov, J2, lunar/Mars, variable-mass descent
        ("dzhanibekov asymmetric inertia intermediate axis flip", "09_custom_rigid_body_and_orbital_dynamics"),
        ("j2 oblateness lunar orbit gravity", "09_custom_rigid_body_and_orbital_dynamics"),
        ("lunar powered descent variable mass touchdown", "09_custom_rigid_body_and_orbital_dynamics"),
        ("j2", "09_custom_rigid_body_and_orbital_dynamics"),
        # New doc 10: Kalman filter, PRNG noise, cascaded PID, wind gusts, estimation_error
        ("kalman filter sensor noise estimation", "10_estimation_control_and_gnc"),
        ("cascaded PID anti-windup wind gust disturbance", "10_estimation_control_and_gnc"),
        ("ekf attitude observer rmse", "10_estimation_control_and_gnc"),
        ("gust", "10_estimation_control_and_gnc"),
        # New doc 11: GraphQuery multi-body, figure-eight, Monte Carlo dispersion, chaos sensitivity
        ("figure-eight three body chaos sensitivity", "11_multibody_graphs_and_monte_carlo"),
        ("monte carlo dispersion ELODIN_WORKBENCH_PARAMS_JSON", "11_multibody_graphs_and_monte_carlo"),
        ("coupled spring oscillators constellation GraphQuery", "11_multibody_graphs_and_monte_carlo"),
        ("lyapunov chaos perturbation compare_runs", "11_multibody_graphs_and_monte_carlo"),
        # New doc 12: closed-loop optimization, Auto-Ontology causal DAG & isolation, inverse system_id
        ("closed-loop optimization sampling_mode optimize constraints", "12_design_optimization_and_ontology"),
        ("auto-ontology causal DAG sensor isolation proof", "12_design_optimization_and_ontology"),
        ("inverse system_id parameter estimation regression", "12_design_optimization_and_ontology"),
    ],
)
def test_bm25_tag_boost_retrieval_ranks_expected_doc_first(
    query: str, expected_top_doc: str
) -> None:
    kb = KnowledgeBase()
    results = kb.retrieve(query, top_k=3, max_chars=4500)
    assert len(results) >= 1
    top = results[0]
    assert top["doc_id"] == expected_top_doc
    assert top["score"] > 0.0
    assert top["provenance"]["doc_id"] == expected_top_doc
    assert top["provenance"]["elodin_version"] == "0.21.1"
    assert top["content"]


def test_retrieve_bounds_total_chars_and_handles_empty_or_unmatched() -> None:
    kb = KnowledgeBase()
    max_chars = 1800
    results = kb.retrieve("SpatialTransform Force six_dof quaternion", top_k=3, max_chars=max_chars)
    assert len(results) >= 1
    total_chars = sum(len(item["content"]) for item in results)
    assert total_chars <= max_chars

    assert kb.retrieve("", top_k=3) == []
    assert kb.retrieve("   ", top_k=3) == []
    assert kb.retrieve("zzzznonexistenttokenqqqq", top_k=3) == []


def test_builtin_workflows_load_and_list_cleanly(tmp_path: Path) -> None:
    lib = WorkflowLibrary(store_path=tmp_path / "promoted_workflows.json")
    listed = lib.list_workflows()
    assert [w["id"] for w in listed] == EXPECTED_WORKFLOW_IDS

    for wf_id in EXPECTED_WORKFLOW_IDS:
        spec = lib.get_workflow(wf_id)
        assert isinstance(spec, WorkflowSpec)
        assert spec.regression_verified is True
        assert spec.version
        assert spec.provenance
        assert len(spec.steps) >= 5
        assert all(isinstance(s, WorkflowStep) and s.tool for s in spec.steps)
        assert len(spec.default_checks) >= 2

    assert lib.get_workflow("does_not_exist") is None


@pytest.mark.parametrize(
    ("query", "expected_workflow_id"),
    [
        ("Inspect and verify existing simulation baseline", "inspect_and_verify_sim"),
        ("Simulate a 500 km LEO satellite orbit with J2 perturbation", "orbital_mission_study"),
        ("Model a projectile ballistics trajectory with aerodynamic drag and bounce", "projectile_ballistics_study"),
        ("Tune a drone hover PID altitude controller for low overshoot and fast settling", "attitude_or_altitude_control_study"),
        ("Run a Monte Carlo parameter sweep trade study to optimize drag coefficient", "parameter_sweep_trade_study"),
        ("Debug and repair my broken simulation producing NaN crash", "debug_and_repair_sim"),
        (
            "Run a stochastic Monte Carlo dispersion campaign with uncertainty distributions and P95 CEP stats",
            "monte_carlo_dispersion_campaign",
        ),
        (
            "Author a custom Dzhanibekov asymmetric rigid-body physics simulation from scratch and verify",
            "custom_physics_authoring_and_verify",
        ),
        (
            "Build a closed-loop GNC simulation with noisy sensor, Kalman filter estimation, and wind gust rejection",
            "closed_loop_gnc_and_estimation",
        ),
    ],
)
def test_workflow_matching(tmp_path: Path, query: str, expected_workflow_id: str) -> None:
    lib = WorkflowLibrary(store_path=tmp_path / "promoted_workflows.json")
    matched = lib.match_workflow(query)
    assert matched is not None
    assert matched.id == expected_workflow_id


def test_workflow_matching_returns_none_for_unrelated_queries(tmp_path: Path) -> None:
    lib = WorkflowLibrary(store_path=tmp_path / "promoted_workflows.json")
    assert lib.match_workflow("") is None
    assert lib.match_workflow("completely unrelated banana recipe") is None


def test_promote_workflow_strictly_enforces_regression_gate(tmp_path: Path) -> None:
    store_file = tmp_path / "promoted_workflows.json"
    lib = WorkflowLibrary(store_path=store_file)

    candidate = WorkflowSpec(
        id="custom_rocket_staging_study",
        name="Two-Stage Rocket Ascent Study",
        version="1.0.0",
        description="Run and verify a two-stage vertical sounding rocket ascent with mass depletion.",
        tags=["rocket", "staging", "ascent", "burn"],
        provenance="agent-discovered:session-42",
        regression_verified=False,
        parameters={"burn_time_s": {"type": "number", "default": 4.0}},
        steps=[
            WorkflowStep(
                tool="sim_validate",
                args_template={"sim_file": "main.py"},
                description="Validate rocket script.",
            ),
            WorkflowStep(
                tool="sim_run",
                args_template={"sim_file": "main.py"},
                description="Run rocket ascent.",
            ),
        ],
        default_checks=[{"name": "finite", "check_type": "finiteness", "params": {}}],
    )

    # 1. Must strictly refuse promotion when regression_passed=False
    with pytest.raises(ValueError, match="regression"):
        lib.promote_workflow(candidate, regression_passed=False)
    assert lib.get_workflow(candidate.id) is None
    assert not store_file.exists()

    # 2. Must succeed and persist when regression_passed=True
    promoted = lib.promote_workflow(candidate, regression_passed=True)
    assert promoted.regression_verified is True
    assert store_file.exists()
    assert lib.get_workflow(candidate.id) is not None

    # 3. Persisted workflow reloads cleanly in a new WorkflowLibrary instance
    reloaded = WorkflowLibrary(store_path=store_file)
    fetched = reloaded.get_workflow(candidate.id)
    assert fetched is not None
    assert fetched.regression_verified is True
    assert reloaded.match_workflow("two-stage rocket ascent staging burn") == fetched


def test_tampered_unverified_workflow_in_store_is_not_loaded(tmp_path: Path) -> None:
    store_file = tmp_path / "promoted_workflows.json"
    store_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "workflows": [
                    {
                        "id": "sneaky_unverified",
                        "name": "Sneaky Unverified",
                        "version": "1.0.0",
                        "description": "Unverified entry injected on disk.",
                        "tags": ["sneaky"],
                        "provenance": "untrusted",
                        "regression_verified": False,
                        "parameters": {},
                        "steps": [
                            {"tool": "sim_run", "args_template": {}, "description": "run"}
                        ],
                        "default_checks": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    lib = WorkflowLibrary(store_path=store_file)
    assert lib.get_workflow("sneaky_unverified") is None


def test_documented_elodin_v0211_apis_match_live_sdk() -> None:
    """Verify key API claims in docs 01..11 against the installed Elodin v0.21.1 SDK."""
    import elodin as el
    import elodin.ui as ui
    import jax.numpy as jnp

    # SpatialTransform & Quaternion methods (scalar-last [qx, qy, qz, qw])
    q_id = el.Quaternion.identity()
    q_rot = el.Quaternion.from_axis_angle(jnp.array([0.0, 0.0, 1.0]), jnp.pi / 2.0)
    assert float(q_id.vector()[3]) == 1.0
    assert not hasattr(q_rot, "conjugate") and not hasattr(q_rot, "conj")
    q_prod = (q_rot * q_rot.inverse()).vector()
    assert float(jnp.max(jnp.abs(q_prod - jnp.array([0.0, 0.0, 0.0, 1.0])))) < 1e-12
    v_rot = q_rot @ jnp.array([1.0, 0.0, 0.0])
    assert float(jnp.max(jnp.abs(v_rot - jnp.array([0.0, 1.0, 0.0])))) < 1e-12

    pos = el.SpatialTransform(angular=q_id, linear=jnp.array([1.0, 2.0, 3.0]))
    assert pos.asarray().shape == (7,)
    assert float(pos.asarray()[3]) == 1.0

    f = el.SpatialForce(torque=jnp.array([0.1, 0.2, 0.3]), linear=jnp.array([0.0, 0.0, -9.81]))
    assert f.force().shape == (3,)
    assert f.torque().shape == (3,)
    with pytest.raises(TypeError):
        el.SpatialForce(force=jnp.array([0.0, 0.0, -9.81]))  # type: ignore[call-arg]

    inertia = el.SpatialInertia(mass=2.0, inertia=jnp.array([0.5, 0.6, 0.7]))
    assert inertia.asarray().shape == (7,)
    assert float(inertia.mass()) == 2.0
    assert inertia.inertia_diag().shape == (3,)
    assert inertia.inertia_matrix().shape == (3, 3)

    spec = el.monte_carlo.params_spec(mass=el.monte_carlo.Param(float, default=1.5, min=0.5, max=5.0))
    params = el.monte_carlo.params(spec)
    assert float(params["mass"]) == 1.5

    sch = ui.schematic(
        ui.viewport(name="Viewport", pos="(0,0,0,0,5,5,5)", look_at="ball.world_pos"),
        ui.object_3d("ball.world_pos", mesh=ui.sphere(radius=0.2, color="orange")),
        ui.line_3d("ball.world_pos", line_width=2.0, color="cyan"),
        coordinate=ui.coordinate(frame="ENU"),
    )
    kdl = sch.emit_kdl()
    assert "viewport" in kdl and "object_3d" in kdl and "line_3d" in kdl


def test_live_5tick_elodin_custom_components_and_graph_query() -> None:
    """Run real 5-tick Cranelift Elodin worlds exercising docs 09, 10, and 11 idioms."""
    import elodin as el
    import jax
    import jax.numpy as jnp
    import numpy as np

    # 1. Docs 09 + 10: Asymmetric rigid-body conservation + scalar/vector custom Components + deterministic PRNG
    I_diag = jnp.array([0.08, 0.14, 0.20], dtype=jnp.float64)
    w0 = jnp.array([0.05, 8.0, 0.05], dtype=jnp.float64)
    SimTime = ty.Annotated[jax.Array, el.Component("sim_time", el.ComponentType.F64)]
    RngStep = ty.Annotated[jax.Array, el.Component("rng_step", el.ComponentType.U64)]
    MeasZ = ty.Annotated[jax.Array, el.Component("meas_z", el.ComponentType.F64)]
    AngMomW = ty.Annotated[
        jax.Array,
        el.Component("ang_mom_w", el.ComponentType(el.PrimitiveType.F64, (3,)), metadata={"element_names": "lx,ly,lz"}),
    ]
    RotEnergy = ty.Annotated[jax.Array, el.Component("rot_energy", el.ComponentType.F64)]

    @el.map
    def step_sensor_and_diag(
        pos: el.WorldPos, vel: el.WorldVel, inertia: el.Inertia, t: SimTime, step: RngStep
    ) -> tuple[SimTime, RngStep, MeasZ, AngMomW, RotEnergy]:
        ns = step + jnp.uint64(1)
        key = jax.random.fold_in(jax.random.key(42), ns.astype(jnp.uint32))
        z_meas = pos.linear()[2] + 0.1 * jax.random.normal(key, shape=(), dtype=jnp.float64)
        q = pos.angular()
        wb = q.inverse() @ vel.angular()
        lb = inertia.inertia_diag() * wb
        return t + 0.01, ns, z_meas, q @ lb, 0.5 * jnp.dot(wb, lb)

    w_rot = el.World()
    w_rot.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(angular=el.Quaternion.identity(), linear=jnp.zeros(3)),
                world_vel=el.SpatialMotion(angular=w0),
                inertia=el.SpatialInertia(mass=2.0, inertia=I_diag),
            ),
            el.C(SimTime, jnp.float64(0.0)),
            el.C(RngStep, jnp.uint64(0)),
            el.C(MeasZ, jnp.float64(0.0)),
            el.C(AngMomW, I_diag * w0),
            el.C(RotEnergy, 0.5 * jnp.dot(w0, I_diag * w0)),
        ],
        name="spinner",
    )
    ex_rot = w_rot.build(
        el.six_dof(integrator=el.Integrator.Rk4) | step_sensor_and_diag,
        simulation_rate=100.0,
        max_ticks=5,
    )
    ex_rot.run(5)

    t_hist = ex_rot.history("spinner.sim_time")["spinner.sim_time"].to_numpy()
    e_hist = ex_rot.history("spinner.rot_energy")["spinner.rot_energy"].to_numpy()
    l_hist = np.stack(ex_rot.history("spinner.ang_mom_w")["spinner.ang_mom_w"].to_list())
    m_hist = ex_rot.history("spinner.meas_z")["spinner.meas_z"].to_numpy()

    assert len(t_hist) == 6
    assert abs(float(t_hist[-1]) - 0.05) < 1e-12
    assert float(np.max(np.abs(e_hist - e_hist[0])) / e_hist[0]) < 1e-6
    assert float(np.max(np.linalg.norm(l_hist - l_hist[0], axis=1)) / np.linalg.norm(l_hist[0])) < 1e-6
    # PRNG must produce distinct samples across ticks (not a frozen tracer constant)
    assert len(set(np.round(m_hist[1:], 8).tolist())) >= 4

    # 2. Doc 11: Bidirectional el.Edge + el.GraphQuery.edge_fold + effector composition order
    SpringEdge = ty.Annotated[el.Edge, el.Component("spring_edge", el.ComponentType.Edge)]

    @el.dataclass
    class SpringLink(el.Archetype):
        edge: SpringEdge

    @el.system
    def spring_pull(
        graph: el.GraphQuery[SpringEdge], q: el.Query[el.WorldPos]
    ) -> el.Query[el.Force]:
        def fold_fn(acc, pl, pr):
            d = pl.linear() - pr.linear()
            return acc + el.SpatialForce(linear=-10.0 * d)

        return graph.edge_fold(q, q, el.Force, el.SpatialForce(), fold_fn)

    @el.map
    def vertical_bias(f: el.Force) -> el.Force:
        return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, -2.0], dtype=jnp.float64))

    w_g = el.World()
    a = w_g.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.array([-1.0, 0.0, 0.0])),
            world_vel=el.SpatialMotion(),
            inertia=el.SpatialInertia(mass=1.0),
        ),
        name="a",
    )
    b = w_g.spawn(
        el.Body(
            world_pos=el.SpatialTransform(linear=jnp.array([1.0, 0.0, 0.0])),
            world_vel=el.SpatialMotion(),
            inertia=el.SpatialInertia(mass=1.0),
        ),
        name="b",
    )
    w_g.spawn(SpringLink(el.Edge(a, b)), name="ab")
    w_g.spawn(SpringLink(el.Edge(b, a)), name="ba")

    # edge_fold placed FIRST so vertical_bias accumulates onto it cleanly
    ex_g = w_g.build(
        el.six_dof(sys=spring_pull | vertical_bias, integrator=el.Integrator.Rk4),
        simulation_rate=50.0,
        max_ticks=5,
    )
    ex_g.run(5)
    va = ex_g.history("a.world_vel")["a.world_vel"].to_list()[-1]
    vb = ex_g.history("b.world_vel")["b.world_vel"].to_list()[-1]
    assert va[3] > 0.0 and vb[3] < 0.0  # symmetric mutual attraction along x
    assert abs(va[3] + vb[3]) < 1e-12
    assert va[5] < -0.1 and vb[5] < -0.1  # vertical_bias preserved after edge_fold


def test_live_5tick_elodin_archetype_dynamic_inertia_and_isolated_gnc() -> None:
    """Exercise updated Docs 09 & 10 patterns: @el.dataclass Archetype, dynamic SpatialInertia, and isolated GNC."""
    import elodin as el
    import jax
    import jax.numpy as jnp

    # Doc 09: Multi-archetype @el.dataclass + dynamic el.SpatialInertia update before six_dof
    PropMass = ty.Annotated[jax.Array, el.Component("prop_mass", el.ComponentType.F64)]
    Thrust = ty.Annotated[jax.Array, el.Component("thrust_val", el.ComponentType.F64)]

    @el.dataclass
    class LanderArch(el.Archetype):
        prop_mass: PropMass = field(default_factory=lambda: jnp.float64(100.0))
        thrust_val: Thrust = field(default_factory=lambda: jnp.float64(2000.0))

    @el.map
    def burn_mass(prop: PropMass, th: Thrust) -> tuple[PropMass, el.Inertia]:
        next_p = jnp.maximum(prop - 1.0, 0.0)
        next_m = 500.0 + next_p
        return next_p, el.SpatialInertia(mass=next_m, inertia=jnp.array([100.0, 100.0, 80.0]))

    @el.map
    def apply_thrust(f: el.Force, th: Thrust, inertia: el.Inertia) -> el.Force:
        return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, th - 1.622 * inertia.mass()]))

    w_l = el.World()
    w_l.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, 100.0])),
                inertia=el.SpatialInertia(mass=600.0, inertia=jnp.array([100.0, 100.0, 80.0])),
            ),
            LanderArch(),
        ],
        name="lander",
    )
    ex_l = w_l.build(burn_mass | el.six_dof(sys=apply_thrust, integrator=el.Integrator.Rk4), simulation_rate=50.0, max_ticks=5)
    ex_l.run(5)
    p_hist = ex_l.history("lander.prop_mass")["lander.prop_mass"].to_numpy()
    assert p_hist[0] == pytest.approx(100.0)
    assert p_hist[-1] == pytest.approx(95.0)

    # Doc 10: Strictly separated sensor/estimator vs estimate-only controller
    EstZ = ty.Annotated[jax.Array, el.Component("est_z", el.ComponentType.F64)]
    CmdZ = ty.Annotated[jax.Array, el.Component("cmd_z", el.ComponentType.F64)]

    @el.dataclass
    class IsolatedGnc(el.Archetype):
        est_z: EstZ = field(default_factory=lambda: jnp.float64(0.0))
        cmd_z: CmdZ = field(default_factory=lambda: jnp.float64(14.715))

    @el.map
    def sense_only(pos: el.WorldPos, est: EstZ) -> EstZ:
        return 0.5 * est + 0.5 * pos.linear()[2]

    @el.map
    def control_from_estimate_only(est: EstZ) -> CmdZ:
        return jnp.clip(1.5 * 9.81 + 4.0 * (10.0 - est), 0.0, 40.0)

    @el.map
    def actuate(f: el.Force, cmd: CmdZ, inertia: el.Inertia) -> el.Force:
        return f + el.SpatialForce(linear=jnp.array([0.0, 0.0, cmd - 9.81 * inertia.mass()]))

    w_gnc = el.World()
    w_gnc.spawn(
        [
            el.Body(world_pos=el.SpatialTransform(linear=jnp.zeros(3)), inertia=el.SpatialInertia(mass=1.5)),
            IsolatedGnc(),
        ],
        name="drone",
    )
    ex_gnc = w_gnc.build(
        sense_only | control_from_estimate_only | el.six_dof(sys=actuate, integrator=el.Integrator.Rk4),
        simulation_rate=50.0,
        max_ticks=5,
    )
    ex_gnc.run(5)
    z_hist = [row[6] for row in ex_gnc.history("drone.world_pos")["drone.world_pos"].to_list()]
    assert z_hist[-1] > z_hist[0]


def test_playbook_seed_bullets_and_retrieval() -> None:
    pb = PlaybookStore()
    bullets = pb.list_bullets()
    assert len(bullets) == 20

    required_fields = {
        "id",
        "domain",
        "tags",
        "rule",
        "anti_pattern",
        "fix_example",
        "helpful",
        "harmful",
        "provenance",
    }
    for b in bullets:
        assert set(b.keys()) == required_fields
        assert isinstance(pb.get_bullet(b["id"]), PlaybookBullet)
        assert b["rule"] and b["anti_pattern"] and b["fix_example"]
        # Ensure bullets stay compact (~40-60 tokens each)
        assert len(b["rule"]) <= 240
        assert len(b["anti_pattern"]) <= 220

    cases = [
        ("w.spawn TypeError multiple archetypes list", "pb_01_spawn_list"),
        ("Archetype missing @el.dataclass decorator", "pb_02_archetype_dataclass"),
        ("from __future__ import annotations ForwardRef __metadata__", "pb_06_no_future_annotations"),
        ("Quaternion conjugate inverse angular momentum body frame", "pb_08_quaternion_inverse_and_frame"),
        ("GraphQuery edge_fold force ordering six_dof overwrites", "pb_09_graphquery_ordering"),
        ("Kalman Joseph covariance numerical stability", "pb_12_joseph_covariance"),
        ("ui.cuboid ui.box ui.graph Metal schematic", "pb_20_ui_schematics_v0211"),
    ]
    for query, expected_id in cases:
        hits = pb.retrieve(query, top_k=3)
        assert len(hits) >= 1
        assert hits[0]["id"] == expected_id, f"For '{query}', got {[h['id'] for h in hits]}"
        assert hits[0]["score"] > 0.0

    assert pb.retrieve("", top_k=3) == []
    assert pb.retrieve("zzzznonexistentqqqq", top_k=3) == []


def test_playbook_feedback_scoring_and_persistence(tmp_path: Path) -> None:
    pb_copy = tmp_path / "playbook.json"
    shutil.copy2(PlaybookStore().path, pb_copy)
    pb = PlaybookStore(path=pb_copy)

    base_hits = pb.retrieve("GraphQuery edge_fold", top_k=3)
    target_id = base_hits[0]["id"]
    base_score = base_hits[0]["score"]

    # Recording helpful feedback increases score by exact ACE factor 1 + 0.15 * max(0, helpful - harmful)
    assert pb.record_feedback(target_id, helpful=True, persist=True) is True
    assert pb.record_feedback(target_id, helpful=True, persist=True) is True
    assert pb.record_feedback("does_not_exist", helpful=True) is False

    boosted_hits = pb.retrieve("GraphQuery edge_fold", top_k=3)
    assert boosted_hits[0]["id"] == target_id
    # From helpful=1,harmful=0 (weight 1.15) -> helpful=3,harmful=0 (weight 1.45)
    assert boosted_hits[0]["score"] == pytest.approx(base_score * (1.45 / 1.15), rel=1e-3)

    # Recording harmful feedback lowers score back down
    assert pb.record_feedback(target_id, helpful=False, persist=True) is True
    assert pb.record_feedback(target_id, helpful=False, persist=True) is True
    assert pb.record_feedback(target_id, helpful=False, persist=True) is True
    lowered_hits = pb.retrieve("GraphQuery edge_fold", top_k=3)
    assert lowered_hits[0]["score"] == pytest.approx(base_score * (1.0 / 1.15), rel=1e-3)

    # Verify persistence on reload
    reloaded = PlaybookStore(path=pb_copy)
    b = reloaded.get_bullet(target_id)
    assert b is not None
    assert b.helpful == 3
    assert b.harmful == 3


def test_playbook_curate_from_trace_deduplicates_and_prevents_collapse(tmp_path: Path) -> None:
    pb_copy = tmp_path / "playbook.json"
    shutil.copy2(PlaybookStore().path, pb_copy)
    pb = PlaybookStore(path=pb_copy)
    initial_ids = [b["id"] for b in pb.list_bullets()]
    assert len(initial_ids) == 20

    # 1. Existing error_class should reinforce rather than duplicate
    dup_res = pb.curate_from_trace(
        error_class="world_spawn_varargs",
        diagnosis="Passed multiple archetypes as positional args to w.spawn.",
        suggested_fix="Wrap archetypes in a list: w.spawn([el.Body(...), MyArch()], name='ent').",
        persist=True,
    )
    assert dup_res["deduplicated"] is True
    assert dup_res["action"] == "reinforced"
    assert dup_res["bullet_id"] == "pb_01_spawn_list"
    assert dup_res["total_bullets"] == 20
    assert pb.get_bullet("pb_01_spawn_list").helpful == 2

    # 2. Novel error trace should append an atomic delta rule without removing any prior bullets
    add_res = pb.curate_from_trace(
        error_class="parquet_timezone_cast_mismatch",
        diagnosis="Mixing timezone-aware timestamps with monotonic microseconds causes DuckDB join failure.",
        suggested_fix="Always join exported Parquet component tables on monotonic `time_us` integer keys.",
        domain="telemetry",
        tags=["duckdb", "parquet", "time_us"],
        provenance="trace_reflection:test",
        persist=True,
    )
    assert add_res["deduplicated"] is False
    assert add_res["action"] == "added"
    assert add_res["total_bullets"] == 21
    new_id = add_res["bullet_id"]

    # 3. Re-curating the same novel trace must deduplicate cleanly
    dup2 = pb.curate_from_trace(
        error_class="parquet_timezone_cast_mismatch",
        diagnosis="Mixing timezone-aware timestamps with monotonic microseconds causes DuckDB join failure.",
        suggested_fix="Always join exported Parquet component tables on monotonic `time_us` integer keys.",
        persist=True,
    )
    assert dup2["deduplicated"] is True
    assert dup2["bullet_id"] == new_id
    assert dup2["total_bullets"] == 21

    # 4. Reload from disk: zero context collapse — all 20 prior IDs intact + 1 new delta retrievable
    reloaded = PlaybookStore(path=pb_copy)
    reloaded_ids = [b["id"] for b in reloaded.list_bullets()]
    assert len(reloaded_ids) == 21
    assert reloaded_ids[:20] == initial_ids
    hits = reloaded.retrieve("DuckDB parquet time_us join mismatch", top_k=2)
    assert hits and hits[0]["id"] == new_id


def test_knowledge_base_retrieve_with_playbook_backward_compatible() -> None:
    kb = KnowledgeBase()
    assert isinstance(kb.playbook, PlaybookStore)

    # Backward-compatible kb.retrieve returns list of doc dicts
    docs_only = kb.retrieve("Kalman filter Joseph covariance estimation", top_k=2)
    assert isinstance(docs_only, list)
    assert len(docs_only) >= 1
    assert docs_only[0]["doc_id"] == "10_estimation_control_and_gnc"

    # New retrieve_with_playbook returns both KB excerpts and top ACE playbook bullets
    combined = kb.retrieve_with_playbook(
        "Kalman filter Joseph covariance estimation",
        top_k=2,
        playbook_top_k=3,
    )
    assert combined["elodin_version"] == "0.21.1"
    assert len(combined["results"]) >= 1
    assert combined["results"][0]["doc_id"] == "10_estimation_control_and_gnc"
    assert len(combined["playbook_bullets"]) >= 1
    bullet_ids = [b["id"] for b in combined["playbook_bullets"]]
    assert "pb_12_joseph_covariance" in bullet_ids or "pb_11_gnc_sensor_control_separation" in bullet_ids
