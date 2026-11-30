"""Tests for the per-run estimation pipeline."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aind_flatfield_correction.core.basicpy import cli, estimate, tiles
from aind_flatfield_correction.core.basicpy.config import (
    BASIC_CONFIG,
    baseline_params,
)
from aind_flatfield_correction.core.basicpy.tiles import FitStack, TileRecord

TILE_NAMES = [
    f"Tile_X_{i:04d}_Y_0000_Z_0000_ch_405.ome.zarr" for i in range(4)
]


def _plausible(height=8, width=8, span=0.5):
    """
    Build a flatfield that clears the guard.

    Parameters
    ----------
    height : int, optional
        Plane height, by default 8.
    width : int, optional
        Plane width, by default 8.
    span : float, optional
        Peak-to-peak width around 1.0, by default 0.5.

    Returns
    -------
    np.ndarray
        A ramp flatfield of the requested span.
    """
    ramp = np.linspace(1.0 - span / 2, 1.0 + span / 2, height * width)
    return ramp.reshape(height, width).astype(np.float32)


def _stack(n_tiles=4, planes=2, size=8):
    """
    Build a small fitting stack with index-keyed spans.

    Parameters
    ----------
    n_tiles : int, optional
        Number of tiles, by default 4.
    planes : int, optional
        Planes per tile, by default 2.
    size : int, optional
        Plane height and width, by default 8.

    Returns
    -------
    FitStack
        A stack of constant planes above a pedestal.
    """
    slices = np.full((n_tiles * planes, size, size), 190.0, dtype=np.float32)
    offsets = {
        index: (index * planes, (index + 1) * planes)
        for index in range(n_tiles)
    }
    manifest = tuple(
        TileRecord(
            name=TILE_NAMES[index],
            shape=(10, size, size),
            z_indices=tuple(range(planes)),
            mean=190.0,
            padded=False,
        )
        for index in range(n_tiles)
    )
    return FitStack(slices, offsets, planes, size, size, manifest)


def _concentrated_stack():
    """
    Build a stack of dim planes with one bright, concentrated plane.

    Returns
    -------
    FitStack
        Four tiles of two 8 x 8 planes above a pedestal of 90; the second
        plane of the first tile holds one very bright 3 x 3 region.
    """
    stack = _stack()
    slices = np.full(stack.slices.shape, 100.0, dtype=np.float32)
    slices[1, 2:5, 2:5] = 1090.0
    return stack._replace(slices=slices)


def _args(**overrides):
    """
    Parse a default argument set with overrides applied.

    Parameters
    ----------
    **overrides : Any
        Attributes to set on the parsed namespace.

    Returns
    -------
    argparse.Namespace
        The parsed and patched arguments.
    """
    args = cli.build_parser().parse_args(["/data/ch_405"])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class TestPrefitChecks(unittest.TestCase):
    """The two conditions found to decide whether a flatfield is valid."""

    def _checks(self, signal, dark_plane, slices=None):
        """
        Run the checks on a uniform stack, or on the given planes.

        Parameters
        ----------
        signal : float
            Value of every pixel of the uniform stack.
        dark_plane : np.ndarray
            Darkfield plane that was subtracted.
        slices : np.ndarray or None, optional
            Planes to check instead of the uniform stack.

        Returns
        -------
        dict
            The checks.
        """
        if slices is None:
            slices = np.full((20, 8, 8), signal, dtype=np.float32)
        return estimate.prefit_checks(
            slices, dark_plane, tiles.plane_scores(slices)
        )

    def test_a_dim_channel_with_a_scalar_darkfield(self):
        """The camera pattern a scalar leaves is a large part of 5 counts."""
        checks = self._checks(5.0, np.full((8, 8), 90.0))
        self.assertFalse(checks["per_pixel_darkfield"])
        self.assertIsNone(checks["dark_error_ratio"])
        self.assertEqual(len(checks["warnings"]), 1)
        self.assertIn("dim channel", checks["warnings"][0])

    def test_a_bright_channel_with_a_scalar_darkfield(self):
        """SmartSPIM-like signal: nothing to warn about."""
        checks = self._checks(150.0, np.full((8, 8), 105.0))
        self.assertEqual(checks["warnings"], [])

    def test_the_darkfield_matters_when_its_error_is_large(self):
        """A per-pixel darkfield 1 count from a scalar, against 5 counts."""
        dark = 90.0 + np.tile([-1.0, 1.0], (8, 4))
        checks = self._checks(5.0, dark)
        self.assertTrue(checks["per_pixel_darkfield"])
        self.assertAlmostEqual(checks["dark_error_std"], 1.0)
        self.assertAlmostEqual(checks["dark_error_ratio"], 0.2)
        self.assertIn("the darkfield matters", checks["warnings"][0])

    def test_a_small_darkfield_error_is_fine(self):
        """The same darkfield against 150 counts of signal."""
        dark = 90.0 + np.tile([-1.0, 1.0], (8, 4))
        checks = self._checks(150.0, dark)
        self.assertLess(checks["dark_error_ratio"], 0.10)
        self.assertEqual(checks["warnings"], [])

    def test_no_signal_above_the_darkfield(self):
        """Nothing to fit a flatfield on."""
        checks = self._checks(0.0, np.full((8, 8), 90.0))
        self.assertIsNone(checks["dark_error_ratio"])
        self.assertEqual(
            checks["warnings"],
            ["no signal above the darkfield in the fit planes"],
        )

    def test_the_darkfield_matters_for_a_dim_channel(self):
        """A scalar darkfield under 5 counts of signal."""
        self.assertTrue(
            self._checks(5.0, np.full((8, 8), 90.0))["dark_matters"]
        )

    def test_the_darkfield_matters_for_a_large_darkfield_error(self):
        """A per-pixel darkfield 20% of the signal from a scalar."""
        dark = 90.0 + np.tile([-1.0, 1.0], (8, 4))
        self.assertTrue(self._checks(5.0, dark)["dark_matters"])

    def test_the_darkfield_does_not_matter_for_a_bright_channel(self):
        """Scalar or per-pixel, 150 counts of signal is enough."""
        dark = 90.0 + np.tile([-1.0, 1.0], (8, 4))
        self.assertFalse(self._checks(150.0, dark)["dark_matters"])
        self.assertFalse(
            self._checks(150.0, np.full((8, 8), 105.0))["dark_matters"]
        )

    def test_the_darkfield_does_not_matter_without_signal(self):
        """No signal is its own warning: nothing to fit a flatfield on."""
        self.assertFalse(
            self._checks(0.0, np.full((8, 8), 90.0))["dark_matters"]
        )

    def test_concentrated_signal(self):
        """A few planes with one bright region hold most of the objective."""
        slices = np.full((40, 8, 8), 150.0, dtype=np.float32)
        slices[:2, 2:5, 2:5] = 1e5
        checks = self._checks(None, np.full((8, 8), 105.0), slices)
        self.assertGreater(checks["plane_concentration"]["top_share"], 0.45)
        self.assertLess(checks["concentrated_fraction"], 0.10)
        self.assertTrue(checks["concentrated_signal"])
        self.assertEqual(checks["bright_planes"], 2)
        self.assertEqual(checks["concentrated_share_of_bright"], 1.0)
        self.assertIn("--drop-concentrated-planes", checks["warnings"][-1])

    def test_many_concentrated_planes(self):
        """A third of the planes affected: the top-plane share stays low."""
        slices = np.full((40, 8, 8), 150.0, dtype=np.float32)
        slices[:12, 2:5, 2:5] = 1e4
        checks = self._checks(None, np.full((8, 8), 105.0), slices)
        self.assertLess(checks["plane_concentration"]["top_share"], 0.45)
        self.assertEqual(checks["concentrated_planes"], 12)
        self.assertAlmostEqual(checks["concentrated_fraction"], 0.3)
        self.assertTrue(checks["concentrated_signal"])
        self.assertIn("concentrated signal", checks["warnings"][-1])

    def test_bright_planes_with_diffuse_tissue(self):
        """Bright everywhere is not concentrated: nothing to warn about."""
        slices = np.full((40, 8, 8), 150.0, dtype=np.float32)
        slices[:12] = 1500.0
        checks = self._checks(None, np.full((8, 8), 105.0), slices)
        self.assertEqual(checks["concentrated_planes"], 0)
        self.assertFalse(checks["concentrated_signal"])
        self.assertEqual(checks["warnings"], [])

    def test_no_bright_planes(self):
        """The share of concentrated bright planes is then zero."""
        checks = self._checks(150.0, np.full((8, 8), 105.0))
        self.assertEqual(checks["bright_planes"], 0)
        self.assertEqual(checks["concentrated_share_of_bright"], 0.0)


class TestSelectParameters(unittest.TestCase):
    """Choosing the smoothness for the final fit."""

    def test_skips_the_search_on_request(self):
        """--skip-search uses the known-good parameters directly."""
        params, report, confirm = estimate.select_parameters(
            np.ones((4, 4, 4), dtype=np.float32),
            {0: (0, 4)},
            _args(skip_search=True),
            BASIC_CONFIG,
        )
        self.assertEqual(params, baseline_params(BASIC_CONFIG))
        self.assertEqual(report["reason"], "skip_search_flag")
        self.assertIsNone(confirm)

    def test_skip_search_fits_a_supplied_smoothness(self):
        """--basic-config is how a hand-tuned value is provided."""
        config = {**BASIC_CONFIG, "smoothness_flatfield": 2.5}
        params, _, _ = estimate.select_parameters(
            np.ones((4, 4, 4), dtype=np.float32),
            {0: (0, 4)},
            _args(skip_search=True),
            config,
        )
        self.assertEqual(params, {"smoothness_flatfield": 2.5})

    def test_does_not_confirm_a_baseline_win(self):
        """There is nothing to confirm if the incumbent won."""
        report = {"chose_baseline": True}
        with patch.object(
            estimate,
            "parallel_autotune",
            return_value=(baseline_params(BASIC_CONFIG), report),
        ):
            with patch.object(
                estimate, "confirm_against_baseline"
            ) as confirmer:
                _, _, confirm = estimate.select_parameters(
                    np.ones((4, 4, 4), dtype=np.float32),
                    {0: (0, 4)},
                    _args(),
                    BASIC_CONFIG,
                )
        confirmer.assert_not_called()
        self.assertIsNone(confirm)

    def test_confirms_a_winner_at_scale(self):
        """A win on ~150 slices must hold up on thousands."""
        winner = {"smoothness_flatfield": 0.01}
        with patch.object(
            estimate,
            "parallel_autotune",
            return_value=(winner, {"chose_baseline": False}),
        ):
            with patch.object(
                estimate,
                "confirm_against_baseline",
                return_value=(winner, {"held_up": True}),
            ) as confirmer:
                params, _, confirm = estimate.select_parameters(
                    np.ones((4, 4, 4), dtype=np.float32),
                    {0: (0, 4)},
                    _args(),
                    BASIC_CONFIG,
                )
        confirmer.assert_called_once()
        self.assertEqual(params, winner)
        self.assertTrue(confirm["held_up"])

    def test_confirmation_can_be_disabled(self):
        """--n-confirm 0 skips the second opinion."""
        winner = {"smoothness_flatfield": 0.01}
        with patch.object(
            estimate,
            "parallel_autotune",
            return_value=(winner, {"chose_baseline": False}),
        ):
            with patch.object(
                estimate, "confirm_against_baseline"
            ) as confirmer:
                _, _, confirm = estimate.select_parameters(
                    np.ones((4, 4, 4), dtype=np.float32),
                    {0: (0, 4)},
                    _args(n_confirm=0),
                    BASIC_CONFIG,
                )
        confirmer.assert_not_called()
        self.assertIsNone(confirm)


class TestRunFit(unittest.TestCase):
    """Dispatching to the requested estimator."""

    def test_dispatches_to_the_joint_fit(self):
        """The default fits every gathered plane at once."""
        stack = _stack()
        with patch.object(
            estimate,
            "estimate_joint",
            return_value=(_plausible(), np.zeros((8, 8)), None),
        ) as joint:
            estimate._run_fit(stack.slices, stack, "fit", {})
        joint.assert_called_once()

    def test_dispatches_to_the_per_z_median(self):
        """The per-Z estimator needs the spans and the plane count."""
        stack = _stack()
        with patch.object(
            estimate,
            "estimate_per_z_median",
            return_value=(_plausible(), np.zeros((8, 8)), 2),
        ) as per_z:
            estimate._run_fit(stack.slices, stack, "per-z-median", {})
        per_z.assert_called_once_with(
            stack.slices, stack.z_offsets, stack.n_planes, {}
        )


class TestFitWithGuard(unittest.TestCase):
    """The final fit and its fallback."""

    def test_accepts_a_plausible_fit(self):
        """No refit when the guard is happy."""
        stack = _stack()
        with patch.object(
            estimate,
            "_run_fit",
            return_value=(_plausible(), np.zeros((8, 8)), None),
        ) as runner:
            result = estimate.fit_with_guard(
                stack.slices,
                stack,
                "fit",
                {"smoothness_flatfield": 0.5},
                None,
                BASIC_CONFIG,
            )
        self.assertEqual(runner.call_count, 1)
        self.assertTrue(result.ok)
        self.assertEqual(result.params, {"smoothness_flatfield": 0.5})

    def test_refits_with_manual_params_after_a_bad_fit(self):
        """The known-good parameters are the safety net."""
        stack = _stack()
        outcomes = [
            (np.ones((8, 8)), np.zeros((8, 8)), None),
            (_plausible(), np.zeros((8, 8)), None),
        ]
        with patch.object(estimate, "_run_fit", side_effect=outcomes):
            result = estimate.fit_with_guard(
                stack.slices,
                stack,
                "fit",
                {"smoothness_flatfield": 0.5},
                None,
                BASIC_CONFIG,
            )
        self.assertTrue(result.ok)
        self.assertEqual(result.params, baseline_params(BASIC_CONFIG))

    def test_refits_with_a_supplied_smoothness(self):
        """The fallback is the configured value, not the built-in 1.0."""
        stack = _stack()
        config = {**BASIC_CONFIG, "smoothness_flatfield": 2.5}
        outcomes = [
            (np.ones((8, 8)), np.zeros((8, 8)), None),
            (_plausible(), np.zeros((8, 8)), None),
        ]
        with patch.object(estimate, "_run_fit", side_effect=outcomes):
            result = estimate.fit_with_guard(
                stack.slices,
                stack,
                "fit",
                {"smoothness_flatfield": 0.5},
                None,
                config,
            )
        self.assertEqual(result.params, {"smoothness_flatfield": 2.5})

    def test_does_not_refit_what_the_manual_params_produced(self):
        """Refitting the same parameters would give the same field."""
        stack = _stack()
        with patch.object(
            estimate,
            "_run_fit",
            return_value=(np.ones((8, 8)), np.zeros((8, 8)), None),
        ) as runner:
            result = estimate.fit_with_guard(
                stack.slices,
                stack,
                "fit",
                baseline_params(BASIC_CONFIG),
                None,
                BASIC_CONFIG,
            )
        self.assertEqual(runner.call_count, 1)
        self.assertFalse(result.ok)

    def test_records_a_flatfield_that_stays_suspicious(self):
        """The sidecar has to say so, since nothing else will."""
        stack = _stack()
        bad = (np.ones((8, 8)), np.zeros((8, 8)), None)
        with patch.object(estimate, "_run_fit", side_effect=[bad, bad]):
            result = estimate.fit_with_guard(
                stack.slices,
                stack,
                "fit",
                {"smoothness_flatfield": 0.5},
                None,
                BASIC_CONFIG,
            )
        self.assertFalse(result.ok)
        self.assertTrue(result.reasons)


class TestApplyFlatfieldScaling(unittest.TestCase):
    """Rescaling the accepted flatfield after the guard."""

    def _result(self, flatfield):
        """
        Build a fit result around a given flatfield.

        Parameters
        ----------
        flatfield : np.ndarray
            The flatfield the result carries.

        Returns
        -------
        estimate.FitResult
            A result with the guard's stats of the mean-1 field.
        """
        return estimate.FitResult(
            flatfield,
            np.zeros(flatfield.shape),
            None,
            baseline_params(BASIC_CONFIG),
            True,
            {"mean": 1.0},
            [],
        )

    def test_rescales_the_flatfield(self):
        """The saved field's percentile is 1; the guard's stats stay."""
        flat = _plausible()
        result, record = estimate.apply_flatfield_scaling(
            self._result(flat), _args()
        )
        self.assertTrue(record["applied"])
        self.assertAlmostEqual(
            record["scale"], float(np.percentile(flat, 99.9)), places=6
        )
        self.assertAlmostEqual(
            float(np.percentile(result.flatfield, 99.9)), 1.0, places=5
        )
        self.assertEqual(result.stats, {"mean": 1.0})

    def test_honours_the_requested_percentile(self):
        """--scale-percentile picks which value becomes 1."""
        result, record = estimate.apply_flatfield_scaling(
            self._result(_plausible()), _args(scale_percentile=100.0)
        )
        self.assertAlmostEqual(float(result.flatfield.max()), 1.0, places=6)
        self.assertEqual(record["percentile"], 100.0)

    def test_leaves_the_field_alone_when_disabled(self):
        """--no-scale-flatfield restores the mean-1 output."""
        flat = _plausible()
        result, record = estimate.apply_flatfield_scaling(
            self._result(flat), _args(scale_flatfield=False)
        )
        self.assertIs(result.flatfield, flat)
        self.assertEqual(
            record, {"applied": False, "reason": "--no-scale-flatfield"}
        )

    def test_keeps_an_unscalable_field_rather_than_failing(self):
        """A broken field is already suspicious; the run still finishes."""
        flat = _plausible()
        flat[0, 0] = np.nan
        result, record = estimate.apply_flatfield_scaling(
            self._result(flat), _args()
        )
        self.assertIs(result.flatfield, flat)
        self.assertFalse(record["applied"])
        self.assertIn("cannot be scaled", record["reason"])


class TestWriteProducts(unittest.TestCase):
    """Saving the arrays and the figures."""

    def _result(self):
        """
        Build a passing fit result.

        Returns
        -------
        estimate.FitResult
            A plausible result with no guard complaints.
        """
        return estimate.FitResult(
            _plausible(),
            np.zeros((8, 8)),
            None,
            baseline_params(BASIC_CONFIG),
            True,
            {},
            [],
        )

    def test_saves_the_flatfield_and_the_pedestal(self):
        """The saved darkfield is the pedestal, not BaSiC's zeros."""
        stack = _stack()
        dark = np.full((8, 8), 90.0, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            estimate._write_products(
                "ch_405",
                out,
                self._result(),
                dark,
                stack,
                TILE_NAMES,
                _args(validate=False),
            )
            saved = np.load(out / "darkfield_ch_405.npy")
            self.assertTrue((out / "flatfield_ch_405.npy").exists())
        self.assertTrue(np.all(saved == 90.0))

    def test_skips_the_figures_without_validate(self):
        """Figures cost matplotlib and a lot of wall clock."""
        stack = _stack()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(estimate, "save_validation_figures") as plotter:
                validation = estimate._write_products(
                    "ch_405",
                    Path(tmp),
                    self._result(),
                    np.zeros((8, 8), dtype=np.float32),
                    stack,
                    TILE_NAMES,
                    _args(validate=False),
                )
        plotter.assert_not_called()
        self.assertIsNone(validation)

    def test_writes_the_figures_with_validate(self):
        """--validate is the acceptance gate."""
        stack = _stack()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(
                estimate,
                "save_validation_figures",
                return_value={"cv_x_before": 9.0},
            ) as plotter:
                validation = estimate._write_products(
                    "ch_405",
                    Path(tmp),
                    self._result(),
                    np.zeros((8, 8), dtype=np.float32),
                    stack,
                    TILE_NAMES,
                    _args(validate=True, validate_tiles=2),
                )
        plotter.assert_called_once()
        self.assertEqual(validation["cv_x_before"], 9.0)


class TestEstimateDataset(unittest.TestCase):
    """One run, one flatfield."""

    def _run(
        self,
        tmp,
        stack=None,
        dark=90.0,
        darkmap=None,
        darkmap_warnings=(),
        fit_error=None,
        **overrides,
    ):
        """
        Run the estimation with the loader and fit patched out.

        Parameters
        ----------
        tmp : str
            Output folder.
        stack : FitStack or None, optional
            Stack the loader returns, by default :func:`_stack`.
        dark : float, optional
            Scalar darkfield supplied to the run, by default 90.
        darkmap : np.ndarray or None, optional
            Darkfield the patched :func:`darkmap.build_darkmap` returns,
            by default a flat plane of 90 with a faint pattern.
        darkmap_warnings : tuple of str, optional
            Warnings of the darkmap's own checks, by default none, so the
            rebuilt darkfield passes.
        fit_error : Exception or None, optional
            Raised by the patched fit instead of returning, by default
            None.
        **overrides : Any
            Argument overrides.

        Returns
        -------
        dict
            The sidecar that was written.
        """
        args = _args(
            **{
                "skip_search": True,
                "validate": False,
                "darkfield_value": dark,
                **overrides,
            }
        )
        stack = _stack() if stack is None else stack
        if darkmap is None:
            darkmap = 90.0 + 0.01 * np.tile([-1.0, 1.0], (8, 4))
        self.darkmap_builder = patch.object(
            estimate,
            "build_darkmap",
            return_value=(
                darkmap.astype(np.float32),
                {"warnings": list(darkmap_warnings)},
            ),
        ).start()
        self.addCleanup(patch.stopall)
        with patch.object(estimate, "load_fit_stack", return_value=stack):
            with patch.object(
                estimate,
                "_run_fit",
                return_value=(_plausible(), np.zeros((8, 8)), None),
                side_effect=fit_error,
            ):
                with patch.object(
                    estimate, "probe_plane_shape", return_value=(32, 32)
                ):
                    return estimate.estimate_dataset(
                        "ch_405",
                        TILE_NAMES,
                        dark,
                        args,
                        Path(tmp),
                        dict(BASIC_CONFIG),
                        {"package_version": "1.0.0"},
                    )

    def test_writes_the_products(self):
        """Both fields, their full-resolution twins, and the sidecar."""
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp)
            written = sorted(path.name for path in Path(tmp).iterdir())
        self.assertEqual(
            written,
            [
                "darkfield_ch_405.npy",
                "darkfield_ch_405_level0.npy",
                "darkfield_ch_405_level0.png",
                "flatfield_ch_405.json",
                "flatfield_ch_405.npy",
                "flatfield_ch_405_level0.npy",
                "flatfield_ch_405_level0.png",
                "metadata",
            ],
        )

    def test_upsamples_a_scalar_pedestal_to_a_constant_plane(self):
        """A scalar needs filling at the destination extent, not resizing."""
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp)
            dark = np.load(Path(tmp) / "darkfield_ch_405_level0.npy")
        self.assertEqual(dark.shape, (32, 32))
        self.assertTrue(np.all(dark == 90.0))

    def test_upsampling_can_be_turned_off(self):
        """--no-upsample leaves only the estimation level."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp, upsample=False)
            written = [path.name for path in Path(tmp).iterdir()]
        self.assertNotIn("flatfield_ch_405_level0.npy", written)
        self.assertNotIn("darkfield_ch_405_level0.npy", written)
        self.assertIsNone(sidecar["upsampled"])

    def test_the_sidecar_records_the_upsampling(self):
        """Which level the full-resolution fields belong to."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp)
        upsampled = sidecar["upsampled"]
        self.assertEqual(upsampled["level"], "0")
        self.assertEqual(upsampled["shape"], [32, 32])
        self.assertEqual(upsampled["scale_factor"], 4.0)
        self.assertEqual(upsampled["probed_tile"], TILE_NAMES[0])
        self.assertTrue(
            upsampled["flatfield_path"].endswith("flatfield_ch_405_level0.npy")
        )
        self.assertTrue(
            upsampled["darkfield_path"].endswith("darkfield_ch_405_level0.npy")
        )

    def test_the_sidecar_records_the_provenance(self):
        """The tile names are not recoverable from anything else."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp)
            on_disk = json.loads(
                (Path(tmp) / "flatfield_ch_405.json").read_text()
            )
        self.assertEqual(sidecar["label"], "ch_405")
        self.assertEqual(on_disk["tiles"], TILE_NAMES)
        self.assertEqual(on_disk["n_tiles"], 4)
        self.assertEqual(on_disk["base_path"], "/data/ch_405")
        self.assertFalse(on_disk["suspicious"])

    def test_the_sidecar_records_the_darkfield_used(self):
        """A flatfield is only valid for the pedestal it was fitted on."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp)
        self.assertEqual(sidecar["darkfield_value"], 90.0)
        self.assertEqual(sidecar["darkfield_mean"], 90.0)
        self.assertEqual(sidecar["pedestal"]["median_raw"], 190.0)

    def test_writes_the_tile_manifest(self):
        """One record per tile, in the metadata folder."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp)
            manifest = json.loads(
                (Path(tmp) / "metadata" / "tiles_ch_405.json").read_text()
            )
        self.assertEqual(len(manifest), len(TILE_NAMES))
        self.assertEqual(
            sidecar["metadata_files"]["tile_manifest"],
            "metadata/tiles_ch_405.json",
        )

    def test_the_sidecar_summarizes_the_stack(self):
        """Extent, plane counts and intensity range of what was fitted."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp)
        summary = sidecar["stack"]
        self.assertEqual((summary["height"], summary["width"]), (8, 8))
        self.assertEqual(summary["n_images"], 8)
        self.assertEqual(summary["median"], 190.0)
        self.assertEqual(summary["n_padded_tiles"], 0)

    def test_the_sidecar_carries_the_provenance(self):
        """Passed in by main, recorded verbatim."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp)
        self.assertEqual(sidecar["provenance"]["package_version"], "1.0.0")

    def test_the_sidecar_is_json_serializable(self):
        """numpy scalars would otherwise break the dump."""
        with tempfile.TemporaryDirectory() as tmp:
            self._run(tmp)
            json.loads((Path(tmp) / "flatfield_ch_405.json").read_text())

    def test_saves_the_scaled_flatfield_at_both_levels(self):
        """One factor for both files, so they stay each other's twin."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp)
            estimated = np.load(Path(tmp) / "flatfield_ch_405.npy")
            upsampled = np.load(Path(tmp) / "flatfield_ch_405_level0.npy")
        scale = float(np.percentile(_plausible(), 99.9))
        np.testing.assert_allclose(estimated, _plausible() / scale, rtol=1e-6)
        self.assertAlmostEqual(
            float(upsampled.max()), float(estimated.max()), places=5
        )
        self.assertTrue(sidecar["scaling"]["applied"])
        self.assertAlmostEqual(sidecar["scaling"]["scale"], scale, places=6)

    def test_the_guard_stats_describe_the_mean_one_field(self):
        """The thresholds were calibrated on basicpy's normalization."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp)
        self.assertAlmostEqual(sidecar["flatfield_stats"]["mean"], 1.0, 5)

    def test_saves_the_mean_one_field_when_scaling_is_off(self):
        """--no-scale-flatfield writes what basicpy fitted."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp, scale_flatfield=False)
            estimated = np.load(Path(tmp) / "flatfield_ch_405.npy")
        np.testing.assert_array_equal(estimated, _plausible())
        self.assertFalse(sidecar["scaling"]["applied"])

    def test_the_sidecar_records_the_prefit_checks(self):
        """Measured before the fit, recorded whatever the outcome."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp)
        checks = sidecar["checks"]
        self.assertEqual(checks["signal"], 100.0)
        self.assertFalse(checks["per_pixel_darkfield"])
        self.assertIn("top_share", checks["plane_concentration"])
        self.assertEqual(checks["warnings"], [])
        self.assertFalse(checks["concentrated_signal"])
        self.assertEqual(
            sidecar["plane_filter"], {"enabled": False, "applied": False}
        )

    def test_the_plane_filter_drops_the_concentrated_plane(self):
        """Asked for, and the check found concentrated signal."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(
                tmp, stack=_concentrated_stack(), drop_concentrated_planes=True
            )
            manifest = json.loads(
                (Path(tmp) / "metadata" / "tiles_ch_405.json").read_text()
            )
        self.assertTrue(sidecar["checks"]["concentrated_signal"])
        self.assertTrue(sidecar["plane_filter"]["enabled"])
        self.assertTrue(sidecar["plane_filter"]["applied"])
        self.assertEqual(sidecar["plane_filter"]["n_dropped"], 1)
        self.assertEqual(
            sidecar["plane_filter"]["dropped_per_tile"], {TILE_NAMES[0]: 1}
        )
        self.assertEqual(sidecar["n_fit_images"], 7)
        self.assertEqual(manifest[0]["z_indices"], [0])

    def test_without_the_filter_the_concentrated_plane_is_fitted(self):
        """The check warns, but the default keeps every plane."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp, stack=_concentrated_stack())
        self.assertTrue(sidecar["checks"]["concentrated_signal"])
        self.assertTrue(
            any(
                "concentrated signal" in warning
                for warning in sidecar["checks"]["warnings"]
            )
        )
        self.assertEqual(sidecar["n_fit_images"], 8)
        self.assertEqual(
            sidecar["plane_filter"], {"enabled": False, "applied": False}
        )

    def test_the_filter_keeps_every_plane_of_a_healthy_stack(self):
        """On, but nothing to drop: the check found no concentrated signal."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp, drop_concentrated_planes=True)
        self.assertFalse(sidecar["checks"]["concentrated_signal"])
        self.assertEqual(sidecar["n_fit_images"], 8)
        self.assertTrue(sidecar["plane_filter"]["enabled"])
        self.assertFalse(sidecar["plane_filter"]["applied"])
        self.assertIn(
            "no concentrated signal", sidecar["plane_filter"]["reason"]
        )

    def test_the_darkmap_is_off_by_default(self):
        """A dim channel only warns unless the darkmap is asked for."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp, dark=185.0)
        self.assertTrue(sidecar["checks"]["dark_matters"])
        self.assertEqual(
            sidecar["darkmap"], {"enabled": False, "applied": False}
        )
        self.darkmap_builder.assert_not_called()

    def test_the_darkmap_keeps_a_darkfield_that_does_not_matter(self):
        """On, but 100 counts above a scalar darkfield is enough."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp, darkmap_when_dark_matters=True)
        self.assertFalse(sidecar["checks"]["dark_matters"])
        self.assertTrue(sidecar["darkmap"]["enabled"])
        self.assertFalse(sidecar["darkmap"]["applied"])
        self.assertIn("does not matter", sidecar["darkmap"]["reason"])
        self.assertEqual(sidecar["darkfield_mean"], 90.0)
        self.darkmap_builder.assert_not_called()

    def test_the_darkmap_replaces_a_darkfield_that_matters(self):
        """A dim channel: the darkfield is rebuilt and the checks rerun."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(
                tmp,
                dark=185.0,
                darkmap_when_dark_matters=True,
                darkmap_n_tiles=6,
            )
            saved_dark = np.load(Path(tmp) / "darkfield_ch_405.npy")
            saved_full = np.load(Path(tmp) / "darkfield_ch_405_level0.npy")
        self.darkmap_builder.assert_called_once_with(
            "/data/ch_405", TILE_NAMES, 3, 6
        )
        record = sidecar["darkmap"]
        self.assertTrue(record["applied"])
        self.assertTrue(record["checks_before"]["dark_matters"])
        self.assertEqual(record["report"], {"warnings": []})
        self.assertFalse(sidecar["checks"]["dark_matters"])
        self.assertTrue(sidecar["checks"]["per_pixel_darkfield"])
        self.assertAlmostEqual(sidecar["checks"]["signal"], 100.0, 3)
        self.assertAlmostEqual(sidecar["darkfield_mean"], 90.0, 4)
        self.assertAlmostEqual(float(saved_dark.mean()), 90.0, 4)
        self.assertAlmostEqual(float(saved_full.mean()), 90.0, 3)

    def test_a_passing_darkmap_is_used_and_the_supplied_one_failed(self):
        """Saved under the usual names; the supplied one with _failed."""
        darkmap = np.full((32, 32), 90.0)
        darkmap[:, 16:] += 4.0
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(
                tmp,
                dark=185.0,
                darkmap=darkmap,
                darkmap_when_dark_matters=True,
                upsample=False,
            )
            out = Path(tmp)
            used = np.load(out / "darkfield_ch_405.npy")
            used_full = np.load(out / "darkfield_ch_405_level0.npy")
            failed = np.load(out / "darkfield_ch_405_failed.npy")
            failed_full = np.load(out / "darkfield_ch_405_failed_level0.npy")
            previews = all(
                (out / name).exists()
                for name in (
                    "darkfield_ch_405.png",
                    "darkfield_ch_405_level0.png",
                    "darkfield_ch_405_failed.png",
                    "darkfield_ch_405_failed_level0.png",
                )
            )
        record = sidecar["darkmap"]
        self.assertTrue(record["applied"])
        self.assertTrue(record["passed"])
        self.assertEqual(record["used"]["source"], "darkmap")
        self.assertEqual(record["failed"]["source"], "supplied")
        self.assertIn("darkfield matters", record["failed"]["reason"])
        self.assertEqual(
            Path(record["used"]["level0_path"]).name,
            "darkfield_ch_405_level0.npy",
        )
        self.assertEqual(
            Path(record["failed"]["path"]).name, "darkfield_ch_405_failed.npy"
        )
        expected = np.full((8, 8), 90.0)
        expected[:, 4:] += 4.0
        np.testing.assert_allclose(used, expected)
        np.testing.assert_allclose(used_full, darkmap)
        np.testing.assert_allclose(failed, np.full((8, 8), 185.0))
        np.testing.assert_allclose(failed_full, np.full((32, 32), 185.0))
        self.assertTrue(previews)

    def test_a_failing_darkmap_is_set_aside_and_the_supplied_one_kept(self):
        """Its own checks warn: the run goes on with the supplied one."""
        darkmap = np.full((32, 32), 80.0)
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(
                tmp,
                dark=185.0,
                darkmap=darkmap,
                darkmap_warnings=["the dark planes contain light"],
                darkmap_when_dark_matters=True,
            )
            out = Path(tmp)
            used = np.load(out / "darkfield_ch_405.npy")
            used_full = np.load(out / "darkfield_ch_405_level0.npy")
            failed = np.load(out / "darkfield_ch_405_failed.npy")
            failed_full = np.load(out / "darkfield_ch_405_failed_level0.npy")
            previews = all(
                (out / name).exists()
                for name in (
                    "darkfield_ch_405_failed.png",
                    "darkfield_ch_405_failed_level0.png",
                )
            )
        np.testing.assert_allclose(failed, np.full((8, 8), 80.0))
        self.assertTrue(previews)
        record = sidecar["darkmap"]
        self.assertFalse(record["applied"])
        self.assertFalse(record["passed"])
        self.assertIn("the dark planes contain light", record["reason"])
        self.assertEqual(record["used"]["source"], "supplied")
        self.assertEqual(record["failed"]["source"], "darkmap")
        before = dict(record["checks_before"], warnings=None)
        self.assertEqual(before, dict(sidecar["checks"], warnings=None))
        self.assertAlmostEqual(sidecar["checks"]["signal"], 5.0, 3)
        warning = sidecar["checks"]["warnings"][0]
        self.assertIn("failed its checks", warning)
        self.assertNotIn("--darkmap-when-dark-matters", warning)
        np.testing.assert_allclose(used, np.full((8, 8), 185.0))
        np.testing.assert_allclose(used_full, np.full((32, 32), 185.0))
        np.testing.assert_allclose(failed_full, darkmap)

    def test_both_darkfields_are_saved_before_the_fit(self):
        """Kept even when a later step of the run fails."""
        darkmap = np.full((32, 32), 90.0)
        darkmap[:, 16:] += 4.0
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                self._run(
                    tmp,
                    dark=185.0,
                    darkmap=darkmap,
                    darkmap_when_dark_matters=True,
                    fit_error=RuntimeError("fit failed"),
                )
            out = Path(tmp)
            used = np.load(out / "darkfield_ch_405.npy")
            used_full = np.load(out / "darkfield_ch_405_level0.npy")
            failed = np.load(out / "darkfield_ch_405_failed.npy")
            failed_full = np.load(out / "darkfield_ch_405_failed_level0.npy")
            self.assertFalse((out / "flatfield_ch_405.npy").exists())
        expected = np.full((8, 8), 90.0)
        expected[:, 4:] += 4.0
        np.testing.assert_allclose(used, expected)
        np.testing.assert_allclose(used_full, darkmap)
        np.testing.assert_allclose(failed, np.full((8, 8), 185.0))
        np.testing.assert_allclose(failed_full, np.full((32, 32), 185.0))

    def test_an_error_building_the_darkmap_ends_the_run(self):
        """The supplied darkfield is not silently kept."""
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(
                estimate,
                "build_darkmap",
                side_effect=RuntimeError("tile unreadable"),
            ):
                with patch.object(
                    estimate, "load_fit_stack", return_value=_stack()
                ):
                    with self.assertRaises(RuntimeError):
                        estimate.estimate_dataset(
                            "ch_405",
                            TILE_NAMES,
                            185.0,
                            _args(
                                skip_search=True,
                                darkmap_when_dark_matters=True,
                            ),
                            Path(tmp),
                            dict(BASIC_CONFIG),
                            {},
                        )
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_a_supplied_per_pixel_darkfield_that_matters_is_replaced(self):
        """Recorded dark frames too: set aside as the failed one."""
        supplied = 185.0 + 2.0 * np.tile([-1.0, 1.0], (8, 4))
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(
                tmp,
                dark=supplied,
                darkfield_image="dark_frames.npy",
                darkmap_when_dark_matters=True,
            )
            failed = np.load(Path(tmp) / "darkfield_ch_405_failed.npy")
        before = sidecar["darkmap"]["checks_before"]
        self.assertTrue(before["per_pixel_darkfield"])
        self.assertTrue(before["dark_matters"])
        self.assertIn("the darkfield matters", before["warnings"][0])
        self.assertTrue(sidecar["darkmap"]["applied"])
        self.assertEqual(sidecar["darkmap"]["failed"]["source"], "supplied")
        np.testing.assert_allclose(failed, supplied)

    def test_a_flat_rebuilt_darkfield_does_not_ask_for_the_flag(self):
        """Dim above a flat rebuilt darkfield: recorded frames are needed."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(
                tmp,
                dark=185.0,
                darkmap=np.full((8, 8), 188.0),
                darkmap_when_dark_matters=True,
            )
        self.assertTrue(sidecar["darkmap"]["applied"])
        self.assertFalse(sidecar["checks"]["per_pixel_darkfield"])
        warning = sidecar["checks"]["warnings"][0]
        self.assertIn("dim channel", warning)
        self.assertIn("was rebuilt from the darkest tiles", warning)
        self.assertNotIn("--darkmap-when-dark-matters", warning)

    def test_the_darkmap_works_with_the_per_z_median_method(self):
        """The darkfield choice does not depend on the fitting method."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(
                tmp,
                dark=185.0,
                darkmap_when_dark_matters=True,
                method="per-z-median",
            )
        self.assertEqual(sidecar["method"], "per-z-median")
        self.assertTrue(sidecar["darkmap"]["applied"])

    def test_nothing_is_set_aside_when_no_darkmap_is_built(self):
        """The supplied darkfield is kept: no failed darkfield."""
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(tmp, darkmap_when_dark_matters=True)
            written = [path.name for path in Path(tmp).iterdir()]
        self.assertFalse(any("_failed" in name for name in written))
        self.assertNotIn("failed", sidecar["darkmap"])

    def test_the_full_resolution_darkmap_is_saved_at_both_levels(self):
        """Block-averaged to the estimation level, kept at full size."""
        darkmap = np.full((32, 32), 90.0)
        darkmap[:, 16:] += 4.0
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(
                tmp,
                dark=185.0,
                darkmap=darkmap,
                darkmap_when_dark_matters=True,
            )
            saved_dark = np.load(Path(tmp) / "darkfield_ch_405.npy")
            saved_full = np.load(Path(tmp) / "darkfield_ch_405_level0.npy")
        expected = np.full((8, 8), 90.0)
        expected[:, 4:] += 4.0
        np.testing.assert_allclose(saved_dark, expected)
        np.testing.assert_allclose(saved_full, darkmap)
        self.assertTrue(sidecar["checks"]["per_pixel_darkfield"])

    def test_the_rebuilt_darkfield_warning_does_not_ask_for_the_flag(self):
        """Already rebuilt: the warning says so instead."""
        darkmap = 90.0 + 2.0 * np.tile([-1.0, 1.0], (8, 4))
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(
                tmp,
                stack=_stack()._replace(
                    slices=np.full((8, 8, 8), 95.0, dtype=np.float32)
                ),
                dark=94.0,
                darkmap=darkmap,
                darkmap_when_dark_matters=True,
            )
        self.assertTrue(sidecar["darkmap"]["applied"])
        self.assertTrue(sidecar["checks"]["dark_matters"])
        warning = sidecar["checks"]["warnings"][0]
        self.assertIn("rebuilt from the darkest tiles", warning)
        self.assertNotIn("--darkmap-when-dark-matters", warning)
        self.assertIn(
            "--darkmap-when-dark-matters",
            sidecar["darkmap"]["checks_before"]["warnings"][0],
        )

    def test_the_plane_filter_acts_after_the_darkmap(self):
        """The concentrated-signal gate is decided on the new darkfield."""
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(
                estimate,
                "drop_concentrated_planes",
                wraps=tiles.drop_concentrated_planes,
            ) as dropper:
                sidecar = self._run(
                    tmp,
                    stack=_concentrated_stack(),
                    dark=85.0,
                    darkmap_when_dark_matters=True,
                    drop_concentrated_planes=True,
                )
        # Supplied 85: dim planes 15 counts above it; rebuilt 90: 10.
        self.assertAlmostEqual(
            sidecar["darkmap"]["checks_before"]["signal"], 15.0, 3
        )
        fitted, _, scores = dropper.call_args.args
        self.assertAlmostEqual(float(np.median(scores["mean"])), 10.0, 1)
        self.assertAlmostEqual(float(np.median(fitted)), 10.0, 1)
        self.assertTrue(sidecar["darkmap"]["applied"])
        self.assertTrue(sidecar["checks"]["concentrated_signal"])
        self.assertTrue(sidecar["plane_filter"]["applied"])
        self.assertEqual(sidecar["plane_filter"]["n_dropped"], 1)
        self.assertEqual(sidecar["n_fit_images"], 7)

    def test_the_plane_filter_acts_when_the_darkfield_does_not_matter(self):
        """Both on: a bright channel keeps its darkfield, drops the plane."""
        # 100 counts above the darkfield, with the bright region still
        # above 3x the median plane mean.
        stack = _concentrated_stack()
        slices = stack.slices + 100.0
        slices[1, 2:5, 2:5] = 3090.0
        stack = stack._replace(slices=slices)
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = self._run(
                tmp,
                stack=stack,
                darkmap_when_dark_matters=True,
                drop_concentrated_planes=True,
            )
        self.assertFalse(sidecar["darkmap"]["applied"])
        self.assertTrue(sidecar["checks"]["concentrated_signal"])
        self.assertTrue(sidecar["plane_filter"]["applied"])
        self.assertEqual(sidecar["n_fit_images"], 7)
        self.darkmap_builder.assert_not_called()

    def test_the_figures_show_the_scaled_flatfield(self):
        """They should show what an apply step will actually do."""
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(
                estimate, "save_validation_figures", return_value={}
            ) as plotter:
                self._run(tmp, validate=True)
        shown = plotter.call_args.args[1]
        self.assertAlmostEqual(float(np.percentile(shown, 99.9)), 1.0, 5)


class TestUpsampleToFullResolution(unittest.TestCase):
    """Resampling both fields to the full-resolution extent."""

    def _upsample(self, tmp, dark):
        """
        Upsample against a probed extent of 32x32.

        Parameters
        ----------
        tmp : str
            Output folder.
        dark : np.ndarray or float
            Darkfield as supplied by the caller.

        Returns
        -------
        dict
            The upsampling record.
        """
        with patch.object(
            estimate, "probe_plane_shape", return_value=(32, 32)
        ):
            return estimate.upsample_to_full_resolution(
                "ch_405",
                Path(tmp),
                _plausible(),
                dark,
                TILE_NAMES[0],
                _args(),
            )

    def test_resamples_a_darkfield_image_from_the_original(self):
        """Not from the copy matched to the estimation level.

        A darkfield already at full resolution must come back
        bit-identical; going via the downsampled copy would blur it.
        """
        original = np.linspace(80.0, 100.0, 32 * 32, dtype=np.float32)
        original = original.reshape(32, 32)
        with tempfile.TemporaryDirectory() as tmp:
            self._upsample(tmp, original)
            written = np.load(Path(tmp) / "darkfield_ch_405_level0.npy")
        np.testing.assert_array_equal(written, original)

    def test_resamples_a_low_resolution_darkfield_image(self):
        """A darkfield captured at a coarser extent still scales up."""
        coarse = np.full((8, 8), 95.0, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            self._upsample(tmp, coarse)
            written = np.load(Path(tmp) / "darkfield_ch_405_level0.npy")
        self.assertEqual(written.shape, (32, 32))
        self.assertTrue(np.allclose(written, 95.0))

    def test_reports_the_scale_factor(self):
        """Read from the metadata, not assumed from the level number."""
        with tempfile.TemporaryDirectory() as tmp:
            record = self._upsample(tmp, 90.0)
        self.assertEqual(record["scale_factor"], 4.0)
        self.assertEqual(record["shape"], [32, 32])

    def test_preserves_the_flatfield_value_range(self):
        """Interpolating a gain field must not rescale it."""
        with tempfile.TemporaryDirectory() as tmp:
            self._upsample(tmp, 90.0)
            written = np.load(Path(tmp) / "flatfield_ch_405_level0.npy")
        self.assertAlmostEqual(float(written.min()), 0.75, places=5)
        self.assertAlmostEqual(float(written.max()), 1.25, places=5)
