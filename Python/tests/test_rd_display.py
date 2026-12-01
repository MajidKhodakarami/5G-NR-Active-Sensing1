"""Exercise the RD rendering callback without requiring Qt or radio hardware."""
# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
import ast                                                           # Inspect Python syntax without executing the application.
from pathlib import Path                                             # Path objects simplify portable file and directory operations.
import unittest                                                      # Standard Python regression-test framework.
from unittest.mock import Mock                                       # Replace external hardware or GUI objects with controllable test doubles.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.

# Group regression checks for DisplayTest.
# The test suite protects these behaviors without requiring an interactive GUI.
class DisplayTest(unittest.TestCase):
    # Verify RD title targets plot not container.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_rd_title_targets_plot_not_container(self):
        source = Path(__file__).resolve().parents[1] / 'update_plots.py'
        fn = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'update_sensing_views')
        ns = dict(np=np, config=config, DISPLAY_RANGE_M=(0,500), RANGE_STEP_M=4.88,      # Build a mapping from keys to values.
                  WATERFALL_DB_RANGE=(-60,0), _to_rgb=lambda a,*args: np.zeros((*a.shape,3),np.uint8))
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),ns)
        plot, image, points, check = Mock(), Mock(), Mock(), Mock()
        check.isChecked.return_value=False
        baseline_plot, baseline_image = Mock(), Mock()
        views={'Range–Doppler (D-CLEAN)': (object(),image,points,check,plot), 'Range–Doppler (FFT)':(baseline_plot,baseline_image)}                  # Group the named values into a dictionary for later lookup.
        for nr in (53,104):
            snapshot={'rd':np.zeros((512,nr)), 'rd_tapered':np.zeros((512,nr)), 'frequencies':np.arange(512)*2000/512-1000,      # Group the named values into a dictionary for later lookup.
                      'range_axis_m':np.arange(nr)*4.88, 'clean_iterations':3}
            ns['update_sensing_views'](views,snapshot,'Range–Doppler (D-CLEAN)')
            plot.setTitle.assert_called_with('Waveform-aware Doppler CLEAN (max 3 per range bin)')           # Verify the last callback arguments.
            self.assertEqual(image.setImage.call_args.args[0].shape,(512,nr,3))          # Assert exact equality so an unexpected behavior fails the test.
            ns['update_sensing_views'](views,snapshot,'Range–Doppler (FFT)')
            baseline_plot.setTitle.assert_called_with('Phase-compensated column-wise FFT baseline')          # Verify the last callback arguments.
            image.reset_mock(); baseline_image.reset_mock()          # Clear recorded calls before testing the next interaction.
            ns['update_sensing_views'](views,snapshot,None)
            self.assertEqual(image.setImage.call_args.args[0].shape,(512,nr,3))          # Assert exact equality so an unexpected behavior fails the test.
            self.assertEqual(baseline_image.setImage.call_args.args[0].shape,(512,nr,3))                     # Assert exact equality so an unexpected behavior fails the test.

    # Verify shared manual limits and CFAR floor.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_shared_manual_limits_and_cfar_floor(self):
        source = Path(__file__).resolve().parents[1] / 'update_plots.py'
        fn = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'update_sensing_views')
        rgb = Mock(side_effect=lambda a, low, high: np.zeros((*a.shape,3), np.uint8))    # Use a controllable stand-in that records calls for the test.
        ns = dict(np=np, config=config, DISPLAY_RANGE_M=(0,500), RANGE_STEP_M=4.88,      # Build a mapping from keys to values.
                  WATERFALL_DB_RANGE=(-60,0), _to_rgb=rgb)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),ns)
        plot, image, points, check = Mock(), Mock(), Mock(), Mock()
        check.isChecked.return_value=True
        views={'Range–Doppler (D-CLEAN)': (object(),image,points,check,plot), 'Range–Doppler (FFT)':(object(),Mock(),Mock(),check,Mock())}           # Group the named values into a dictionary for later lookup.
        baseline = np.array([[10., -20.], [-30., -40.]])             # Construct a NumPy array from the supplied data.
        clean = baseline - 5
        snapshot={'rd':clean, 'rd_tapered':baseline, 'frequencies':np.array([-1000.,0.]),                    # Group the named values into a dictionary for later lookup.
                  'range_axis_m':np.array([0.,4.88]), 'clean_iterations':3,
                  'cfar_detection_mask':np.array([[True,False],[True,True]]),
                  'cfar_tapered_mask':np.array([[False,True],[True,False]]),
                  'cfar_tapered_points':np.array([[0,1]])}
        ns['update_sensing_views'](views,snapshot,None,rd_scale=(10.,-90.,5.))
        a,b = rgb.call_args_list
        np.testing.assert_array_equal(a.args[0], [[-5,-90],[-45,-55]])                   # Require exact equality of the numerical arrays and their shapes.
        np.testing.assert_array_equal(b.args[0], [[-90,-30],[-40,-90]])                  # Require exact equality of the numerical arrays and their shapes.
        views['Range–Doppler (FFT)'][2].setData.assert_called_once()                     # Require the callback to execute exactly once.
        self.assertEqual(a.args[1:],(-90.,5.))                       # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(b.args[1:],(-90.,5.))                       # Assert exact equality so an unexpected behavior fails the test.
        np.testing.assert_array_equal(snapshot['rd'],baseline-5)     # Require exact equality of the numerical arrays and their shapes.
