"""Exercise the GUI's display selection logic without a Qt installation."""
# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
from pathlib import Path                                             # Path objects simplify portable file and directory operations.
from textwrap import dedent                                          # Normalize indentation when testing extracted code blocks.
from types import SimpleNamespace                                    # Build lightweight test objects with named attributes.
from unittest import TestCase                                        # Standard Python regression-test framework.
from unittest.mock import Mock                                       # Replace external hardware or GUI objects with controllable test doubles.


# Group regression checks for VisibleRDRefreshTests.
# The test suite protects these behaviors without requiring an interactive GUI.
class VisibleRDRefreshTests(TestCase):
    # Verify only visible page renders and pair is shared.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_only_visible_page_renders_and_pair_is_shared(self):
        source = (Path(__file__).resolve().parents[1] / 'main.py').read_text()
        start = source.index('        settings_key = (sensing_views[')
        end = source.index('        # Poll session completion', start)
        refresh = compile(dedent(source[start:end]), 'main.py', 'exec')
        clean, fft = 'Range–Doppler (D-CLEAN)', 'Range–Doppler (FFT)'
        control = Mock()                                             # Use a controllable stand-in that records calls for the test.
        control.isChecked.return_value = False
        control.value.return_value = 10
        control.currentData.return_value = 'auto'
        state = Mock()                                               # Use a controllable stand-in that records calls for the test.
        pair = {'rd': object(), 'rd_tapered': object()}              # Group the named values into a dictionary for later lookup.
        state.sensing_snapshot.return_value = pair
        plot = Mock()                                                # Use a controllable stand-in that records calls for the test.
        ctx = dict(sensing_views={clean: (None, None, None, control), fft: (None, None, None, control)},     # Build a mapping from keys to values.
                   state=state, selected=object(), frame_number=1, visible_view=clean,
                   last_radar_display=None, session_frequency=3.6048e9,
                   range_control=control, doppler_unit=control, doppler_limit=control,
                   columns_per_slot_control=control, rd_scale_mode=control,
                   rd_min=control, rd_max=control, rd_scale_label=Mock(),
                   rd_color_scale=Mock(return_value=(0, -70, 0)),
                   plots_module=SimpleNamespace(update_sensing_views=plot))
        exec(refresh, ctx)
        self.assertEqual(plot.call_count, 1)                         # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(plot.call_args.args[2], clean)              # Assert exact equality so an unexpected behavior fails the test.
        self.assertIs(plot.call_args.args[1], pair)                  # Check that both references identify the very same object.
        exec(refresh, ctx)
        self.assertEqual(plot.call_count, 1)                         # Assert exact equality so an unexpected behavior fails the test.
        ctx['visible_view'] = fft
        exec(refresh, ctx)
        self.assertEqual(plot.call_count, 2)                         # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(plot.call_args.args[2], fft)                # Assert exact equality so an unexpected behavior fails the test.
        self.assertIs(plot.call_args.args[1], pair)                  # Check that both references identify the very same object.
        self.assertEqual(state.sensing_snapshot.call_count, 1)       # Assert exact equality so an unexpected behavior fails the test.
        ctx['visible_view'] = None                                   # Use None to mark ctx['visible view'] as not yet available.
        ctx['frame_number'] = 2
        exec(refresh, ctx)
        self.assertEqual(plot.call_count, 2)                         # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(state.sensing_snapshot.call_count, 1)       # Assert exact equality so an unexpected behavior fails the test.
        ctx['visible_view'] = clean
        exec(refresh, ctx)
        self.assertEqual(plot.call_count, 3)                         # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(state.sensing_snapshot.call_count, 2)       # Assert exact equality so an unexpected behavior fails the test.
