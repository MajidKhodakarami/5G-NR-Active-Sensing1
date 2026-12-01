"""Display playback tests independent of Qt and hardware."""
# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
from types import SimpleNamespace as NS                              # Build lightweight test objects with named attributes.
import unittest                                                      # Standard Python regression-test framework.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
from frame_player import DisplayFrame, FrameHistory, FramePlayer     # Manage completed-frame history and display navigation.
from sensing_state import SensingState                               # Publish thread-safe numerical snapshots and monitoring counters.


# Implement result for this module.
# The following code is exercised by the automated regression suite.
def result(n):
    z = np.full((2,3), complex(n), np.complex64)
    return NS(reference=np.zeros((40,14,2),np.complex64),
              echo=np.zeros((40,14,2),np.complex64),
              range=NS(main=np.zeros((560,3),np.complex64),range_axis_m=np.arange(3)),
              profile=np.ones(3), rd_clean=z*2, clean_iterations=10,
              doppler=NS(frequencies_hz=np.arange(2),tapered=z),
              mask=np.ones((40,14),bool),profile_pre_mti=np.ones(3),
              mti_enabled=False,cfar=None,targets=())

# Group regression checks for FramePlayerTests.
# The test suite protects these behaviors without requiring an interactive GUI.
class FramePlayerTests(unittest.TestCase):
    # Verify atomic pair and pause.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_atomic_pair_and_pause(self):
        state=SensingState(30.72e6)
        player=FramePlayer()
        for n in (1,2,3): state.publish_sensing(result(n),cpi_number=n*10)
        player.update(state.display_frames())
        state.publish_sensing(result(4),cpi_number=40)
        player.pause(state.display_frames())
        self.assertEqual(player.selected.number,3)                   # Assert exact equality so an unexpected behavior fails the test.
        for n in range(5,9): state.publish_sensing(result(n),cpi_number=n*10)            # Iterate over the requested n indices.
        frame=player.update(state.display_frames())
        self.assertEqual(frame.cpi_number,30)                        # Assert exact equality so an unexpected behavior fails the test.
        pair=state.sensing_snapshot('RD pair',frame=frame)
        np.testing.assert_allclose(pair['rd'],20*np.log10(6),rtol=1e-6)                  # Compare numerical arrays with the specified floating-point tolerance.
        np.testing.assert_allclose(pair['rd_tapered'],20*np.log10(3),rtol=1e-6)          # Compare numerical arrays with the specified floating-point tolerance.
        np.testing.assert_array_equal(pair['rd'],state.sensing_snapshot('Range–Doppler (D-CLEAN)',frame=frame)['rd'])            # Require exact equality of the numerical arrays and their shapes.
        np.testing.assert_array_equal(pair['rd_tapered'],state.sensing_snapshot('Range–Doppler (FFT)',frame=frame)['rd_tapered'])                    # Require exact equality of the numerical arrays and their shapes.
        self.assertEqual(player.step(-1,state.display_frames()).number,2)                # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(player.step(1,state.display_frames()).number,3)                 # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(player.step(1,state.display_frames()).number,4)                 # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(player.play(state.display_frames()).number,4)                   # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(player.update(state.display_frames(),advance=False).number,4)   # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(player.update(state.display_frames()).number,5)                 # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(player.live(state.display_frames()).number,8)                   # Assert exact equality so an unexpected behavior fails the test.
        player.reset(); self.assertIsNone(player.selected)

    # Verify bounded history and pinned frame.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_bounded_history_and_pinned_frame(self):
        h=FrameHistory(3,24)
        p=FramePlayer()
        for n in range(1,4): h.append(DisplayFrame(n,n,{'data':np.zeros(1,np.float64)}))                     # Iterate over the requested n indices.
        p.update(h.snapshot()); p.pause(h.snapshot())
        for n in range(4,11): h.append(DisplayFrame(n,n,{'data':np.zeros(1,np.float64)}))                    # Iterate over the requested n indices.
        self.assertEqual([f.number for f in h.snapshot()],[8,9,10])  # Assert exact equality so an unexpected behavior fails the test.
        self.assertLessEqual(h.bytes,24)                             # Require a value no greater than the specified bound.
        self.assertEqual(p.update(h.snapshot()).number,3)            # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(p.step(-1,h.snapshot()).number,2)           # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(p.step(1,h.snapshot()).number,3)            # Assert exact equality so an unexpected behavior fails the test.
        self.assertEqual(p.step(1,h.snapshot()).number,8)            # Assert exact equality so an unexpected behavior fails the test.
        self.assertIn('4 intermediate',p.notice)                     # Check membership in the expected collection or message.
        self.assertEqual(p.step(1,h.snapshot()).number,9)            # Assert exact equality so an unexpected behavior fails the test.

    # Verify pause before first frame and boundaries.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_pause_before_first_frame_and_boundaries(self):
        p=FramePlayer(); p.pause(())
        self.assertIsNone(p.step(1,()))                              # Require the operation to return no object.
        f=DisplayFrame(1,10,{})
        self.assertIs(p.update((f,)),f)                              # Check that both references identify the very same object.
        self.assertEqual(p.neighbors((f,)),(None,None))              # Assert exact equality so an unexpected behavior fails the test.
        self.assertIs(p.step(-1,(f,)),f)                             # Check that both references identify the very same object.

# Run the module as a standalone script.
# Importing it from another Python file leaves the entry point inactive.
if __name__=='__main__': unittest.main()                             # Run the entry point only when this file is executed directly.
