# Load the dependencies used by this module.
# The imported test helpers and application modules support isolated regression checks.
import queue                                                         # Thread-safe bounded queues and Empty/Full exceptions.
import threading                                                     # Thread synchronization primitives and cooperative shutdown.
import time                                                          # Monotonic clocks and playback timing.
import unittest                                                      # Standard Python regression-test framework.
from acquisition_pause import AcquisitionPause                       # Coordinate acquisition pause and single-CPI stepping.

# Group regression checks for AcquisitionPauseTests.
# The test suite protects these behaviors without requiring an interactive GUI.
class AcquisitionPauseTests(unittest.TestCase):
    # Verify offline pause keeps queue and step reserves one.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_offline_pause_keeps_queue_and_step_reserves_one(self):
        gate=AcquisitionPause(True); q=queue.Queue(); stop=threading.Event(); done=threading.Event()
        q.put(1); q.put(2)
        self.assertEqual(gate.pause(q),0)                            # Assert exact equality so an unexpected behavior fails the test.
        taken=[]                                                     # Start an empty list for the results collected below.
        # Implement worker for this module.
        # The following code is exercised by the automated regression suite.
        def worker():
            job=gate.take_job(q,stop,done)
            if job:
                taken.append(job); gate.finish_job(job[1])           # Append this item to the collection in chronological order.
            job=gate.take_job(q,stop,done)
            if job:
                taken.append(job); gate.finish_job(job[1])           # Append this item to the collection in chronological order.
        t=threading.Thread(target=worker,daemon=True); t.start()     # Configure a worker thread and the function it will execute.
        try:
            time.sleep(.07); self.assertEqual(q.qsize(),2)
            self.assertTrue(gate.request_step())                     # Require the tested condition to be true.
            deadline=time.monotonic()+1
            while gate.snapshot()[3]<1 and time.monotonic()<deadline: time.sleep(.01)
            self.assertEqual(taken,[(1,True)])                       # Assert exact equality so an unexpected behavior fails the test.
            self.assertEqual(q.qsize(),1)                            # Assert exact equality so an unexpected behavior fails the test.
            self.assertEqual(gate.snapshot(),(True,False,False,1))   # Assert exact equality so an unexpected behavior fails the test.
            gate.resume(); t.join(1); self.assertEqual(taken,[(1,True),(2,False)])
        finally:
            stop.set(); t.join(1)                                    # Signal the event to waiting threads or processes.
    # Verify online flush and single fresh job.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_online_flush_and_single_fresh_job(self):
        gate=AcquisitionPause(False); q=queue.Queue(); stop=threading.Event()
        gate.submit_online(q,1); gate.submit_online(q,2)
        self.assertEqual(gate.pause(q),2)                            # Assert exact equality so an unexpected behavior fails the test.
        self.assertTrue(gate.wait_input(stop))                       # Require the tested condition to be true.
        self.assertFalse(gate.submit_online(q,3)); self.assertTrue(q.empty())            # Require the tested condition to be false.
        self.assertTrue(gate.request_step()); self.assertFalse(gate.request_step())      # Require the tested condition to be true.
        self.assertTrue(gate.submit_online(q,4)); self.assertFalse(gate.submit_online(q,5))                  # Require the tested condition to be true.
        self.assertEqual(gate.take_job(q,stop,None),(4,True))        # Assert exact equality so an unexpected behavior fails the test.
        self.assertFalse(gate.submit_online(q,6)); gate.finish_job(True)                 # Require the tested condition to be false.
        self.assertFalse(gate.submit_online(q,7)); gate.resume()     # Require the tested condition to be false.
        self.assertTrue(gate.submit_online(q,8)); self.assertEqual(gate.take_job(q,stop,None),(8,False))     # Require the tested condition to be true.
        gate.finish_job(False)
    # Verify stop releases paused workers.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_stop_releases_paused_workers(self):
        gate=AcquisitionPause(True); q=queue.Queue(); stop=threading.Event(); gate.pause(q)
        results=[]                                                   # Start an empty list for the results collected below.
        threads=[threading.Thread(target=lambda:results.append(gate.wait_input(stop))),threading.Thread(target=lambda:results.append(gate.take_job(q,stop,None)))]       # Initialize a list of values.
        for t in threads:t.start()
        time.sleep(.05); self.assertEqual(results,[]); stop.set()
        for t in threads:t.join(1); self.assertFalse(t.is_alive())
        self.assertCountEqual(results,[False,None])
    # Verify inflight finishes without consuming step.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_inflight_finishes_without_consuming_step(self):
        gate=AcquisitionPause(True); q=queue.Queue(); stop=threading.Event(); q.put(1); q.put(2)
        self.assertEqual(gate.take_job(q,stop,None),(1,False)); gate.pause(q)            # Assert exact equality so an unexpected behavior fails the test.
        self.assertFalse(gate.request_step()); gate.finish_job(False)                    # Require the tested condition to be false.
        self.assertTrue(gate.request_step()); self.assertEqual(gate.take_job(q,stop,None),(2,True)); gate.finish_job(True)       # Require the tested condition to be true.
        self.assertEqual(gate.snapshot(),(True,False,False,1))       # Assert exact equality so an unexpected behavior fails the test.
    # Verify eof does not leave step pending.
    # The test prepares controlled input and asserts the expected behavior or numerical result.
    def test_eof_does_not_leave_step_pending(self):
        gate=AcquisitionPause(True); q=queue.Queue(); stop=threading.Event(); done=threading.Event()
        gate.pause(q); gate.request_step(); done.set()
        self.assertIsNone(gate.take_job(q,stop,done)); self.assertEqual(gate.snapshot(),(True,False,False,0))                    # Require the operation to return no object.
