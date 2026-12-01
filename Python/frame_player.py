"""Bounded radar display history and a GUI-thread playback cursor.

Acquisition and DSP remain independent. Frame numbers are publication numbers,
not the raw CPI numbers (which may skip when Process every N CPI is enabled).
"""
# Load the dependencies used by this module.
# The player consumes completed radar frames and selects a common snapshot for every sensing tab.
from collections import deque                                        # Efficient queue and collection helpers.
from dataclasses import dataclass                                    # Declare structured data containers and settings with generated methods.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.

# Represent one completed numerical radar snapshot.
# All radar views share its publication number, original CPI number and immutable arrays.
@dataclass(frozen=True, eq=False)                                    # Generate container methods from the annotated fields; frozen=True blocks field reassignment.
class DisplayFrame:
    number: int                                                      # Monotonic publication number of a processed radar frame.
    cpi_number: int | None                                           # Original aligned CPI number, which may skip due to scheduling.
    data: dict                                                       # Immutable-by-convention numerical snapshot shared by all radar tabs.

    # Estimate the array memory held by a display frame.
    # FrameHistory uses this conservative estimate to bound retained results.
    @property                                                        # Expose the computed value as a read-only attribute-style interface.
    def nbytes(self):
        # Conservative estimate: shared arrays may be counted twice.
        # The player consumes completed radar frames and selects a common snapshot for every sensing tab.
        return sum(v.nbytes for v in self.data.values() if isinstance(v, np.ndarray))    # Estimate array storage conservatively, including shared arrays more than once.

# Keep a bounded chronological buffer of completed radar results.
# SensingState holds its own lock while appending frames and taking snapshots.
class FrameHistory:
    """Called under the SensingState lock; no separate lock needed."""
    # Initialize the object and its session-local state.
    # The player consumes completed radar frames and selects a common snapshot for every sensing tab.
    def __init__(self, max_frames=32, max_bytes=128*1024**2):
        self.max_frames = max(1, int(max_frames))                    # Keep at least one processed frame even with a small configured limit.
        self.max_bytes = max(1, int(max_bytes))                      # Clamp the history memory budget to a positive byte count.
        self.frames = deque()                                        # A double-ended queue supports efficient eviction of the oldest frame.
        self.bytes = 0                                               # Track the accumulated array-memory estimate in bytes.

    # Store a new frame and enforce both history limits.
    # Old frames expire from the rolling queue but may be retained by paused review.
    def append(self, frame):
        self.frames.append(frame)                                    # Add the latest immutable radar snapshot to the history tail.
        self.bytes += frame.nbytes                                   # Include this snapshot in the rolling memory estimate.
        while len(self.frames) > 1 and (len(self.frames) > self.max_frames or self.bytes > self.max_bytes):  # Evict old frames until both limits are met; always keep the newest one.
            self.bytes -= self.frames.popleft().nbytes               # Remove the oldest snapshot and subtract its estimated storage.

    # Capture an ordered tuple of the current history.
    # The GUI can inspect the immutable frame references outside the state lock.
    def snapshot(self):
        return tuple(self.frames)                                    # Supply a stable, ordered view of the current rolling history.

# Manage the GUI radar-frame cursor independently of acquisition.
# A frozen review window lets users navigate earlier results while new DSP results arrive.
class FramePlayer:
    """Select one immutable radar frame for all views; GUI thread only.

    Pause retains the recent review window even if the worker's rolling history
    advances. Newer retained frames are also available. A gap is never hidden:
    step reports when intermediate frames have expired.
    """
    # Initialize the object and its session-local state.
    # The player consumes completed radar frames and selects a common snapshot for every sensing tab.
    def __init__(self):
        self.reset()                                                 # Initialize the display cursor to live-follow mode.

    # Clear the display cursor for a fresh acquisition.
    # Subsequent GUI refreshes follow the latest frame until playback is paused.
    def reset(self):
        self.paused = False                                          # Allow the display cursor to update.
        self.follow_live = True                                      # Follow the most recently published radar frame.
        self.selected = None                                         # No radar snapshot has been selected yet.
        self.review = ()                                             # Initially there is no frozen historical review window.
        self.notice = ''                                             # Clear any message about expired intermediate frames.

    # Advance the current display selection when playback permits.
    # All sensing tabs consume the returned snapshot rather than independently selecting CPIs.
    def update(self, frames, advance=True):
        if not self.paused and frames:                               # Advance the display only when playing and frames are available.
            if self.follow_live or self.selected is None:            # Live playback jumps directly to the newest available result.
                self.selected = frames[-1]                           # Select the latest completed radar frame, not the latest raw IQ block.
            elif advance:                                            # Historical play advances only on a scheduled display tick.
                target = self.neighbors(frames)[1]                   # Find the next retained frame after the current cursor.
                if target is not None:
                    self._select(target, frames)                     # Update the cursor and account for any expired frame gap.
                if self.selected.number == frames[-1].number:        # Once caught up, resume live-follow mode and release review storage.
                    self.follow_live = True                          # Follow the most recently published radar frame.
                    self.review = ()                                 # Initially there is no frozen historical review window.
        elif self.selected is None and frames:                       # Establish a display selection even if paused before the first result arrived.
            self.selected = frames[0]                                # Select the earliest retained result in the paused-start case.
            self.review = tuple(frames)                              # Retain a frozen review window so history can be browsed as live DSP continues.
        return self.selected                                         # Return the same selected frame for every radar view.

    # Pin the frame the user actually sees.
    # Keep recent history for review without stopping acquisition or numerical DSP.
    def pause(self, frames):
        if not self.paused:                                          # Freeze the current cursor only when transitioning into pause.
            # Preserve the frame actually displayed, not the latest worker frame.
            # The player consumes completed radar frames and selects a common snapshot for every sensing tab.
            if self.selected is None and frames:                     # Initialize the cursor if no radar frame was displayed previously.
                self.selected = frames[-1]                           # Select the latest completed radar frame, not the latest raw IQ block.
            if self.follow_live or not self.review:                  # Capture a review window when leaving live mode or when none exists.
                self.review = tuple(frames)                          # Retain a frozen review window so history can be browsed as live DSP continues.
            self.paused = True                                       # Stop automatic advancement of the displayed radar frame.
            self.notice = ''                                         # Clear any message about expired intermediate frames.

    # Continue chronological playback from the current cursor.
    # Once the newest result is reached, GUI refreshes follow live publication again.
    def play(self, frames):
        """Resume chronological display playback from the current cursor."""
        self.paused = False                                          # Allow the display cursor to update.
        self.follow_live = self.selected is None or not frames or self.selected.number == frames[-1].number  # Resume live immediately only if the cursor is already caught up.
        self.notice = ''                                             # Clear any message about expired intermediate frames.
        if self.follow_live:
            self.review = ()                                         # Initially there is no frozen historical review window.
        return self.update(frames, advance=False)                    # Resume playback without skipping a historical frame on this click.

    # Return the display cursor directly to live-follow mode.
    # Release the frozen review window and select the newest retained result.
    def live(self, frames):
        """Jump to the newest frame and discard the frozen review window."""
        self.paused = False                                          # Allow the display cursor to update.
        self.follow_live = True                                      # Follow the most recently published radar frame.
        self.review = ()                                             # Initially there is no frozen historical review window.
        self.notice = ''                                             # Clear any message about expired intermediate frames.
        return self.update(frames)

    # Merge frozen review frames with the current rolling history.
    # Publication numbers deduplicate overlapping snapshots and preserve chronological order.
    def available(self, frames):
        by_number = {f.number: f for f in (*self.review, *frames)}   # Merge the frozen and rolling windows by publication number, deduplicating overlaps.
        if self.selected is not None:
            by_number[self.selected.number] = self.selected          # Ensure the pinned frame remains browsable even if evicted elsewhere.
        return tuple(by_number[k] for k in sorted(by_number))        # Provide an ascending chronological sequence of all retained frames.

    # Find the closest retained frame before and after the cursor.
    # Previous and Next use these neighbors instead of assuming CPI numbers are consecutive.
    def neighbors(self, frames):
        if self.selected is None:
            return None, None
        n = self.selected.number                                     # Compare neighboring frames by their publication number.
        available = self.available(frames)                           # Merge the review and live windows before looking for neighbors.
        return (next((f for f in reversed(available) if f.number < n), None),            # Find the nearest retained predecessor, or None if there is none.
                next((f for f in available if f.number > n), None))  # Find the nearest retained successor in chronological order.

    # Move one retained result backward or forward.
    # The display is paused automatically so every radar tab stays on the selected frame.
    def step(self, direction, frames):
        self.pause(frames)                                           # Stepping always pins the display before changing its cursor.
        old = self.selected                                          # Retain the old cursor to compute the frame gap.
        if old is None:
            return None
        target = self.neighbors(frames)[0 if direction < 0 else 1]   # A negative direction selects the predecessor; positive selects the successor.
        self.notice = ''                                             # Clear any message about expired intermediate frames.
        if target is not None:
            self._select(target, frames)                             # Update the cursor and account for any expired frame gap.
        return self.selected                                         # Return the same selected frame for every radar view.

    # Change the selected frame and identify any expired history.
    # The GUI can report gaps while maintaining a consistent review window.
    def _select(self, target, frames):
        old = self.selected                                          # Retain the old cursor to compute the frame gap.
        gap = abs(target.number - old.number) - 1 if old is not None else 0              # Count unavailable publication numbers crossed by this step.
        self.notice = f'{gap} intermediate frame(s) expired' if gap > 0 else ''          # Expose a history gap instead of silently pretending all frames were retained.
        self.selected = target                                       # Pin the requested immutable radar snapshot.
        # Update the frozen review window when navigating into live history.
        # The player consumes completed radar frames and selects a common snapshot for every sensing tab.
        if any(f is target for f in frames) and not any(f is target for f in self.review):                   # Refresh the review window only on entering a different live-history region.
            self.review = tuple(frames)                              # Retain a frozen review window so history can be browsed as live DSP continues.
