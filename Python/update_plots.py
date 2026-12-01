"""Independent software oscilloscope triggers for RX1 and RX2."""

# Prepare and render receiver scopes and radar visualization.
# The Qt thread uses shared snapshots without editing the DSP results.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
from collections import deque                                        # Efficient queue and collection helpers.
import pyqtgraph as pg                                               # Fast numerical plots and image display.
from pyqtgraph.Qt import QtWidgets                                   # Qt widgets, timers, event handling and drawing through the selected binding.

I_Q_PLOT = []                                                        # Retain references to receiver I/Q plot curves.
print_status = None                                                  # Use None to indicate that print status is not available yet.
TRIGGER_CONTROLS = []                                                # Preserve trigger settings associated with each RX channel.
DISPLAY_SAMPLES = int(round(config.SAMPLE_RATE * config.RX_SCOPE_TIME_MS / 1000))        # Full-rate points in a 50 ms scope trace.

# Read display-only range and color preferences.
# The widgets use these limits without changing DSP resolution.
DISPLAY_RANGE_M = tuple(float(v) for v in config.DISPLAY_RANGE_M)    # Physical range interval visible on the radar plots.
if len(DISPLAY_RANGE_M) != 2 or DISPLAY_RANGE_M[1] <= DISPLAY_RANGE_M[0]:
    raise ValueError('DISPLAY_RANGE_M in config.py must be two increasing meter values')
RANGE_STEP_M = 299792458.0 / (2 * 15.36e6)                           # Transform a full-rate sample delay into meters.
WATERFALL_COLORMAP = str(getattr(config, 'WATERFALL_COLORMAP', 'turbo')).strip().lower()                     # Load the selected RGB intensity palette name.
WATERFALL_DB_RANGE = tuple(float(x) for x in config.WATERFALL_DB_RANGE)                  # Select the visible dynamic range for waterfall colors.
if len(WATERFALL_DB_RANGE) != 2 or not all(np.isfinite(WATERFALL_DB_RANGE)) or WATERFALL_DB_RANGE[0] >= WATERFALL_DB_RANGE[1]:
    raise ValueError('WATERFALL_DB_RANGE must be (minimum_dB, maximum_dB) with minimum < maximum')

# Declare color stops for waterfall images.
# A lookup table converts scalar intensity into RGB pixels.
_PALETTE_STOPS = {                                                   # Declare RGB control points for each color palette.
    'turbo': [(48, 18, 59), (67, 63, 176), (48, 109, 235),
              (35, 161, 245), (26, 203, 196), (84, 228, 126),
              (164, 231, 61), (229, 211, 51), (251, 159, 48),
              (239, 91, 37), (180, 4, 38)],
    'viridis': [(68, 1, 84), (72, 36, 117), (65, 68, 135),
                (53, 95, 141), (42, 120, 142), (33, 145, 140),
                (53, 183, 121), (109, 205, 89), (180, 222, 44),
                (253, 231, 37)],
    'plasma': [(13, 8, 135), (65, 4, 157), (106, 0, 168),
               (143, 13, 164), (177, 42, 144), (204, 71, 120),
               (225, 100, 98), (243, 141, 69), (252, 190, 43),
               (240, 249, 33)],
    'inferno': [(0, 0, 4), (31, 12, 72), (73, 12, 107),
                (111, 26, 113), (150, 38, 103), (188, 55, 84),
                (221, 81, 58), (243, 119, 25), (252, 173, 18),
                (252, 255, 164)],
    'gray': [(0, 0, 0), (255, 255, 255)],
}


# Interpolate the color palette into a lookup table.
# Waterfall images use the table to map intensity to RGB.
def _build_lut(stops):
    colors = np.asarray(stops, dtype=np.float64)                     # View or convert the input as a NumPy array, copying only when required.
    x = np.linspace(0, 1, 256)                                       # Compute the requested number of evenly spaced coordinates.
    xp = np.linspace(0, 1, len(colors))                              # Compute the requested number of evenly spaced coordinates.
    return np.stack([np.interp(x, xp, colors[:, channel]) for channel in range(3)], axis=-1).astype(np.uint8)                    # Convert array values to np.uint8.


if WATERFALL_COLORMAP not in _PALETTE_STOPS:
    raise ValueError(f'Unsupported WATERFALL_COLORMAP {WATERFALL_COLORMAP!r}; choose from {tuple(_PALETTE_STOPS)}')
_WATERFALL_RGB = _build_lut(_PALETTE_STOPS[WATERFALL_COLORMAP])      # Construct the intensity-to-color lookup table.
# Each symbol type has a dim background and a bright active variant.
# The grid uses the physical TDD pattern even when a symbol is excluded from processing.
_TDD_DIM = np.asarray([(25, 25, 25), (27, 59, 95), (27, 59, 95),     # View or convert the input as a NumPy array, copying only when required.
                      (96, 47, 27), (75, 46, 95), (20, 77, 69)], dtype=np.uint8)
_TDD_BRIGHT = np.asarray([(100, 100, 100), (70, 164, 255), (70, 164, 255),               # View or convert the input as a NumPy array, copying only when required.
                         (255, 139, 70), (185, 118, 245), (55, 225, 179)], dtype=np.uint8)


# Implement tdd grid rgb for this module.
# Qt plots consume published snapshots without changing numerical processing or frame selection.
def tdd_grid_rgb(mask):
    from dsp.tdd_mask import build_tdd_grid                          # Generate the physical TDD grid and radar eligibility mask.
    types = build_tdd_grid()
    return np.where(np.asarray(mask, dtype=bool)[..., None], _TDD_BRIGHT[types], _TDD_DIM[types])            # Choose values elementwise according to the boolean condition.


# Reset RX display.
# Qt plots consume published snapshots without changing numerical processing or frame selection.
def reset_rx_display():
    # Reset held captures and revision keys when starting a new input session.
    # Scope controls remain intact and the next block triggers a fresh rendering.
    for cache in (_last_display, _rx_views, _rx_keys, _rx_drawn):
        cache[:] = [None] * 2
    for channel in I_Q_PLOT:
        for curves in channel:
            for curve in curves:
                curve.clear()                                        # Declare display colors for the TDD mask.


# Transform clipped scalar values into RGB pixels.
# Qt displays the resulting image without changing the radar data.
def _to_rgb(values, minimum, maximum, palette=_WATERFALL_RGB):
    """Convert a 2D scalar image into a uint8 RGB image for pg.ImageItem."""
    values = np.asarray(values, dtype=np.float32)                    # View or convert the input as a NumPy array, copying only when required.
    safe = np.nan_to_num(values, nan=minimum, neginf=minimum, posinf=maximum)
    index = np.clip((safe - minimum) * (255.0 / max(maximum - minimum, 1e-12)), 0, 255).astype(np.uint8)     # Convert array values to np.uint8.
    return palette[index]


PRETRIGGER = DISPLAY_SAMPLES // 4                                    # Use floor division to calculate a whole-number index or count.
DISPLAY_X = np.arange(DISPLAY_SAMPLES) / config.SAMPLE_RATE * 1e3    # Precompute the standard receiver scope sample axis.


# Refresh oscilloscope trigger lengths and time coordinates when a new session starts.
# Qt plots consume published snapshots without changing numerical processing or frame selection.
def set_rx_sample_rate(sample_rate):
    """Update oscilloscope trigger lengths and time coordinates when a new session starts.

    RX traces represent 50 ms at *either* physical sample rate.  This does not
    change the receiver or radar processing; the GUI time axis remains correct.
    """
    global DISPLAY_SAMPLES, PRETRIGGER, DISPLAY_X, RANGE_STEP_M
    rate = float(sample_rate)                                        # Convert the input to a floating-point number.
    DISPLAY_SAMPLES = int(round(rate * config.RX_SCOPE_TIME_MS / 1000.0))                # Convert the input to an integer.
    PRETRIGGER = DISPLAY_SAMPLES // 4                                # Use floor division to calculate a whole-number index or count.
    DISPLAY_X = np.arange(DISPLAY_SAMPLES) * (1000.0 / rate)
    RANGE_STEP_M = 299792458.0 / (2 * rate)
    reset_rx_display()
_last_display = [None] * 2
_rx_views = [None] * 2                                               # Keep the most recent trigger-selected trace per channel.
_rx_keys = [None] * 2                                                # Remember which input revision and settings were consumed.
_rx_drawn = [None] * 2                                               # Remember the most recently rendered trace for each channel.


# Choose a receive trace according to its trigger settings.
# The RX scope retains or displays a capture depending on its mode.
def _triggered_view(samples, settings, channel):
    """Align a crossing at 25% of the visible trace, without wrapping samples."""
    if not settings['enabled'].isChecked():
        _last_display[channel] = None                                # Use None to mark last display[channel] as not yet available.
        return samples[-DISPLAY_SAMPLES:]

    source = samples.real if settings['source'].currentText() == 'I' else samples.imag
    level = settings['level'].value()
    rising = settings['edge'].currentText() == 'Rising'              # Store the result of the comparison as a boolean condition.
    first = PRETRIGGER
    last = samples.size - (DISPLAY_SAMPLES - PRETRIGGER)
    if last >= first:
        before = source[first - 1:last]                              # Select the requested contiguous slice from the source sequence.
        after = source[first:last + 1]                               # Select the requested contiguous slice from the source sequence.
        crossing = ((before < level) & (after >= level)) if rising else ((before > level) & (after <= level))
        indices = np.flatnonzero(crossing) + first
        if indices.size:
            index = int(indices[np.argmin(np.abs(indices - (first + last) // 2))])       # Convert the input to an integer.
            result = samples[index - PRETRIGGER:index - PRETRIGGER + DISPLAY_SAMPLES]    # Preserve a view of the read-only snapshot.
            _last_display[channel] = result                          # Retain the values at the selected last display positions.
            return result

    if settings['mode'].currentText() == 'Normal' and _last_display[channel] is not None:
        return _last_display[channel]
    return samples[-DISPLAY_SAMPLES:]


# Consume new RX samples and update trigger state.
# Only the selected receiver tab renders its curves.
def update_plots(state, active_channel=None):
    """Maintain both RX triggers but render only the selected channel."""
    data, rx_stats, revision = state.rx_snapshot()
    if data is not None:
        for ch in range(min(2, len(TRIGGER_CONTROLS))):              # Iterate over the requested ch indices.
            settings = TRIGGER_CONTROLS[ch]
            key = (revision, settings['enabled'].isChecked(), settings['source'].currentText(),              # Group related values in an immutable tuple.
                   settings['edge'].currentText(), settings['level'].value(), settings['mode'].currentText())
            if _rx_keys[ch] != key:
                _rx_views[ch] = _triggered_view(data[ch], settings, ch)                  # Choose a receive trace according to its trigger settings.
                _rx_keys[ch] = key                                   # Retain the values at the selected rx keys positions.
            if ch == active_channel and _rx_drawn[ch] != key:
                samples = _rx_views[ch]
                x = DISPLAY_X[:samples.size]                         # Select the requested contiguous slice from the source sequence.
                I_Q_PLOT[ch][0][0].setData(x, samples.real)          # Replace the curve or marker data without creating a new plot item.
                I_Q_PLOT[ch][1][0].setData(x, samples.imag)          # Replace the curve or marker data without creating a new plot item.
                _rx_drawn[ch] = key                                  # Retain the values at the selected rx drawn positions.
    if print_status is not None:
        print_status.setText(                                        # Refresh the displayed text without changing its numerical data.
            f"Samples/ch: {rx_stats['samples']:,} | "
            f"Overflows: {rx_stats['overflows']} | Errors: {rx_stats['errors']}")


# Initialize a time-domain receiver plot and its curves.
# The update routine reuses the returned plot objects.
def generate_iq_plot(channel):
    plot = pg.PlotWidget(title=f'RX{channel + 1}: Inphase and Quadrature')               # Create a PyQtGraph plotting widget.
    plot.setMouseEnabled(x=True, y=True)
    plot.setDownsampling(auto=True, mode='peak')                     # Keep peaks while reducing points sent for drawing.
    plot.setClipToView(True)                                         # Draw only the visible time range.
    plot.setXRange(0, config.RX_SCOPE_TIME_MS, padding=0)            # Both RX scopes open at 50 ms.
    plot.showGrid(x=True, y=True)                                    # Establish the plot grid for easier reading.
    plot.setLabel('bottom', 'Time', units='ms')                      # Label the plot axis with its quantity and units.
    plot.setLabel('left', 'Amplitude')                               # Label the plot axis with its quantity and units.
    plot.addLegend()
    curves = [[] for _ in range(2)]                                  # Collect the matching items using a list comprehension.
    for j, (color, name) in enumerate((('lightblue', 'Inphase [I]'), ('gold', 'Quadrature [Q]'))):           # Iterate over values together with their indices.
        curves[j].append(plot.plot(pen=pg.mkPen(color), name=name))  # Append this item to the collection in chronological order.
    return plot, curves


# Construct widgets for receiver trigger mode, level and position.
# Qt signal callbacks update the scope settings used by the trigger logic.
def generate_trigger_controls(channel, channel_plots):
    row = QtWidgets.QWidget()                                        # Create a parentable widget or page container.
    layout = QtWidgets.QHBoxLayout(row)                              # Arrange child controls horizontally.
    layout.setContentsMargins(6, 0, 6, 0)                            # Set the left, top, right and bottom layout margins in pixels.
    layout.addWidget(QtWidgets.QLabel(f'RX{channel + 1} trigger:'))  # Insert a widget into its layout; grid arguments specify its placement.

    enabled = QtWidgets.QCheckBox('ON')                              # Create a boolean on/off control.
    enabled.setChecked(True)                                         # Initialize or synchronize the checkbox state.
    layout.addWidget(enabled)                                        # Place enabled in layout.

    layout.addWidget(QtWidgets.QLabel('Source:'))                    # Add the 'Source:' caption to layout.
    source = QtWidgets.QComboBox()                                   # Create a drop-down control that stores a selected option.
    source.addItems(['I', 'Q'])                                      # Populate the combo box with the available text choices.
    layout.addWidget(source)                                         # Place source in layout.

    layout.addWidget(QtWidgets.QLabel('Edge:'))                      # Add the 'Edge:' caption to layout.
    edge = QtWidgets.QComboBox()                                     # Create a drop-down control that stores a selected option.
    edge.addItems(['Rising', 'Falling'])                             # Populate the combo box with the available text choices.
    layout.addWidget(edge)                                           # Place edge in layout.

    layout.addWidget(QtWidgets.QLabel('Level:'))                     # Add the 'Level:' caption to layout.
    level = QtWidgets.QDoubleSpinBox()                               # Create a numeric input for floating-point values.
    level.setRange(-10.0, 10.0)                                      # Restrict the allowed or visible minimum and maximum values.
    level.setDecimals(3)                                             # Select the displayed numerical precision.
    level.setSingleStep(0.05)                                        # Choose how much one spin-box arrow press changes the value.
    level.setValue(0.0)                                              # Initialize or refresh the value in the input control.
    layout.addWidget(level)                                          # Place level in layout.

    layout.addWidget(QtWidgets.QLabel('Mode:'))                      # Add the 'Mode:' caption to layout.
    mode = QtWidgets.QComboBox()                                     # Create a drop-down control that stores a selected option.
    mode.addItems(['Auto', 'Normal'])                                # Populate the combo box with the available text choices.
    layout.addWidget(mode)                                           # Place mode in layout.
    layout.addStretch()                                              # Insert expandable space so controls stay grouped on the opposite side.

    # Show the configured trigger level as a horizontal guide.
    # The spin box updates both the setting and visual reference.
    trigger_line = pg.InfiniteLine(pos=level.value(), angle=0,       # Create a movable or fixed plot marker line.
                                   pen=pg.mkPen('r', width=1))
    plot_item = channel_plots[0][0].getViewBox()
    plot_item.addItem(trigger_line)                                  # Register an option or plot item with its associated container.
    level.valueChanged.connect(trigger_line.setValue)                # Run trigger_line.setValue when Qt emits the valueChanged signal.
    enabled.toggled.connect(trigger_line.setVisible)                 # Run trigger_line.setVisible when Qt emits the toggled signal.

    TRIGGER_CONTROLS.append({'enabled': enabled, 'source': source,   # Append this item to the collection in chronological order.
                             'edge': edge, 'level': level, 'mode': mode})
    return row                                                       # Expose the row to the next stage.


# Track trigger and capture state for the PSS scope.
# The timer feeds recent correlation bins and renders a trace only when needed.
class PSSScope:

    # Prepare trigger settings and held-capture state.
    # The GUI timer updates this object using completed PSS history bins.
    def __init__(self, width=2000):
        self.width = width                                           # Keep the input width in this object.
        self.mode = 'Auto'                                           # Configure the mode text or mode.
        self.level = 0.5                                             # Default normalized PSS trigger threshold is 0.5.
        self.source = -1
        self.position = 10                                           # Place the trigger at ten percent of the capture width.
        self.holdoff_ms = 5.0                                        # Require five milliseconds between accepted PSS scope triggers.
        self.timebase_ms = 50.0                                      # Default horizontal PSS capture duration is 50 milliseconds.
        self.armed = True                                            # Permit the next qualifying trigger to start a capture.
        self.held = None                                             # Keep the most recent completed capture for display.
        self.last_bin_seen = None                                    # Monitor the last completed PSS history bin inspected for triggering.
        self.last_gaps = None                                        # Remember the last stream gap count to detect discontinuities.
        self.last_trigger_bin = -10**18                              # Keep the absolute bin at the previous accepted trigger.
        self._pre = deque(maxlen=2000)                               # Retain recent history for the pre-trigger part of a capture.
        self._capture = None                                         # Gather the PSS trace currently being captured.
        self._remaining = 0                                          # Count post-trigger bins still needed to complete the capture.
        self._prev_level = False                                     # Forget the preceding threshold state when resetting trigger history.
        self._last_status = 'Armed: waiting for trigger'             # Configure the last status text or mode.
        self._auto_recent = deque(maxlen=2000)                       # Initialize a double-ended queue with the requested retention limit.
        self.revision = 0                                            # Advance trigger-setting revision so the timer can refresh it.

    # Arm a new PSS scope capture.
    # A later history update supplies the trigger and post-trigger samples.
    def arm(self):
        self.revision += 1                                           # Advance revision by one.
        self.armed = True                                            # Permit the next qualifying trigger to start a capture.
        self.held = None                                             # Keep the most recent completed capture for display.
        self.last_bin_seen = None                                    # Monitor the last completed PSS history bin inspected for triggering.
        self.last_trigger_bin = -10**18                              # Keep the absolute bin at the previous accepted trigger.
        self._pre.clear()                                            # Clear the stored object state for the next update.
        self._auto_recent.clear()                                    # Clear the stored object state for the next update.
        self._capture = None                                         # Gather the PSS trace currently being captured.
        self._remaining = 0                                          # Count post-trigger bins still needed to complete the capture.
        self._prev_level = False                                     # Forget the preceding threshold state when resetting trigger history.
        self._last_status = 'Armed: waiting for trigger'             # Configure the last status text or mode.

    # Reset partial PSS trigger capture state.
    # The scope can start a new capture after a gap or settings change.
    def _restart_acquisition(self):
        self._pre.clear()                                            # Clear the stored object state for the next update.
        self._capture = None                                         # Gather the PSS trace currently being captured.
        self._remaining = 0                                          # Count post-trigger bins still needed to complete the capture.
        self._prev_level = False                                     # Forget the preceding threshold state when resetting trigger history.

    # Consume PSS history and apply scope trigger rules.
    # The GUI receives a held or recent trace and a status message.
    def view(self, snapshot, sample_rate):
        plot, last_bin, bin_size, gaps = snapshot
        if self.last_gaps is not None and gaps != self.last_gaps:
            self._restart_acquisition()
            self._auto_recent.clear()                                # Clear the stored object state for the next update.
            self.last_bin_seen = None                                # Monitor the last completed PSS history bin inspected for triggering.
            self.last_trigger_bin = -10**18                          # Keep the absolute bin at the previous accepted trigger.
        self.last_gaps = gaps                                        # Remember the last stream gap count to detect discontinuities.
        if last_bin < 0:
            return self.held, 'Waiting for data'
        count = max(2, min(self.width, int(round(self.timebase_ms * 1e-3 * sample_rate / bin_size))))        # Select the greatest of the input values.
        before = min(count - 1, int(round(count * self.position / 100.0)))               # Select the smallest of the input values.
        after = count - before - 1
        holdoff_bins = int(round(self.holdoff_ms * 1e-3 * sample_rate / bin_size))       # Convert the input to an integer.
        if self.mode == 'Single' and not self.armed and self.held is not None:
            self.last_bin_seen = last_bin                            # Monitor the last completed PSS history bin inspected for triggering.
            return self.held, 'Single: captured (press Arm)'
        if self.last_bin_seen is None:
            self.last_bin_seen = last_bin - 1                        # Monitor the last completed PSS history bin inspected for triggering.
        first_available = last_bin - plot.shape[1] + 1
        start = self.last_bin_seen + 1
        if start < first_available:
            self._restart_acquisition()
            start = first_available
        if self.mode == 'Run':
            self.last_bin_seen = last_bin                            # Monitor the last completed PSS history bin inspected for triggering.
            self._restart_acquisition()
            if count <= plot.shape[1]:
                self.held = plot[:, -count:].copy()                  # Keep the most recent completed capture for display.
            return self.held, 'Running'
        for b in range(start, last_bin + 1):                         # Iterate over the requested b indices.
            v = plot[:, b - first_available].copy()                  # Make an independent copy rather than sharing mutable storage.
            self._auto_recent.append(v)                              # Append this item to the collection in chronological order.
            if self._capture is not None:
                self._capture.append(v)                              # Append this item to the collection in chronological order.
                self._remaining -= 1                                 # Subtract the contribution from remaining in place.
                if self._remaining <= 0:
                    captured = np.stack(self._capture, axis=1)       # Stack matching arrays along a new dimension.
                    self.held = captured                             # Keep the most recent completed capture for display.
                    self._capture = None                             # Gather the PSS trace currently being captured.
                    self._last_status = 'Triggered: capture complete'                    # Configure the last status text or mode.
                    if self.mode == 'Single':
                        self.armed = False                           # Disarm Single-mode acquisition after completing a capture.
                        break
            else:
                peak = float(np.max(v)) if self.source == -1 else float(v[self.source])
                high = peak >= self.level                            # Store the result of the comparison as a boolean condition.
                crossing = high and not self._prev_level
                self._prev_level = high                              # Keep the input prev level in this object.
                eligible = b - self.last_trigger_bin >= holdoff_bins                     # Store the result of the comparison as a boolean condition.
                if crossing and eligible and len(self._pre) >= before:
                    self.last_trigger_bin = b                        # Keep the absolute bin at the previous accepted trigger.
                    self._capture = (list(self._pre)[-before:] if before else []) + [v]  # Gather the PSS trace currently being captured.
                    self._remaining = after                          # Count post-trigger bins still needed to complete the capture.
                    self._last_status = 'Triggered: collecting post-trigger data'        # Configure the last status text or mode.
                    if after == 0:
                        self.held = np.stack(self._capture, axis=1)  # Keep the most recent completed capture for display.
                        self._capture = None                         # Gather the PSS trace currently being captured.
                        self._last_status = 'Triggered: capture complete'                # Configure the last status text or mode.
                        if self.mode == 'Single':
                            self.armed = False                       # Disarm Single-mode acquisition after completing a capture.
                            break
            self._pre.append(v)                                      # Append this item to the collection in chronological order.
            if self._pre.maxlen != before:
                self._pre = deque(self._pre, maxlen=max(1, before))  # Retain recent history for the pre-trigger part of a capture.
        self.last_bin_seen = last_bin                                # Monitor the last completed PSS history bin inspected for triggering.
        if self.mode == 'Auto' and self.held is None and len(self._auto_recent) >= count:
            return np.stack(list(self._auto_recent)[-count:], axis=1), 'Auto: free-running'
        if self._capture is not None:
            return self.held, 'Triggered: collecting post-trigger data'
        if self.held is not None:
            return self.held, self._last_status
        return None, 'Armed: waiting for PSS trigger'


# Initialize all radar image, profile and target-report widgets.
# The main window places these pages in tabs for lazy display updates.
def generate_sensing_views():
    """Create true-color RGB waterfalls and one delay-profile plot."""
    tabs = {}                                                        # Group the related named values in a dictionary.
    for name, ylabel in (('Reference symbols', 'OFDM symbol index'),
                          ('Echo symbols', 'OFDM symbol index'),
                          ('Correlation', 'OFDM symbol index'),
                          ('Range–Doppler (FFT)', 'Doppler frequency (Hz)'),
                          ('Range–Doppler (D-CLEAN)', 'Doppler frequency (Hz)'),
                          ('TDD active mask', 'Slot index')):
        widget = pg.PlotWidget(title=name)                           # Create a PyQtGraph plotting widget.
        widget.setLabel('bottom', 'Sample index' if 'symbols' in name else ('OFDM symbol index' if name == 'TDD active mask' else 'Range (m)'))      # Label the plot axis with its quantity and units.
        widget.setLabel('left', ylabel)                              # Label the plot axis with its quantity and units.
        image = pg.ImageItem(axisOrder='row-major')                  # Initialize the image item updated by radar snapshots.
        widget.addItem(image)                                        # Register an option or plot item with its associated container.
        widget.showGrid(x=False, y=False)                            # Establish the plot grid for easier reading.
        if name not in ('Reference symbols', 'Echo symbols', 'TDD active mask'):
            widget.setXRange(*DISPLAY_RANGE_M, padding=0)            # Set the visible horizontal coordinate interval.
        if name == 'TDD active mask':
            widget.setTitle('TDD grid | <span style="color:#46a4ff">DL</span> · '        # Update the plot heading for the currently displayed data.
                            '<span style="color:#ff8b46">UL</span> · '
                            '<span style="color:#b976f5">F</span> · '
                            '<span style="color:#37e1b3">SSB (DL)</span> | bright = active')
            widget.setXRange(0, 14, padding=0)                       # Set the visible horizontal coordinate interval.
            widget.setYRange(0, 40, padding=0)                       # Set the visible vertical coordinate interval.
            widget.getViewBox().invertY(True)
            widget.enableAutoRange(axis='xy', enable=False)
            widget.getAxis('bottom').setTicks([[(i+.5, str(i+1)) for i in range(14)]])
            widget.getAxis('left').setTicks([[(i+.5, str(i+1)) for i in range(40)]])
            for i in range(15):                                      # Iterate over the requested i indices.
                line = pg.InfiniteLine(pos=i, angle=90, pen=pg.mkPen((16, 20, 28), width=1))                 # Create a movable or fixed plot marker line.
                line.setZValue(2)
                widget.addItem(line, ignoreBounds=True)              # Register an option or plot item with its associated container.
            for i in range(41):                                      # Iterate over the requested i indices.
                line = pg.InfiniteLine(pos=i, angle=0, pen=pg.mkPen((16, 20, 28), width=1))                  # Create a movable or fixed plot marker line.
                line.setZValue(2)
                widget.addItem(line, ignoreBounds=True)              # Register an option or plot item with its associated container.
        if name in ('Range–Doppler (D-CLEAN)', 'Range–Doppler (FFT)'):
            cfar_points = pg.ScatterPlotItem(size=7, symbol='o',     # Initialize a scatter-marker layer separate from the image.
                                              pen=pg.mkPen('white',width=1),brush=None)
            widget.addItem(cfar_points)                              # Register an option or plot item with its associated container.
            page = QtWidgets.QWidget()                               # Create a parentable widget or page container.
            page_layout = QtWidgets.QVBoxLayout(page)                # Arrange child controls vertically.
            page_layout.setContentsMargins(0, 0, 0, 0)               # Set the left, top, right and bottom layout margins in pixels.
            page_layout.setSpacing(2)                                # Control the pixel gap between neighboring layout items.
            only_cfar = QtWidgets.QCheckBox('CFAR detections only (hide cells below threshold)')             # Create a boolean on/off control.
            only_cfar.setChecked(bool(config.CFAR_DETECTIONS_ONLY_DEFAULT))              # Initialize or synchronize the checkbox state.
            page_layout.addWidget(only_cfar)                         # Place only_cfar in page_layout.
            page_layout.addWidget(widget, 1)                         # Give the plot all spare vertical space.
            tabs[name] = (page, image, cfar_points, only_cfar, widget)                   # Group related values in an immutable tuple.
        else:
            tabs[name] = (widget, image)                             # Group related values in an immutable tuple.

    # Initialize the integrated delay-profile plot.
    # It displays magnitude, range and optional threshold independently of the RD image.
    profile_plot = pg.PlotWidget(title='Integrated delay profile')   # Create a PyQtGraph plotting widget.
    profile_plot.setLabel('bottom', 'Range (m)')                     # Label the plot axis with its quantity and units.
    profile_plot.setLabel('left', 'Relative magnitude (dB)')         # Label the plot axis with its quantity and units.
    profile_plot.setXRange(*DISPLAY_RANGE_M, padding=0)              # Set the visible horizontal coordinate interval.
    profile_plot.setYRange(-80, 25, padding=0)                       # Set the visible vertical coordinate interval.
    profile_plot.setLimits(xMin=DISPLAY_RANGE_M[0], xMax=DISPLAY_RANGE_M[1],             # Constrain the permissible plot-axis bounds.
                           yMin=-80, yMax=25)
    profile_plot.enableAutoRange(axis='xy', enable=False)            # Select whether plot bounds update automatically from data.
    profile_plot.showGrid(x=True, y=True)                            # Establish the plot grid for easier reading.
    curve = profile_plot.plot(pen=pg.mkPen('cyan', width=2))
    target_markers = pg.ScatterPlotItem(size=11, symbol='o',         # Initialize a scatter-marker layer separate from the image.
                                        brush=pg.mkBrush('magenta'),
                                        pen=pg.mkPen('white', width=1))
    profile_plot.addItem(target_markers)                             # Register an option or plot item with its associated container.
    peak_line = pg.InfiniteLine(angle=90, pen=pg.mkPen('yellow', width=1))               # Create a movable or fixed plot marker line.
    profile_plot.addItem(peak_line)                                  # Register an option or plot item with its associated container.
    peak_line.setVisible(config.SHOW_PEAK_LINE)                      # Toggle whether the visual item is drawn.
    pre_mti_curve = profile_plot.plot(pen=pg.mkPen((130,130,130),width=1))
    threshold_curve = profile_plot.plot(pen=pg.mkPen('yellow',width=1))
    tabs['Delay profile'] = (profile_plot, (curve, peak_line, target_markers,            # Group related values in an immutable tuple.
                                          pre_mti_curve, threshold_curve))

    # Construct the target report table and labels.
    # Rows are populated from the published target list.
    report_page = QtWidgets.QWidget()                                # Create a parentable widget or page container.
    report_layout = QtWidgets.QVBoxLayout(report_page)               # Arrange child controls vertically.
    report_layout.addWidget(QtWidgets.QLabel(                        # Add the 'Local peaks in integrated delay profile; Doppler = strongest RD bin at each range. Peaks use the post-MTI profile when enabled; CFAR status is tested on final CLEAN RD power.' caption to report_layout.
        'Local peaks in integrated delay profile; Doppler = strongest RD bin at each range. '
        'Peaks use the post-MTI profile when enabled; CFAR status is tested on final CLEAN RD power.'))
    report_table = QtWidgets.QTableWidget(0, 7)                      # Initialize the target table with the requested rows and columns.
    report_table.setHorizontalHeaderLabels([                         # Configure the names of the target table columns.
        'Target', 'Delay bin', 'Range (m)', 'Doppler (Hz)',
        'Relative level (dB)', 'Prominence (dB)', 'CFAR'])
    report_table.setAlternatingRowColors(True)
    report_table.horizontalHeader().setStretchLastSection(True)
    report_layout.addWidget(report_table)                            # Place report_table in report_layout.
    tabs['Targets report'] = (report_page, report_table)             # Group related values in an immutable tuple.
    return tabs                                                      # Expose the tabs to the next stage.


# Render the requested radar snapshot in its corresponding view.
# The GUI updates image colors, profile curves or target cells only for that page.
def update_sensing_views(views, snapshot, visible_view=None, *, display_range_m=None,
                         doppler_unit='Hz', doppler_limit_hz=1000.0, carrier_hz=config.CENTER_FREQUENCY, rd_scale=None):
    """Configurable physical axes and peak-relative RD color scaling.

    Display transforms never modify the complex processing arrays.
    """
    display_range = DISPLAY_RANGE_M if display_range_m is None else display_range_m
    factor = 299792458.0 / (2 * carrier_hz) if doppler_unit == 'm/s' else 1.0
    # Perform the selected axes even before the first CPI arrives.
    # Only the visible RD page needs coordinate or image updates.
    for name in ('Range–Doppler (D-CLEAN)', 'Range–Doppler (FFT)'):
        if name not in views or visible_view not in (None, name):
            continue
        plot = views[name][4] if len(views[name]) > 4 else views[name][0]
        axes_key = (tuple(display_range), doppler_unit, doppler_limit_hz, carrier_hz)    # Group related values in an immutable tuple.
        if getattr(plot, '_sensing_axes_key', None) != axes_key:
            plot.setLabel('left', 'Radial velocity (m/s)' if doppler_unit == 'm/s' else 'Doppler frequency (Hz)')                # Label the plot axis with its quantity and units.
            plot.setLimits(yMin=-1000 * factor, yMax=1000 * factor)  # Constrain how far the plot can pan or zoom.
            plot.setXRange(*display_range, padding=0)                # Set the visible horizontal coordinate interval.
            plot.setYRange(-doppler_limit_hz * factor, doppler_limit_hz * factor, padding=0)                 # Set the visible vertical coordinate interval.
            plot._sensing_axes_key = axes_key
    if snapshot is None:
        return
    range_axis = snapshot.get('range_axis_m')                        # Look up the requested key, using the default if missing.
    step_m = float(range_axis[1] - range_axis[0]) if range_axis is not None and len(range_axis) > 1 else RANGE_STEP_M            # Compute spacing between adjacent physical range bins.
    rd_keys = {'rd', 'rd_tapered'}
    for name, key in (('Reference symbols', 'ref'), ('Echo symbols', 'echo'),
                      ('Correlation', 'corr'), ('Range–Doppler (D-CLEAN)', 'rd'),
                      ('Range–Doppler (FFT)', 'rd_tapered'), ('TDD active mask', 'mask')):
        if key not in snapshot or (visible_view is not None and name != visible_view):
            continue
        view = views[name]
        image = view[1]
        values = snapshot[key]
        if key in rd_keys:
            n = int(snapshot.get("clean_iterations",0))              # Convert the input to an integer.
            (view[4] if len(view) > 4 else view[0]).setTitle(f"Waveform-aware Doppler CLEAN (max {n} per range bin)" if key == "rd" and n else ("D-CLEAN disabled — FFT baseline" if key == "rd" else "Phase-compensated column-wise FFT baseline"))     # Update the plot heading for the currently displayed data.
            finite = values[np.isfinite(values)]
            peak = float(finite.max()) if finite.size else 0.0
            reference, low, high = (peak, *WATERFALL_DB_RANGE) if rd_scale is None else rd_scale
            display = values - reference
            if len(view) > 4 and view[3].isChecked():
                detection_mask = snapshot.get('cfar_detection_mask' if key == 'rd' else 'cfar_tapered_mask')                     # Load the complete 2D CFAR decision mask for optional filtering.
                if detection_mask is not None and detection_mask.shape == display.shape:
                    display = np.where(detection_mask, display, low)                     # Choose values elementwise according to the boolean condition.
            image.setImage(_to_rgb(display, low, high), autoLevels=False)                # Replace the plotted image pixels.
            f = snapshot['frequencies'] * factor
            step = float(f[1] - f[0]) if len(f) > 1 else 1.0
            image.setRect(-step_m / 2, float(f[0] - step / 2), values.shape[1] * step_m, float(len(f) * step))                   # Map image pixels onto physical plot coordinates.
        else:
            if key == 'mask':
                image.setImage(tdd_grid_rgb(values), autoLevels=False)                   # Replace the plotted image pixels.
            else:
                finite = values[np.isfinite(values)]
                if finite.size:
                    low, high = np.percentile(finite, [5, 99.5])     # Calculate the requested percentile of the numerical values.
                    low, high = float(low), float(high)
                    if high <= low:
                        low -= 0.5                                   # Subtract the contribution from low in place.
                        high += 0.5
                else:
                    low, high = 0.0, 1.0
                image.setImage(_to_rgb(values, low, high), autoLevels=False)             # Replace the plotted image pixels.
            xscale = step_m if key == 'corr' else 1.0
            image.setRect(-step_m / 2 if key == 'corr' else 0, 0, values.shape[1] * xscale, values.shape[0])                     # Map image pixels onto physical plot coordinates.
            if key == 'corr':
                view[0].setXRange(*display_range, padding=0)         # Set the visible horizontal coordinate interval.

    for name, point_key in (('Range–Doppler (D-CLEAN)', 'cfar_plot_detections'), ('Range–Doppler (FFT)', 'cfar_tapered_points')):
        if name not in views or len(views[name]) < 5 or visible_view not in (None, name):
            continue
        points = views[name][2]
        candidates = np.asarray(snapshot.get(point_key, np.empty((0,2))), dtype=int).reshape(-1,2)           # Reinterpret the array dimensions without changing sample order.
        if config.CFAR_SHOW_DETECTIONS and views[name][3].isChecked() and candidates.size:
            candidates = candidates[:int(config.CFAR_MAX_PLOT_DETECTIONS)]               # Select the requested contiguous slice from the source sequence.
            freq = np.asarray(snapshot['frequencies']) * factor
            ranges = np.asarray(snapshot['range_axis_m'])            # View or convert the input as a NumPy array, copying only when required.
            points.setData(x=ranges[candidates[:,1]], y=freq[candidates[:,0]])           # Replace the curve or marker data without creating a new plot item.
        else:
            points.clear()                                           # Clear the stored object state for the next update.

    profile = np.asarray(snapshot.get('profile', np.empty(0)))       # View or convert the input as a NumPy array, copying only when required.
    if profile.size and visible_view in (None, 'Delay profile'):
        peak_bin = int(np.argmax(profile))                           # Convert the input to an integer.
        peak = max(float(profile[peak_bin]), np.finfo(float).tiny)   # Select the greatest of the input values.
        relative_db = 20 * np.log10(np.maximum(profile.astype(float) / peak, 1e-12))     # Express integrated profile magnitude relative to its own maximum.
        x = np.asarray(range_axis) if range_axis is not None else np.arange(profile.size) * step_m
        plot, (curve, marker, target_markers, pre_mti_curve, threshold_curve) = views['Delay profile']
        visible = (x >= display_range[0]) & (x <= display_range[1])  # Choose profile points inside the configured plotting range.
        curve.setData(x[visible], relative_db[visible])              # Replace the curve or marker data without creating a new plot item.
        pre = np.asarray(snapshot.get('profile_pre_mti',np.empty(0)))                    # View or convert the input as a NumPy array, copying only when required.
        if pre.size == profile.size and bool(snapshot.get('mti_enabled',False)):
            pre_mti_curve.setData(x[visible],20*np.log10(np.maximum(pre.astype(float)[visible]/peak,1e-12)))                     # Replace the curve or marker data without creating a new plot item.
        else:
            pre_mti_curve.clear()                                    # Clear the stored object state for the next update.
        if config.CFAR_SHOW_RANGE_THRESHOLD:
            from dsp.ca_cfar import ca_cfar_1d_profile               # Estimate adaptive CFAR thresholds and detection masks.
            profile_threshold, profile_valid = ca_cfar_1d_profile(   # Fit a CFAR threshold on the integrated delay-profile power.
                profile, x,
                training=int(config.CFAR_1D_TRAINING_RANGE),
                guard=int(config.CFAR_1D_GUARD_RANGE),
                pfa=float(config.CFAR_1D_PFA),
                max_range_m=float(display_range[1]),
                edge_aware=bool(config.CFAR_1D_EDGE_AWARE_RANGE))
            threshold_db = np.full(profile.shape, np.nan, dtype=float)                   # Reserve an array initialized to the requested fill value.
            threshold_db[profile_valid] = 20 * np.log10(
                np.maximum(profile_threshold[profile_valid] / peak, 1e-12))
            threshold_curve.setData(x[visible], threshold_db[visible])                   # Replace the curve or marker data without creating a new plot item.
        else:
            threshold_curve.clear()                                  # Clear the stored object state for the next update.
        marker.setPos(float(x[peak_bin]))                            # Move the plotted line or item to the requested coordinate.
        plot.enableAutoRange(axis='xy', enable=False)                # Select whether plot bounds update automatically from data.
        plot.setLimits(xMin=display_range[0], xMax=display_range[1])                     # Constrain how far the plot can pan or zoom.
        plot.setXRange(*display_range, padding=0)                    # Set the visible horizontal coordinate interval.
        plot.setYRange(-80, 25, padding=0)                           # Set the visible vertical coordinate interval.
        plot.setTitle(f'Integrated delay profile | peak bin {peak_bin} | {x[peak_bin]:.1f} m')               # Update the plot heading for the currently displayed data.
        targets = np.asarray(snapshot.get('targets', np.empty((0, 6))), dtype=np.float32).reshape(-1, 6)     # Reinterpret the array dimensions without changing sample order.
        if targets.size:
            bins = targets[:, 0].astype(int)                         # Convert array values to int.
            target_markers.setData(x=targets[:, 1], y=relative_db[bins])                 # Replace the curve or marker data without creating a new plot item.
        else:
            target_markers.clear()                                   # Clear the stored object state for the next update.

    if 'Targets report' in views and visible_view in (None, 'Targets report'):
        table = views['Targets report'][1]
        targets = np.asarray(snapshot.get('targets', np.empty((0, 6))), dtype=np.float32).reshape(-1, 6)     # Reinterpret the array dimensions without changing sample order.
        rows = tuple((f'T{i + 1}', f'{int(delay_bin)}', f'{range_m:.1f}',                # Gather the elements into an immutable ordered tuple.
                      f'{doppler_hz:+.1f}', f'{relative_level:.1f}', f'{prominence:.1f}',
                      'YES' if cfar_passed else 'NO')
                     for i, (delay_bin, range_m, doppler_hz, relative_level, prominence, cfar_passed)
                     in enumerate(targets))
        if rows != getattr(table, '_last_target_rows', None):
            table.setRowCount(len(rows))                             # Resize the number of target report rows.
            for i, values in enumerate(rows):                        # Iterate over values together with their indices.
                for j, value in enumerate(values):                   # Iterate over values together with their indices.
                    table.setItem(i, j, QtWidgets.QTableWidgetItem(value))               # Insert an item into the requested table cell.
            table._last_target_rows = rows                           # Keep the input last target rows in this object.
