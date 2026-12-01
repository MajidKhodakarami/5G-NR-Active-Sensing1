"""Dual-source 5G sensing GUI: FC32/SC16 offline replay or live B210."""

# Select compatible Linux Qt environment settings.
# Establish the backend before importing Qt widgets.
import os                                                            # Process environment and operating-system utilities.
import sys                                                           # Interpreter arguments and platform detection.
if sys.platform.startswith('linux'):
    for key in ('GSETTINGS_SCHEMA_DIR','GTK_PATH','GTK_EXE_PREFIX','GTK_MODULES','GTK_IM_MODULE_FILE','GIO_MODULE_DIR'):
        os.environ.pop(key, None)                                    # Discard and return the selected entry.
    os.environ['QT_QPA_PLATFORM'] = 'xcb'                            # Choose the X11-compatible Qt backend before importing Qt.
    os.environ['QT_QPA_PLATFORMTHEME'] = ''                          # Turn off inherited platform-theme selection.
    os.environ['QT_STYLE_OVERRIDE'] = 'Fusion'                       # Request Qt's Fusion widget style.


# Read concurrency, numerical and GUI dependencies.
# Project helpers connect the radio, worker threads and display state.
import queue                                                         # Thread-safe bounded queues and Empty/Full exceptions.
import threading                                                     # Thread synchronization primitives and cooperative shutdown.
import traceback                                                     # Format worker failures with their call stack.
from pathlib import Path                                             # Path objects simplify portable file and directory operations.
import numpy as np                                                   # Numerical arrays, broadcasting and complex IQ calculations.
import pyqtgraph as pg                                               # Fast numerical plots and image display.
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets                    # Qt widgets, timers, event handling and drawing through the selected binding.
from read_data import read_data, create_source, iq_file_format, usrp_device_args, selected_usrp_serial       # Build input sources and transfer indexed IQ blocks.
from online_receiver import run_online_receiver                      # Isolate live UHD setup and streaming from the GUI.
from process_data import ProcessData                                 # Run synchronization and numerical radar worker threads.
from raw_iq_recorder import RawIQRecorder                            # Write paired raw IQ asynchronously with metadata.
import config                                                        # Startup configuration shared by the GUI and numerical pipeline.
from frame_player import FramePlayer                                 # Manage completed-frame history and display navigation.
from acquisition_pause import AcquisitionPause                       # Coordinate acquisition pause and single-CPI stepping.
from rd_color_scale import rd_color_scale                            # Calculate a shared relative dB scale for both RD views.
from status_label import StatusLabel                                 # Display changing status without resizing the layout.
from sensing_state import SensingState                               # Publish thread-safe numerical snapshots and monitoring counters.
from dsp.tdd_mask import build_tdd_mask                              # Generate the physical TDD grid and radar eligibility mask.
from dsp.nr_profile import get_nr_profile                            # Use one shared physical OFDM timing model for each sample rate.
import update_plots as plots_module                                  # Build and refresh PyQtGraph sensing and receiver views.
from update_plots import (PSSScope, update_plots, generate_iq_plot,  # Build and refresh PyQtGraph sensing and receiver views.
                          generate_trigger_controls)


# Configure the radio sample rate, tuning and channel gains.
# These values configure acquisition and matching scope axes.
sample_rate = config.SAMPLE_RATE                                     # Startup rate; users can select either NR profile before Start.
center_frequency = config.CENTER_FREQUENCY                           # Default carrier frequency in Hz.

rx_gain1 = config.RX_GAIN1                                           # Configure the reference-channel receiver gain in dB.
rx_gain2 = config.RX_GAIN2                                           # Configure the echo-channel receiver gain in dB.

num_rx_antennas = 2                                                  # Acquire two synchronized receiver channels.
figure_update_time = 100                                             # GUI display timer interval in milliseconds; the workers run independently.

# Construct the application, wire controls and launch the worker threads.
# Qt handles display events while acquisition and processing run independently.
def main():
    session_frequency = center_frequency                             # Track the active or most recent session carrier in hertz.
    session_rate = sample_rate                                       # Track the active or most recent session sample rate in samples/s.

    # Initialize shared shutdown state, IQ queue and processing objects.
    # The receiver and PSS worker communicate through the bounded queue.
    stop_event = threading.Event()                                   # Share a thread-safe shutdown signal between background workers.
    data_queue = queue.Queue(maxsize=int(config.PSS_QUEUE_BLOCKS))   # Initialize the bounded receive-to-PSS queue.
    state = SensingState(sample_rate=sample_rate)                    # Construct synchronized snapshots and monitoring counters.
    refs = config.REF_FILES_DIR                                      # Live processing uses the external sibling RefFiles templates.
    # Initialize idle GUI settings using the available PSS templates.
    # Offline may use bundled templates; a live session requires the external reference bank.
    profile = get_nr_profile(sample_rate)                            # Retrieve the shared CP and symbol timing for the selected sample rate.
    external_ready = all((refs / f'pss_nid2_{nid}_{profile.pss_length}.fc32').is_file()
                         for nid in range(3))
    initial_refs = refs if external_ready else Path(__file__).resolve().parent / 'pss_refs'                  # Use bundled PSS only when the external startup template bank is incomplete.
    try:
        processor = ProcessData(initial_refs, sample_rate, state)    # Prepare idle GUI controls without a running radio.
    except (OSError, ValueError):
        # Fall back to bundled templates if the idle processor cannot load external references.
        # Starting an actual session revalidates the selected source and its template bank.
        processor = ProcessData(Path(__file__).resolve().parent / 'pss_refs', sample_rate, state)

    # Construct the Qt application and main window layout.
    # All GUI controls and plots are children of this application.
    app = QtWidgets.QApplication(sys.argv)                           # Prepare Qt with the current command-line arguments.
    window = QtWidgets.QWidget()                                     # Initialize the top-level application widget.
    window.setWindowTitle('Sensing using 5G signals')                # Configure the title shown on the application window.
    layout = QtWidgets.QVBoxLayout(window)                           # Stack controls above the tab pages in a vertical layout.

    layout.setContentsMargins(4, 4, 4, 4)                            # Set the left, top, right and bottom layout margins in pixels.
    layout.setSpacing(3)                                             # Control the pixel gap between neighboring layout items.

    # Split source selection from radar settings in a compact upper tab bar.
    # The independent plot tabs and status indicators remain outside these pages.
    controls_tabs = QtWidgets.QTabWidget()                           # Create a tabbed container with one visible page at a time.
    controls_tabs.setObjectName('controlTabs')                       # Give the widget a stable Qt object name for styles and tests.
    controls_tabs.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,                  # Tell Qt whether this widget may expand or shrink in its layout.
                                QtWidgets.QSizePolicy.Policy.Maximum)
    acquisition_page = QtWidgets.QWidget()                           # Create a parentable widget or page container.
    acquisition_layout = QtWidgets.QVBoxLayout(acquisition_page)     # Arrange child controls vertically.
    settings_page = QtWidgets.QWidget()                              # Create a parentable widget or page container.
    settings_layout = QtWidgets.QVBoxLayout(settings_page)           # Arrange child controls vertically.
    for page_layout in (acquisition_layout, settings_layout):
        page_layout.setContentsMargins(4, 3, 4, 3)                   # Set the left, top, right and bottom layout margins in pixels.
        page_layout.setSpacing(3)                                    # Control the pixel gap between neighboring layout items.
    controls_tabs.addTab(acquisition_page, 'Acquisition')            # Add acquisition_page as a selectable page in controls_tabs.
    controls_tabs.addTab(settings_page, 'Settings')                  # Add settings_page as a selectable page in controls_tabs.
    controls_tabs.setCurrentIndex(0)                                 # Access the acquisition page by default.
    layout.addWidget(controls_tabs)                                  # Place controls_tabs in layout.

    # Color action buttons consistently, including hover and disabled states.
    # The disabled style distinguishes unavailable actions from active actions.
    def action_style(color, hover, pressed):
        return (f'QPushButton {{ background-color: {color}; color: white; '
                'font-weight: bold; border: 1px solid transparent; border-radius: 4px; padding: 5px 14px; }'
                f'QPushButton:hover {{ background-color: {hover}; }}'
                f'QPushButton:pressed {{ background-color: {pressed}; }}'
                'QPushButton:disabled { background-color: #777777; color: #dddddd; }')
    green_action = action_style('#218838', '#269d42', '#17652a')
    red_action = action_style('#c62828', '#dc3434', '#982020')
    amber_action = action_style('#a45c08', '#bd7213', '#854805')

    # Choose the acquisition source and device before starting a session.
    # These widgets remain editable while stopped and are locked during streaming.
    source_box = QtWidgets.QWidget()                                 # Create a parentable widget or page container.
    source_layout = QtWidgets.QGridLayout(source_box)                # Arrange controls in rows and columns.
    source_layout.setContentsMargins(0, 0, 0, 0)                     # Set the left, top, right and bottom layout margins in pixels.
    source_layout.setHorizontalSpacing(5)                            # Set the horizontal distance between grid cells.
    source_layout.setVerticalSpacing(3)                              # Set the vertical distance between grid rows.
    mode_control = QtWidgets.QComboBox()                             # Create a drop-down control that stores a selected option.
    mode_control.setObjectName('acquisitionMode')                    # Give the widget a stable Qt object name for styles and tests.
    mode_control.addItems(['Online', 'Offline'])                     # Populate the combo box with the available text choices.
    mode_control.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)       # Tell Qt whether this widget may expand or shrink in its layout.
    mode_control.setCurrentText(str(config.MODE).capitalize())       # Select the matching item text in the combo box.
    serial_control = QtWidgets.QLineEdit(str(config.USRP_SERIAL))    # Create a single-line editable text field.
    serial_control.setObjectName('usrpSerial')                       # Give the widget a stable Qt object name for styles and tests.
    serial_control.setToolTip('Specific B210 serial number; used only when Auto is unchecked.')              # Expose explanatory text when the pointer hovers over the control.
    serial_auto = QtWidgets.QCheckBox('Auto')                        # Create a boolean on/off control.
    serial_auto.setObjectName('usrpSerialAuto')                      # Give the widget a stable Qt object name for styles and tests.
    serial_auto.setChecked(bool(config.USRP_AUTO))                   # Initialize or synchronize the checkbox state.
    serial_auto.setToolTip('Ignore the serial number and let UHD select an available B210.')                 # Expose explanatory text when the pointer hovers over the control.
    serial_box = QtWidgets.QWidget()                                 # Create a parentable widget or page container.
    serial_layout = QtWidgets.QHBoxLayout(serial_box)                # Arrange child controls horizontally.
    serial_layout.setContentsMargins(0, 0, 0, 0)                     # Set the left, top, right and bottom layout margins in pixels.
    serial_layout.setSpacing(5)                                      # Control the pixel gap between neighboring layout items.
    # Keep the serial field and Auto checkbox in one fixed-width group.
    # The surrounding acquisition row can resize without separating the related controls.
    serial_auto.setFixedWidth(serial_auto.sizeHint().width())        # Keep the control width independent of window resizing.
    serial_control.setFixedWidth(150)                                # Keep the control width independent of window resizing.
    serial_layout.addWidget(serial_auto)                             # Place serial_auto in serial_layout.
    serial_layout.addWidget(serial_control)                          # Place serial_control in serial_layout.
    serial_box.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)         # Tell Qt whether this widget may expand or shrink in its layout.
    start_button = QtWidgets.QPushButton('Start')                    # Create a clickable control that emits a signal when activated.
    stop_button = QtWidgets.QPushButton('Stop')                      # Create a clickable control that emits a signal when activated.
    pause_button = QtWidgets.QPushButton('Pause')                    # Create a clickable control that emits a signal when activated.
    pause_button.setObjectName('pauseAcquisition')                   # Give the widget a stable Qt object name for styles and tests.
    pause_button.setStyleSheet(amber_action)                         # Apply Qt style rules to this widget and its child states.
    pause_button.setToolTip('Offline: pause file reading and processing. Online: keep USRP/PSS running, pause radar DSP.')       # Expose explanatory text when the pointer hovers over the control.
    start_button.setObjectName('startAcquisition')                   # Give the widget a stable Qt object name for styles and tests.
    stop_button.setObjectName('stopAcquisition')                     # Give the widget a stable Qt object name for styles and tests.
    start_button.setStyleSheet(green_action)                         # Apply Qt style rules to this widget and its child states.
    stop_button.setStyleSheet(red_action)                            # Apply Qt style rules to this widget and its child states.
    # Reserve the same geometry for Start, Pause/Resume and Stop.
    # Measure the longer Resume label first to prevent resizing during a session.
    pause_button.setText('Resume')                                   # Refresh the displayed text without changing its numerical data.
    action_width = max(b.sizeHint().width() for b in (start_button, pause_button, stop_button))              # Find the largest value in the requested array region.
    action_height = max(b.sizeHint().height() for b in (start_button, pause_button, stop_button))            # Find the largest value in the requested array region.
    pause_button.setText('Pause')                                    # Refresh the displayed text without changing its numerical data.
    for button in (start_button, pause_button, stop_button):
        button.setFixedSize(action_width, action_height)             # Fix both widget dimensions to keep toolbar geometry stable.
    source_status = StatusLabel('Stopped — select input and press Start')                # Create a single-line label with stable geometry.
    acquisition_row = QtWidgets.QHBoxLayout()                        # Arrange child controls horizontally.
    acquisition_row.setSpacing(5)                                    # Control the pixel gap between neighboring layout items.
    for item in (QtWidgets.QLabel('Mode:'), mode_control, QtWidgets.QLabel('USRP serial:'), serial_box, start_button, pause_button, stop_button):
        acquisition_row.addWidget(item)                              # Place item in acquisition_row.
    acquisition_row.addWidget(source_status, 1)                      # Place source_status in acquisition_row.
    source_layout.addLayout(acquisition_row, 0, 0, 1, 8)             # Place acquisition_row in source_layout.
    offline_fields = []                                              # Start an empty list for the results collected below.
    offline_browse = []                                              # Start an empty list for the results collected below.
    for row, (label, default) in enumerate((('CH0 reference:', config.OFFLINE_REF_FILE),                     # Visit each value with its zero-based loop index.
                                            ('CH1 echo:', config.OFFLINE_ECHO_FILE)), 1):
        field = QtWidgets.QLineEdit(str(default))                    # Create a single-line editable text field.
        field.setObjectName('offlineReference' if row == 1 else 'offlineEcho')           # Give the widget a stable Qt object name for styles and tests.
        browse = QtWidgets.QPushButton('Browse…')                    # Create a clickable control that emits a signal when activated.
        fmt = QtWidgets.QLabel()                                     # Create a label for text or a control caption.
        offline_fields.append(field)                                 # Append this item to the collection in chronological order.
        offline_browse.append(browse)                                # Append this item to the collection in chronological order.
        source_layout.addWidget(QtWidgets.QLabel(label), row, 0)     # Insert a widget into its layout; grid arguments specify its placement.
        source_layout.addWidget(field, row, 1, 1, 4)                 # Place field in source_layout.
        source_layout.addWidget(browse, row, 5)                      # Place browse in source_layout.
        source_layout.addWidget(fmt, row, 6)                         # Place fmt in source_layout.

        # Show the selected recording format next to its path.
        # The file extension determines which raw IQ decoder the offline reader uses.
        def update_format(text, label=fmt):
            try:
                label.setText(iq_file_format(text.strip()).upper())  # Refresh the displayed text without changing its numerical data.
            except ValueError:
                label.setText('Unsupported extension')               # Refresh the displayed text without changing its numerical data.
        field.textChanged.connect(update_format)                     # Run update_format when Qt emits the textChanged signal.
        update_format(field.text())

        # Open a file-selection dialog for one offline IQ channel.
        # The selected path is copied into its editable field without changing the other channel.
        def browse_iq(checked=False, field=field):
            initial = Path(field.text()).expanduser()
            if not initial.is_absolute():
                initial = Path(__file__).resolve().parent / initial
            if not initial.exists():
                initial = initial.parent
            chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
                window, 'Select channel IQ recording', str(initial),
                'IQ recordings (*.fc32 *.sc16 *.FC32 *.SC16);;All files (*)')
            if chosen:
                field.setText(chosen)                                # Refresh the displayed text without changing its numerical data.
        browse.clicked.connect(browse_iq)                            # Run browse_iq when Qt emits the clicked signal.
    # Select radio parameters before launching a new session.
    # Frequency also controls the monostatic Doppler-to-speed conversion for replay.
    radio_row = QtWidgets.QHBoxLayout()                              # Arrange child controls horizontally.
    radio_row.setSpacing(4)                                          # Control the pixel gap between neighboring layout items.
    sample_rate_control = QtWidgets.QComboBox()                      # Create a drop-down control that stores a selected option.
    sample_rate_control.setObjectName('sampleRateMHz')               # Give the widget a stable Qt object name for styles and tests.
    sample_rate_control.addItem('15.36 MS/s — 10 MHz / 24 PRBs', 15.36e6)                # Register an option or plot item with its associated container.
    sample_rate_control.addItem('30.72 MS/s — 20 MHz / 51 PRBs', 30.72e6)                # Register an option or plot item with its associated container.
    sample_rate_control.setCurrentIndex(0 if np.isclose(sample_rate, 15.36e6) else 1)    # Choose the initial item or tab by its zero-based index.
    sample_rate_control.setToolTip('Selecting a rate also fills matching ../RefFiles offline filenames. Browse or edit either path afterward.')      # Expose explanatory text when the pointer hovers over the control.
    frequency_control = QtWidgets.QDoubleSpinBox()                   # Create a numeric input for floating-point values.
    frequency_control.setObjectName('centerFrequencyMHz')            # Give the widget a stable Qt object name for styles and tests.
    frequency_control.setDecimals(3)                                 # Choose the number of decimal places shown in the numeric control.
    frequency_control.setRange(70.0, 6000.0)                         # B210 nominal RF tuning range in MHz.
    frequency_control.setValue(center_frequency / 1e6)               # Initialize or refresh the value in the input control.
    frequency_control.setSingleStep(0.1)                             # Choose how much one spin-box arrow press changes the value.
    frequency_control.setSuffix(' MHz')                              # Display units after the numeric value.
    frequency_control.setToolTip('RF tuning when online; carrier used for velocity conversion when offline.')                    # Expose explanatory text when the pointer hovers over the control.
    gain_controls = []                                               # Start an empty list for the results collected below.
    for channel, default in enumerate((rx_gain1, rx_gain2), 1):      # Visit each value with its zero-based loop index.
        gain = QtWidgets.QDoubleSpinBox()                            # Create a numeric input for floating-point values.
        gain.setObjectName(f'rxGain{channel}')                       # Give the widget a stable Qt object name for styles and tests.
        gain.setDecimals(1)                                          # Choose the number of decimal places shown in the numeric control.
        gain.setRange(0.0, 76.0)                                     # Nominal B210 receive gain range.
        gain.setValue(default)                                       # Initialize or refresh the value in the input control.
        gain.setSingleStep(1.0)                                      # Choose how much one spin-box arrow press changes the value.
        gain.setSuffix(' dB')                                        # Display units after the numeric value.
        gain_controls.append(gain)                                   # Append this item to the collection in chronological order.
    sample_rate_label = QtWidgets.QLabel('Sample rate:')             # Hide this label with its field during acquisition.
    for label, control in (('Sample rate:', sample_rate_control),
                           ('Center frequency:', frequency_control),
                           ('RX1 gain:', gain_controls[0]), ('RX2 gain:', gain_controls[1])):
        radio_row.addWidget(sample_rate_label if control is sample_rate_control else QtWidgets.QLabel(label))                    # Insert a widget into its layout; grid arguments specify its placement.
        radio_row.addWidget(control)                                 # Place control in radio_row.
    radio_row.addStretch()                                           # Insert expandable space so controls stay grouped on the opposite side.
    source_layout.addLayout(radio_row, 3, 0, 1, 7)                   # Place radio_row in source_layout.
    source_layout.setColumnStretch(7, 1)                             # Assign spare horizontal grid space according to this stretch weight.
    acquisition_layout.addWidget(source_box)                         # Place source_box in acquisition_layout.

    # Construct compact recording controls in the Settings tab.
    # The recording status follows the live acquisition session independently of tab selection.
    record_row = QtWidgets.QHBoxLayout()                             # Arrange child controls horizontally.
    record_row.setSpacing(4)                                         # Control the pixel gap between neighboring layout items.
    record_button = QtWidgets.QPushButton('Start raw IQ recording')  # Create a clickable control that emits a signal when activated.
    record_button.setObjectName('recordIQ')                          # Give the widget a stable Qt object name for styles and tests.
    record_button.setStyleSheet(green_action)                        # Apply Qt style rules to this widget and its child states.
    record_directory = QtWidgets.QLineEdit(str(config.RECORD_DIRECTORY))                 # Initialize an editable single-line text field.
    record_directory.setMaximumWidth(320)                            # Preserve the folder address field compact.
    online_format = str(config.ONLINE_B210_FILE_TYPE).lower()
    record_directory.setToolTip(f'Folder for Log_YYYYMMDD_HHMMSS_mmm_partXXXX_ch0/ch1.{online_format} files')                    # Expose explanatory text when the pointer hovers over the control.
    record_browse = QtWidgets.QPushButton('Browse…')                 # Create a clickable control that emits a signal when activated.
    record_status = StatusLabel('Raw recording: OFF')                # Create a single-line label with stable geometry.
    record_row.addWidget(QtWidgets.QLabel('Raw IQ (' + str(config.ONLINE_B210_FILE_TYPE).upper() + '):'))    # Insert a widget into its layout; grid arguments specify its placement.
    record_row.addWidget(record_button)                              # Place record_button in record_row.
    record_row.addWidget(record_directory)                           # Place record_directory in record_row.
    record_row.addWidget(record_browse)                              # Place record_browse in record_row.
    record_row.addStretch()                                          # Leave unused row space to the right.
    settings_layout.addLayout(record_row)                            # Place record_row in settings_layout.
    settings_layout.addWidget(record_status)                         # Place record_status in settings_layout.


    # Establish detection range and presentation controls independently.
    # Range changes apply at the next CPI; Doppler settings only alter the plot axes.
    display_controls = QtWidgets.QHBoxLayout()                       # Arrange child controls horizontally.
    display_controls.setSpacing(4)                                   # Control the pixel gap between neighboring layout items.
    range_control = QtWidgets.QDoubleSpinBox()                       # Create a numeric input for floating-point values.
    range_control.setObjectName('maxDetectionRange')                 # Give the widget a stable Qt object name for styles and tests.
    range_control.setDecimals(1)                                     # Choose the number of decimal places shown in the numeric control.
    max_range = np.floor(299792458 * (get_nr_profile(sample_rate).short_symbol - 1) / (2 * sample_rate) * 10) / 10
    range_control.setRange(10.0, max_range)                          # Restrict the allowed or visible minimum and maximum values.
    range_control.setSingleStep(50.0)                                # Choose how much one spin-box arrow press changes the value.
    range_control.setSuffix(' m')                                    # Display units after the numeric value.
    range_control.setValue(config.MAX_DETECTION_RANGE_M)             # Initialize or refresh the value in the input control.

    # Recalculate the maximum valid delay range for the selected rate.
    # The shortest physical CP-inclusive symbol constrains linear-correlation delay.
    def update_rate_range_limit():
        selected = float(sample_rate_control.currentData())          # Convert the input to a floating-point number.
        g = get_nr_profile(selected)                                 # Retrieve the shared CP and symbol timing for the selected sample rate.
        maximum = np.floor(299792458.0 * (g.short_symbol - 1) / (2 * selected) * 10) / 10
        range_control.setMaximum(maximum)

    # Refresh the default input paths and range bounds after a rate change.
    # The new profile applies when a session is started; users may then override the paths.
    def update_rate_selection():
        # Switching rates restores the suggested files; subsequent manual edits remain untouched.
        # Each file is still independently editable and browsable in Offline mode.
        rate = float(sample_rate_control.currentData())              # Convert the input to a floating-point number.
        for field, path in zip(offline_fields, config.default_offline_files(rate)):      # Iterate over matching entries from the input sequences together.
            field.setText(str(path))                                 # Refresh the displayed text without changing its numerical data.
        update_rate_range_limit()

    sample_rate_control.currentIndexChanged.connect(lambda _: update_rate_selection())   # Connect the currentIndexChanged signal to a small inline callback.
    range_control.setToolTip('Maximum detection range; also limits downstream processing when range limiting is enabled.')       # Expose explanatory text when the pointer hovers over the control.
    range_control.valueChanged.connect(lambda value: processor.set_max_detection_range(value))               # Connect the valueChanged signal to a small inline callback.
    doppler_unit = QtWidgets.QComboBox()                             # Create a drop-down control that stores a selected option.
    doppler_unit.setObjectName('dopplerUnits')                       # Give the widget a stable Qt object name for styles and tests.
    doppler_unit.addItem('Frequency (Hz)', 'Hz')                     # Register an option or plot item with its associated container.
    doppler_unit.addItem('Speed (m/s)', 'm/s')                       # Register an option or plot item with its associated container.
    doppler_limit = QtWidgets.QSpinBox()                             # Create a numeric input for integer values.
    doppler_limit.setObjectName('dopplerDisplaySpan')                # Give the widget a stable Qt object name for styles and tests.
    doppler_limit.setRange(1, 1000)                                  # Restrict the allowed or visible minimum and maximum values.
    doppler_limit.setSingleStep(50)                                  # Choose how much one spin-box arrow press changes the value.
    doppler_limit.setValue(1000)                                     # Initialize or refresh the value in the input control.
    doppler_limit.setPrefix('±')                                     # Display a fixed prefix before the numeric value.
    doppler_limit.setSuffix(' Hz')                                   # Display units after the numeric value.
    speed_span = QtWidgets.QLabel()                                  # Create a label for text or a control caption.

    # Display the monostatic-equivalent speed span for the Doppler limit.
    # The active session carrier converts frequency to speed without changing the RD data.
    def update_speed_span():
        speed_span.setText(f'Equivalent ±{doppler_limit.value() * 299792458/(2 * session_frequency):.2f} m/s')                   # Refresh the displayed text without changing its numerical data.
    doppler_limit.valueChanged.connect(lambda _: update_speed_span())                    # Connect the valueChanged signal to a small inline callback.
    update_speed_span()
    for label, control in (('Max detection range:', range_control), ('Doppler axis:', doppler_unit),
                           ('Doppler display span:', doppler_limit)):
        display_controls.addWidget(QtWidgets.QLabel(label))          # Insert a widget into its layout; grid arguments specify its placement.
        display_controls.addWidget(control)                          # Place control in display_controls.
    display_controls.addWidget(speed_span)                           # Place speed_span in display_controls.
    display_controls.addStretch()                                    # Insert expandable space so controls stay grouped on the opposite side.
    settings_layout.addLayout(display_controls)                      # Place display_controls in settings_layout.

    # Construct radar workload controls in the Settings tab.
    # Qt signals change the processor settings at CPI boundaries.
    mti_controls = QtWidgets.QHBoxLayout()                           # Arrange child controls horizontally.
    mti_controls.setSpacing(4)                                       # Control the pixel gap between neighboring layout items.
    mti_checkbox = QtWidgets.QCheckBox('Enable FIR MTI')             # Create a boolean on/off control.
    mti_checkbox.setChecked(processor.sensing_config.enable_mti)     # Initialize or synchronize the checkbox state.
    mti_checkbox.toggled.connect(lambda value: processor.set_mti_enabled(value))         # Connect the toggled signal to a small inline callback.
    mti_controls.addWidget(mti_checkbox)                             # Place mti_checkbox in mti_controls.
    dpc_checkbox = QtWidgets.QCheckBox('Enable DPC')                 # Permit direct-path cancellation to be bypassed.
    dpc_checkbox.setChecked(processor.sensing_config.cancel_direct_path)                 # Load the configured initial DPC state.
    dpc_checkbox.setToolTip('Direct-path cancellation; applies to the next processed CPI. Uncheck for cable calibration.')       # Expose explanatory text when the pointer hovers over the control.
    dpc_checkbox.toggled.connect(lambda value: processor.set_dpc_enabled(value))         # Send the new flag to the current processor.
    mti_controls.addWidget(dpc_checkbox)                             # Place DPC immediately beside MTI.
    clean_checkbox = QtWidgets.QCheckBox('Enable D-CLEAN')           # Permit Doppler sidelobe restoration to be bypassed.
    clean_checkbox.setChecked(processor.sensing_config.enable_doppler_clean)             # Load the configured initial CLEAN state.
    clean_checkbox.setToolTip('Doppler CLEAN; applies to the next processed CPI. Unchecked uses the tapered map for detection.')                     # Expose explanatory text when the pointer hovers over the control.
    clean_checkbox.toggled.connect(lambda value: processor.set_clean_enabled(value))     # Send the new flag to the current processor.
    mti_controls.addWidget(clean_checkbox)                           # Place CLEAN beside DPC.
    clean_iterations_control = QtWidgets.QSpinBox()                  # Create a numeric input for integer values.
    clean_iterations_control.setRange(0,100)                         # Restrict the allowed or visible minimum and maximum values.
    clean_iterations_control.setValue(processor.sensing_config.doppler_clean_iterations)                     # Initialize or refresh the value in the input control.
    clean_iterations_control.setToolTip('Maximum D-CLEAN iterations per range bin; 0 is FFT baseline. Use 3 or 10 for comparison.')                  # Expose explanatory text when the pointer hovers over the control.
    clean_iterations_control.valueChanged.connect(lambda value: processor.set_clean_iterations(value))       # Connect the valueChanged signal to a small inline callback.
    mti_controls.addWidget(QtWidgets.QLabel('D-CLEAN iterations:'))  # Add the 'D-CLEAN iterations:' caption to mti_controls.
    mti_controls.addWidget(clean_iterations_control)                 # Place clean_iterations_control in mti_controls.
    mti_controls.addSpacing(5)                                       # Insert a fixed pixel gap between neighboring controls.
    mti_controls.addWidget(QtWidgets.QLabel("Process columns/slot:"))                    # Add the 'Process columns/slot:' caption to mti_controls.
    columns_per_slot_control = QtWidgets.QSpinBox()                  # Create a numeric input for integer values.
    columns_per_slot_control.setRange(1, 14)                         # Restrict the allowed or visible minimum and maximum values.
    columns_per_slot_control.setSingleStep(1)                        # Choose how much one spin-box arrow press changes the value.
    columns_per_slot_control.setValue(processor.sensing_config.columns_per_slot)         # Initialize or refresh the value in the input control.
    columns_per_slot_control.setToolTip("OFDM symbol columns processed per slot (1–14). Changes apply to the next processed CPI.")                   # Expose explanatory text when the pointer hovers over the control.
    columns_per_slot_control.valueChanged.connect(lambda value: processor.set_columns_per_slot(value))       # Connect the valueChanged signal to a small inline callback.
    mti_controls.addWidget(columns_per_slot_control)                 # Place columns_per_slot_control in mti_controls.
    mti_controls.addSpacing(5)                                       # Insert a fixed pixel gap between neighboring controls.
    mti_controls.addWidget(QtWidgets.QLabel("Process every N CPI:"))                     # Add the 'Process every N CPI:' caption to mti_controls.
    process_every_n_control = QtWidgets.QSpinBox()                   # Create a numeric input for integer values.
    process_every_n_control.setRange(1, 100000)                      # Restrict the allowed or visible minimum and maximum values.
    process_every_n_control.setSingleStep(1)                         # Choose how much one spin-box arrow press changes the value.
    process_every_n_control.setValue(processor.get_process_every_n_cpi())                # Initialize or refresh the value in the input control.
    process_every_n_control.setToolTip(                              # Expose explanatory text when the pointer hovers over the control.
        "Process one aligned radar CPI every N CPIs (1 = every CPI). "
        "Changes take effect at the next aligned CPI; PSS continues every block. Offline loops may rotate the selected CPI to avoid repeating the same samples.")
    process_every_n_control.valueChanged.connect(lambda value: processor.set_process_every_n_cpi(value))     # Connect the valueChanged signal to a small inline callback.
    mti_controls.addWidget(process_every_n_control)                  # Place process_every_n_control in mti_controls.
    mti_controls.addSpacing(5)                                       # Insert a fixed pixel gap between neighboring controls.

    # Construct the synchronization queue indicator.
    # The status timer reports backlog without consuming IQ.
    pss_queue_label = QtWidgets.QLabel()                             # Create a label for text or a control caption.
    pss_queue_label.setToolTip('Current queued PSS IQ blocks / capacity. Offline replay pauses at its configured backlog limit; queued IQ is not dropped.')              # Expose explanatory text when the pointer hovers over the control.
    pss_queue_label.setText(f'PSS queue: 0/{data_queue.maxsize}')    # Refresh the displayed text without changing its numerical data.
    queue_font = pss_queue_label.font()
    queue_font.setFamily('DejaVu Sans Mono')                         # Choose the font family.
    queue_font.setStyleHint(queue_font.StyleHint.Monospace)          # Request the requested font style category.
    pss_queue_label.setFont(queue_font)                              # Perform the chosen font to the widget.
    pss_queue_label.setFixedWidth(                                   # Reserve fixed horizontal space for this widget.
        pss_queue_label.fontMetrics().horizontalAdvance(
            f'PSS queue: {data_queue.maxsize}/{data_queue.maxsize}') + 12)


    # Construct the radar queue indicator.
    # The display shows pending selected CPIs and configured capacity.
    dsp_queue_label = QtWidgets.QLabel()                             # Create a label for text or a control caption.
    dsp_queue_label.setToolTip('Current queued radar CPIs / configured DSP_CPI_QUEUE_SIZE.')                 # Expose explanatory text when the pointer hovers over the control.
    dsp_queue_capacity = int(config.DSP_CPI_QUEUE_SIZE)              # Convert the input to an integer.
    dsp_queue_label.setText(f'DSP queue: 0/{dsp_queue_capacity}')    # Refresh the displayed text without changing its numerical data.
    dsp_queue_label.setFont(queue_font)                              # Perform the chosen font to the widget.
    dsp_queue_label.setFixedWidth(                                   # Reserve fixed horizontal space for this widget.
        dsp_queue_label.fontMetrics().horizontalAdvance(
            f'DSP queue: {dsp_queue_capacity}/{dsp_queue_capacity}') + 12)
    # Finish the radar settings row with flexible space.
    # The separate persistent timing panel below displays the DSP and PSS queue counters.
    mti_controls.addStretch()                                        # Insert expandable space so controls stay grouped on the opposite side.
    settings_layout.addLayout(mti_controls)                          # Place mti_controls in settings_layout.




    # Dedicated persistent display playback controls, independent of source controls.
    # Pausing stops rendering only; independent acquisition and DSP workers keep running.
    player = FramePlayer()
    display_paused = False                                           # False means continuous display updates are enabled.
    display_status = StatusLabel('Running', width=270)               # Create a single-line label with stable geometry.
    display_status.setFixedWidth(max(270, display_status.fontMetrics().horizontalAdvance('PLAYING | F 99999/99999 | CPI 999999 *') + 12))            # Keep the control width independent of window resizing.
    display_status.setObjectName('displayRunState')                  # Give the widget a stable Qt object name for styles and tests.
    display_button = QtWidgets.QPushButton('⏸ Pause')                # The label describes the action performed by the next click.
    display_button.setObjectName('displayRunPause')                  # Give the widget a stable Qt object name for styles and tests.
    player_amber = amber_action.replace('padding: 5px 14px;', 'padding: 0px 6px;')       # Adapt the pause style to the compact fixed-height player button.
    player_green = green_action.replace('padding: 5px 14px;', 'padding: 0px 6px;')       # Adapt the play style to the same compact button geometry.
    display_button.setStyleSheet(player_amber)                       # Apply Qt style rules to this widget and its child states.
    display_button.setFixedWidth(100)                                # Keep the control width independent of window resizing.
    display_button.setToolTip('Pause the displayed radar frame or resume chronological review. Acquisition, PSS, DSP and recording continue.')       # Expose explanatory text when the pointer hovers over the control.
    playback_row = QtWidgets.QHBoxLayout()                           # Arrange child controls horizontally.
    playback_row.setSpacing(4)                                       # Control the pixel gap between neighboring layout items.
    previous_button = QtWidgets.QPushButton('⏮')                     # Create a clickable control that emits a signal when activated.
    next_button = QtWidgets.QPushButton('⏭')                         # Create a clickable control that emits a signal when activated.
    previous_button.setToolTip('Pause and show previous retained processed radar frame')                     # Expose explanatory text when the pointer hovers over the control.
    next_button.setToolTip('Pause and show next retained processed radar frame')         # Expose explanatory text when the pointer hovers over the control.
    previous_button.setFixedWidth(34)                                # Keep the control width independent of window resizing.
    next_button.setFixedWidth(34)                                    # Keep the control width independent of window resizing.
    previous_button.setEnabled(False)                                # Allow interaction only when the current session state permits it.
    next_button.setEnabled(False)                                    # Allow interaction only when the current session state permits it.
    playback_row.addWidget(previous_button)                          # Place previous_button in playback_row.
    playback_row.addWidget(display_button)                           # Place display_button in playback_row.
    playback_row.addWidget(next_button)                              # Place next_button in playback_row.
    playback_row.addWidget(display_status)                           # Place display_status in playback_row.
    fullscreen_button = QtWidgets.QPushButton('Full screen')         # Create a clickable control that emits a signal when activated.
    fullscreen_button.setObjectName('fullscreenDisplay')             # Give the widget a stable Qt object name for styles and tests.
    fullscreen_button.setFixedWidth(100)                             # Keep the control width independent of window resizing.
    fullscreen_button.setToolTip('Display full screen (F11); Escape restores the normal layout.')            # Expose explanatory text when the pointer hovers over the control.
    for button in (previous_button, display_button, next_button, fullscreen_button):
        button.setFixedHeight(26)                                    # Keep the widget height fixed in pixels.
    # Update the display playback control state.
    # The button text and color reflect whether the selected radar frame is pinned.

    def set_display_paused(paused):
        nonlocal display_paused
        display_paused = bool(paused)                                # Convert the input to a true/false flag.
        display_button.setText('▶ Play' if display_paused else '⏸ Pause')                # Refresh the displayed text without changing its numerical data.
        display_button.setStyleSheet(player_green if display_paused else player_amber)   # Apply Qt style rules to this widget and its child states.
        display_status.setText('Paused' if display_paused else 'Running')                # Refresh the displayed text without changing its numerical data.

    # Initialize persistent processing timing labels.
    # The status callback fills them from worker timing snapshots.
    pss_timing_label = StatusLabel('PSS process time: -- ms/block (ave=--)')             # Create a single-line label with stable geometry.
    radar_timing_label = StatusLabel('DSP process time: -- ms/CPI (ave=--)')             # Create a single-line label with stable geometry.
    timing_panel = QtWidgets.QWidget()                               # Create a parentable widget or page container.
    timing_grid = QtWidgets.QGridLayout(timing_panel)                # Arrange controls in rows and columns.
    timing_grid.setContentsMargins(0, 0, 0, 0)                       # Set the left, top, right and bottom layout margins in pixels.
    timing_grid.setHorizontalSpacing(8)                              # Set the horizontal distance between grid cells.
    timing_grid.setVerticalSpacing(2)                                # Set the vertical distance between grid rows.
    for row, (queue_label, timing_label) in enumerate(((pss_queue_label, pss_timing_label), (dsp_queue_label, radar_timing_label))):                 # Visit each value with its zero-based loop index.
        timing_label.setFont(queue_font)                             # Apply the chosen font to the widget.
        timing_label.setFixedWidth(timing_label.fontMetrics().horizontalAdvance("DSP process time: 99999.9 ms/CPI (ave=99999.9 ms)") + 12)           # Keep the control width independent of window resizing.
        timing_label.setToolTip('Latest elapsed worker time and mean of the last ten completed jobs; excludes queue waiting and GUI rendering.')     # Expose explanatory text when the pointer hovers over the control.
        timing_grid.addWidget(queue_label, row, 0)                   # Place queue_label in timing_grid.
        timing_grid.addWidget(timing_label, row, 1)                  # Place timing_label in timing_grid.
    timing_grid.setColumnStretch(2, 1)                               # Assign spare horizontal grid space according to this stretch weight.
    # Group the shared automatic/manual RD color controls.
    # Both maps use the same selected frame and relative dB scale; resizing leaves the group intact.
    rd_scale_group = QtWidgets.QFrame()                              # Create a framed widget used to group related controls.
    rd_scale_group.setObjectName('rdColorScaleGroup')                # Give the widget a stable Qt object name for styles and tests.
    rd_scale_group.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)                     # Choose the visual frame used to group these controls.
    rd_scale_group.setSizePolicy(QtWidgets.QSizePolicy.Policy.Maximum,                   # Tell Qt whether this widget may expand or shrink in its layout.
                                 QtWidgets.QSizePolicy.Policy.Fixed)
    rd_scale_row = QtWidgets.QHBoxLayout(rd_scale_group)             # Arrange child controls horizontally.
    rd_scale_row.setContentsMargins(5, 2, 5, 2)                      # Set the left, top, right and bottom layout margins in pixels.
    rd_scale_row.setSpacing(4)                                       # Control the pixel gap between neighboring layout items.
    rd_scale_mode = QtWidgets.QComboBox()                            # Create a drop-down control that stores a selected option.
    rd_scale_mode.addItem('Auto', 'auto')                            # Register an option or plot item with its associated container.
    rd_scale_mode.addItem('Manual', 'manual')                        # Register an option or plot item with its associated container.
    rd_scale_mode.setCurrentIndex(1 if config.RD_COLOR_MODE == 'manual' else 0)          # Initialize the shared scale mode from config.py.
    rd_min = QtWidgets.QDoubleSpinBox()                              # Create a numeric input for floating-point values.
    rd_max = QtWidgets.QDoubleSpinBox()                              # Create a numeric input for floating-point values.
    for spin, value in zip((rd_min, rd_max), config.WATERFALL_DB_RANGE):                 # Iterate over matching entries from the input sequences together.
        spin.setRange(-300., 100.)                                   # Restrict the allowed or visible minimum and maximum values.
        spin.setDecimals(1)                                          # Choose the number of decimal places shown in the numeric control.
        spin.setSingleStep(5.)                                       # Choose how much one spin-box arrow press changes the value.
        spin.setSuffix(' dB')                                        # Display units after the numeric value.
        spin.setValue(value)                                         # Initialize or refresh the value in the input control.
    rd_min.setMaximum(rd_max.value() - 0.1)                          # Prevent the minimum dB value from meeting or exceeding the maximum.
    rd_max.setMinimum(rd_min.value() + 0.1)                          # Keep the manual color interval positive by at least 0.1 dB.
    rd_scale_label = StatusLabel('Waiting for RD frame', width=145)  # Create a single-line label with stable geometry.
    rd_scale_label.setFixedWidth(145)                                # Keep the control width independent of window resizing.
    rd_scale_label.setToolTip('Waiting for RD frame; FFT peak is the common 0 dB reference.')                # Expose explanatory text when the pointer hovers over the control.
    for label, control in (('RD color scale:', rd_scale_mode), ('Min:', rd_min), ('Max:', rd_max)):
        caption = QtWidgets.QLabel(label)                            # Create a label for text or a control caption.
        caption.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed,    # Tell Qt whether this widget may expand or shrink in its layout.
                              QtWidgets.QSizePolicy.Policy.Fixed)
        control.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed,    # Tell Qt whether this widget may expand or shrink in its layout.
                              QtWidgets.QSizePolicy.Policy.Fixed)
        control.setFixedWidth(control.sizeHint().width())            # Keep the control width independent of window resizing.
        rd_scale_row.addWidget(caption)                              # Place caption in rd_scale_row.
        rd_scale_row.addWidget(control)                              # Place control in rd_scale_row.
    rd_scale_row.addWidget(rd_scale_label)                           # Place the effective Auto limits beside the Min and Max controls.
    toolbar = QtWidgets.QGridLayout()                                # Arrange controls in rows and columns.
    toolbar.setContentsMargins(0, 0, 0, 0)                           # Set the left, top, right and bottom layout margins in pixels.
    toolbar.setHorizontalSpacing(4)                                  # Set the horizontal distance between grid cells.
    toolbar.setVerticalSpacing(2)                                    # Set the vertical distance between grid rows.
    fullscreen_row = QtWidgets.QHBoxLayout()                         # Arrange child controls horizontally.
    fullscreen_row.setContentsMargins(0, 0, 0, 0)                    # Set the left, top, right and bottom layout margins in pixels.
    fullscreen_row.setSpacing(4)                                     # Control the pixel gap between neighboring layout items.
    fullscreen_row.addSpacing(previous_button.width() + playback_row.spacing())          # Align Full screen directly above the Play/Pause button.
    fullscreen_row.addWidget(fullscreen_button)                      # Place fullscreen_button in fullscreen_row.
    fullscreen_row.addStretch(1)                                     # Insert expandable space so controls stay grouped on the opposite side.
    toolbar.addWidget(timing_panel, 0, 0)                            # Place timing_panel in toolbar.
    toolbar.addLayout(fullscreen_row, 0, 1)                          # Place fullscreen_row in toolbar.
    toolbar.addWidget(rd_scale_group, 1, 0, QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)            # Place rd_scale_group in toolbar.
    toolbar.addLayout(playback_row, 1, 1)                            # Place playback_row in toolbar.
    toolbar.setColumnStretch(0, 0)                                   # Keep the left timing and color-scale column at its natural width.
    toolbar.setColumnStretch(1, 0)                                   # Keep the Full screen and player column fixed next to the left controls.
    toolbar.setColumnStretch(2, 1)                                   # Send all additional horizontal space to the right of the player.
    toolbar.setColumnMinimumWidth(2, 0)                              # Reserve a minimum width for this grid column.
    layout.addLayout(toolbar)                                        # Place toolbar in layout.
    # Enable manual dB inputs only in Manual color mode.
    # The Auto label shows effective limits from the same selected frame for both RD views.
    def rd_scale_enabled():
        manual = rd_scale_mode.currentData() == 'manual'             # Enable Min and Max edits only when the selected mode is Manual.
        rd_min.setEnabled(manual)                                    # Allow interaction only when the current session state permits it.
        rd_max.setEnabled(manual)                                    # Allow interaction only when the current session state permits it.
        rd_scale_label.setVisible(not manual)                        # Show computed limits only when the Auto scale is active.
    rd_scale_enabled()
    rd_scale_mode.currentIndexChanged.connect(lambda _: rd_scale_enabled())              # Connect the currentIndexChanged signal to a small inline callback.
    rd_min.valueChanged.connect(lambda v: rd_max.setMinimum(v + 0.1))                    # Connect the valueChanged signal to a small inline callback.
    rd_max.valueChanged.connect(lambda v: rd_min.setMaximum(v - 0.1))                    # Connect the valueChanged signal to a small inline callback.
    tabs = QtWidgets.QTabWidget()                                    # Initialize a tabbed container for the display pages.
    tabs.setMovable(True)                                            # Permit the user to reorder tab pages.
    layout.addWidget(tabs, 1)                                        # Give all spare vertical space to the display.

    # Initialize receiver scope tabs and trigger controls.
    # Page identity keeps visible-channel selection correct if tabs are moved.
    I_Q_PLOT = []                                                    # Begin with an empty list for i q plot.
    rx_pages = []                                                    # Begin with an empty list for rx pages.
    for ch in range(num_rx_antennas):                                # Iterate over the requested ch indices.
        iq_figure, channel_plots = generate_iq_plot(ch)              # Initialize a time-domain receiver plot and its curves.
        I_Q_PLOT.append(channel_plots)                               # Append this item to the collection in chronological order.
        rx_page = QtWidgets.QWidget()                                # Create a parentable widget or page container.
        rx_pages.append(rx_page)                                     # Append this item to the collection in chronological order.
        rx_layout = QtWidgets.QVBoxLayout(rx_page)                   # Arrange child controls vertically.
        rx_layout.setContentsMargins(2, 2, 2, 2)                     # Set the left, top, right and bottom layout margins in pixels.
        rx_layout.setSpacing(2)                                      # Control the pixel gap between neighboring layout items.
        rx_layout.addWidget(generate_trigger_controls(ch, channel_plots))                # Insert a widget into its layout; grid arguments specify its placement.
        rx_layout.addWidget(iq_figure, 1)                            # Place iq_figure in rx_layout.
        tabs.addTab(rx_page, f'RX{ch + 1}')                          # Register a page with its tab label.

    plots_module.I_Q_PLOT = I_Q_PLOT                                 # Keep the input i q plot in this object.
    print_status = StatusLabel('Waiting for IQ data...')             # Show the current receive status below the scope tabs.
    plots_module.print_status = print_status                         # Keep the input print status in this object.
    layout.addWidget(print_status)                                   # Place print_status in layout.

    # Construct the PSS detector threshold and source controls.
    # Changing the selected channel requests synchronization on the new input.
    pss_controls = QtWidgets.QHBoxLayout()                           # Arrange child controls horizontally.
    pss_controls.addWidget(QtWidgets.QLabel('PSS threshold:'))       # Add the 'PSS threshold:' caption to pss_controls.
    pss_threshold = QtWidgets.QDoubleSpinBox()                       # Create a numeric input for floating-point values.
    pss_threshold.setRange(0.1, 1.0)                                 # Restrict the allowed or visible minimum and maximum values.
    pss_threshold.setSingleStep(0.05)                                # Choose how much one spin-box arrow press changes the value.
    pss_threshold.setValue(processor.threshold)                      # Align the displayed value to the actual detector threshold.
    pss_controls.addWidget(pss_threshold)                            # Place pss_threshold in pss_controls.
    pss_controls.addWidget(QtWidgets.QLabel('PSS RX source:'))       # Add the 'PSS RX source:' caption to pss_controls.
    pss_source = QtWidgets.QComboBox()                               # Create a drop-down control that stores a selected option.
    pss_source.addItems(['RX1', 'RX2'])                              # Populate the combo box with the available text choices.
    pss_source.setCurrentIndex(0)                                    # Choose the requested item initially.
    pss_controls.addWidget(pss_source)                               # Place pss_source in pss_controls.
    pss_controls.addStretch()                                        # Insert expandable space so controls stay grouped on the opposite side.

    pss_page = QtWidgets.QWidget()                                   # Create a parentable widget or page container.
    pss_layout = QtWidgets.QVBoxLayout(pss_page)                     # Arrange child controls vertically.
    tabs.addTab(pss_page, 'PSS')                                     # Register a page with its tab label.
    pss_layout.addLayout(pss_controls)                               # Place pss_controls in pss_layout.

    # Initialize the PSS oscilloscope trigger controls.
    # Their callbacks adjust capture mode and level without changing the detector threshold.
    scope = PSSScope()                                               # Initialize a PSSScope object from the input fields.
    scope_row = QtWidgets.QHBoxLayout()                              # Arrange child controls horizontally.
    scope_row.addWidget(QtWidgets.QLabel('Scope:'))                  # Add the 'Scope:' caption to scope_row.
    scope_mode = QtWidgets.QComboBox()                               # Create a drop-down control that stores a selected option.
    scope_mode.addItems(['Auto', 'Normal', 'Single', 'Run'])         # Populate the combo box with the available text choices.
    scope_row.addWidget(scope_mode)                                  # Place scope_mode in scope_row.
    scope_row.addWidget(QtWidgets.QLabel('Trigger ID:'))             # Add the 'Trigger ID:' caption to scope_row.
    scope_id = QtWidgets.QComboBox()                                 # Create a drop-down control that stores a selected option.
    scope_id.addItems(['Any', 'ID 0', 'ID 1', 'ID 2'])               # Populate the combo box with the available text choices.
    scope_row.addWidget(scope_id)                                    # Place scope_id in scope_row.
    scope_row.addWidget(QtWidgets.QLabel('Trigger level:'))          # Add the 'Trigger level:' caption to scope_row.
    scope_level = QtWidgets.QDoubleSpinBox()                         # Create a numeric input for floating-point values.
    scope_level.setRange(0.10, 1.0)                                  # Restrict the allowed or visible minimum and maximum values.
    scope_level.setSingleStep(0.05)                                  # Choose how much one spin-box arrow press changes the value.
    scope_level.setValue(0.50)                                       # Initialize or refresh the value in the input control.
    scope_row.addWidget(scope_level)                                 # Place scope_level in scope_row.
    scope_row.addWidget(QtWidgets.QLabel('Timebase (ms):'))          # Add the 'Timebase (ms):' caption to scope_row.
    scope_time = QtWidgets.QDoubleSpinBox()                          # Create a numeric input for floating-point values.
    scope_time.setRange(1.0, 80.0)                                   # Restrict the allowed or visible minimum and maximum values.
    scope_time.setSingleStep(5.0)                                    # Choose how much one spin-box arrow press changes the value.
    scope_time.setValue(50.0)                                        # Initialize or refresh the value in the input control.
    scope_row.addWidget(scope_time)                                  # Place scope_time in scope_row.
    scope_row.addWidget(QtWidgets.QLabel('Position (%):'))           # Add the 'Position (%):' caption to scope_row.
    scope_pos = QtWidgets.QSpinBox()                                 # Create a numeric input for integer values.
    scope_pos.setRange(0, 90)                                        # Restrict the allowed or visible minimum and maximum values.
    scope_pos.setValue(10)                                           # Initialize or refresh the value in the input control.
    scope_row.addWidget(scope_pos)                                   # Place scope_pos in scope_row.
    scope_arm = QtWidgets.QPushButton('Arm / Clear')                 # Create a clickable control that emits a signal when activated.
    scope_row.addWidget(scope_arm)                                   # Place scope_arm in scope_row.
    pss_layout.addLayout(scope_row)                                  # Place scope_row in pss_layout.
    scope_state = StatusLabel('Scope: waiting')                      # Create a single-line label with stable geometry.
    pss_layout.addWidget(scope_state)                                # Place scope_state in pss_layout.

    # Link trigger widgets to the scope state.
    # Each setting change rearms the capture before new history is consumed.
    scope_mode.currentTextChanged.connect(lambda v: (setattr(scope, 'mode', v), scope.arm()))                # Change the trigger mode and reset the scope capture.
    scope_id.currentIndexChanged.connect(lambda v: (setattr(scope, 'source', v - 1), scope.arm()))           # Translate Any to -1 and the remaining menu entries to PSS IDs; rearm.
    scope_level.valueChanged.connect(lambda v: (setattr(scope, 'level', v), scope.arm()))                    # Perform a new correlation trigger level and rearm the scope.
    scope_time.valueChanged.connect(lambda v: (setattr(scope, 'timebase_ms', v), scope.arm()))               # Change the displayed timebase and restart acquisition.
    scope_pos.valueChanged.connect(lambda v: (setattr(scope, 'position', v), scope.arm()))                   # Change trigger position as a percentage of the capture and rearm.
    scope_arm.clicked.connect(scope.arm)                             # Run scope.arm when Qt emits the clicked signal.

    # Initialize normalized PSS score curves and monitoring labels.
    # The scope timer updates the visible curves from shared PSS history.
    pss_status = StatusLabel('PSS: waiting for IQ samples')          # Create a single-line label with stable geometry.
    pss_layout.addWidget(pss_status)                                 # Place pss_status in pss_layout.
    pss_plot = pg.PlotWidget(title=f'NR PSS correlation scope ({sample_rate/1e6:g} MS/s)')                   # Create a PyQtGraph plotting widget.
    pss_plot.showGrid(x=True, y=True)                                # Establish the plot grid for easier reading.
    pss_plot.setMouseEnabled(x=True, y=True)                         # Let the user zoom and pan either axis.
    pss_plot.setXRange(0, scope.timebase_ms, padding=0)              # Set the visible horizontal coordinate interval.
    pss_plot.setYRange(0, 1.05)                                      # Set the visible vertical coordinate interval.
    pss_plot.setLabel('bottom', 'Time', units='ms')                  # Label the plot axis with its quantity and units.
    pss_plot.setLabel('left', 'Normalized correlation')              # Label the plot axis with its quantity and units.
    pss_plot.addLegend()
    pss_curves = [pss_plot.plot(pen=pg.mkPen(color, width=1), name=f'PSS ID {k}')        # Initialize one labeled correlation curve for each of the three PSS identities.
                  for k, color in enumerate(('cyan', 'magenta', 'lime'))]
    pss_level = pg.InfiniteLine(pos=0.50, angle=0, pen=pg.mkPen('red'))                  # Initialize a horizontal guide for the normalized trigger threshold.
    pss_plot.addItem(pss_level)                                      # Register an option or plot item with its associated container.
    scope_level.valueChanged.connect(pss_level.setValue)             # Run pss_level.setValue when Qt emits the valueChanged signal.
    # Clear the view only on an explicit timebase change or reset action.
    # Periodic curve updates leave manual horizontal zoom untouched.
    def reset_pss_zoom():
        pss_plot.setXRange(0, scope.timebase_ms, padding=0)          # Set the visible horizontal coordinate interval.
    scope_time.valueChanged.connect(lambda _: reset_pss_zoom())      # Connect the valueChanged signal to a small inline callback.
    zoom_reset = QtWidgets.QPushButton('Reset time zoom')            # Create a clickable control that emits a signal when activated.
    zoom_reset.clicked.connect(reset_pss_zoom)                       # Run reset_pss_zoom when Qt emits the clicked signal.
    scope_row.addWidget(zoom_reset)                                  # Place zoom_reset in scope_row.
    pss_layout.addWidget(pss_plot)                                   # Place pss_plot in pss_layout.
    window.setMinimumSize(900, 600)                                  # Allow manual resizing down to the requested minimum layout size.
    window.resize(1100, 900)                                         # Start the normal window at the configured 1100 by 900 pixel size.


    # Attach the radar displays and arrange their tab order.
    # Each display requests only the numerical fields it needs from shared state.
    sensing_views = plots_module.generate_sensing_views()
    short_tab_names = {                                              # Group the named values into a dictionary for later lookup.
        'TDD active mask': 'TDD Mask',
        'Reference symbols': 'Ref. Symbols',
        'Echo symbols': 'Echo Symbols',
        'Range–Doppler (FFT)': 'RD-FFT',
        'Range–Doppler (D-CLEAN)': 'RD-D-CLEAN',
        'Delay profile': 'Range Profile',
        'Targets report': 'Targets',
    }
    radar_tab_order = ('TDD active mask', 'Reference symbols', 'Echo symbols',           # Group related values in an immutable tuple.
                       'Correlation', 'Range–Doppler (FFT)', 'Range–Doppler (D-CLEAN)',
                       'Delay profile', 'Targets report')
    for name in radar_tab_order:
        tabs.addTab(sensing_views[name][0], short_tab_names.get(name, name))             # Register a widget as a selectable tab page.
    sync_status = StatusLabel('Frame synchronization: SEARCH_PSS')   # Create a single-line label with stable geometry.
    layout.addWidget(sync_status)                                    # Place sync_status in layout.

    # Prepare the state for full-screen display.
    # Reuse the existing plot and player widgets so switching window modes does not change the selected CPI.
    fullscreen_hidden = (controls_tabs, timing_panel, print_status, sync_status)         # Group related values in an immutable tuple.
    normal_visibility = {}                                           # Initialize an empty dictionary for keyed results.
    normal_maximized = False
    # Switch the existing window into or out of full-screen review.
    # Hide acquisition/settings controls while preserving plot tabs and the selected frame.
    def set_display_fullscreen(enabled):
        nonlocal normal_maximized
        if enabled and not window.isFullScreen():
            normal_maximized = window.isMaximized()
            normal_visibility.clear()                                # Clear the stored object state for the next update.
            for widget in fullscreen_hidden:
                normal_visibility[widget] = not widget.isHidden()
                widget.hide()                                        # Hide the widget while preserving its state.
            window.showFullScreen()
            fullscreen_button.setText('Exit full')                   # Refresh the displayed text without changing its numerical data.
        elif not enabled and window.isFullScreen():
            if normal_maximized:
                window.showMaximized()
            else:
                window.showNormal()
            for widget, visible in normal_visibility.items():        # Visit each dictionary key together with its corresponding value.
                widget.setVisible(visible)                           # Show or hide the widget without deleting it.
            fullscreen_button.setText('Full screen')                 # Refresh the displayed text without changing its numerical data.

    # Toggle full-screen display from the button or F11.
    # The same layout and plot widgets remain active; no CPI is recomputed.
    def toggle_fullscreen():
        set_display_fullscreen(not window.isFullScreen())
    fullscreen_button.clicked.connect(toggle_fullscreen)             # Run toggle_fullscreen when Qt emits the clicked signal.
    # Register full-screen keyboard shortcuts across Qt bindings.
    # Locate QShortcut in its binding-specific namespace before wiring F11 and Escape.
    shortcut_class = getattr(QtGui, 'QShortcut', None) or QtWidgets.QShortcut
    fullscreen_shortcut = shortcut_class(QtGui.QKeySequence('F11'), window)
    fullscreen_shortcut.activated.connect(toggle_fullscreen)         # Run toggle_fullscreen when Qt emits the activated signal.
    escape_shortcut = shortcut_class(QtGui.QKeySequence('Escape'), window)
    escape_shortcut.activated.connect(lambda: set_display_fullscreen(False))             # Connect the activated signal to a small inline callback.



    # Initialize the selected receive source and configure recording controls.
    # Offline replay disables raw B210 recording; live mode can start the disk writer.
    recorder = None                                                  # Use None to mark recorder as not yet available.
    workers = []                                                     # Start an empty list for the results collected below.
    ready = threading.Event()                                        # Create a thread/process event to signal lifecycle changes.
    cpi_queue = queue.Queue(maxsize=int(config.DSP_CPI_QUEUE_SIZE))  # Create a bounded thread-safe producer/consumer queue.
    session_mode = None                                              # Use None to mark session mode as not yet available.
    acquisition_pause = AcquisitionPause(offline=False)
    pending_step = None                                              # Use None to mark pending step as not yet available.
    window.setWindowTitle('5G sensing | Stopped')                    # Set the top-level window title shown by the window manager.

    # Select a directory using the Qt folder dialog.
    # The chosen path is used when the recorder is next started.
    def browse_record_folder():
        chosen = QtWidgets.QFileDialog.getExistingDirectory(window, 'Raw IQ recording folder', record_directory.text())          # Ask the user to select an existing recording directory.
        if chosen:
            record_directory.setText(chosen)                         # Refresh the displayed text without changing its numerical data.
    record_browse.clicked.connect(browse_record_folder)              # Run browse_record_folder when Qt emits the clicked signal.

    # Synchronize source and recording control availability with the session state.
    # The user cannot change locked acquisition parameters while workers own the input source.
    def update_source_controls():
        running = bool(workers)                                      # Convert the input to a true/false flag.
        offline = mode_control.currentText() == 'Offline'            # Store the result of the comparison as a boolean condition.
        mode_control.setEnabled(not running)                         # Allow interaction only when the current session state permits it.
        serial_auto.setEnabled(not running and not offline)          # Allow interaction only when the current session state permits it.
        serial_control.setEnabled(not running and not offline and not serial_auto.isChecked())               # Allow interaction only when the current session state permits it.
        frequency_control.setEnabled(not running)                    # Allow interaction only when the current session state permits it.
        sample_rate_control.setEnabled(not running)                  # Align the acquisition controls' locked state.
        for gain in gain_controls:
            gain.setEnabled(not running and not offline)             # Allow interaction only when the current session state permits it.
        start_button.setEnabled(not running)                         # Allow interaction only when the current session state permits it.
        start_button.setText("Wait…" if running and not ready.is_set() and not stop_event.is_set() else "Start")                 # Refresh the displayed text without changing its numerical data.
        stop_button.setEnabled(running and not stop_event.is_set())  # Allow interaction only when the current session state permits it.
        paused, stepping, busy, _ = acquisition_pause.snapshot()
        pause_button.setEnabled(running and ready.is_set() and not stop_event.is_set())  # Allow interaction only when the current session state permits it.
        pause_text = 'Resume' if running and paused else 'Pause'
        if pause_button.text() != pause_text:
            pause_button.setText(pause_text)                         # Refresh the displayed text without changing its numerical data.
            pause_button.setStyleSheet(green_action if running and paused else amber_action)                 # Apply Qt style rules to this widget and its child states.
        for item in offline_fields + offline_browse:
            item.setEnabled(not running and offline)                 # Allow interaction only when the current session state permits it.
        can_record = running and session_mode == 'online' and ready.is_set() and not stop_event.is_set()
        if not can_record:
            record_button.setEnabled(False)                          # Allow interaction only when the current session state permits it.
            record_directory.setEnabled(False)                       # Allow interaction only when the current session state permits it.
            record_browse.setEnabled(False)                          # Allow interaction only when the current session state permits it.
        if recorder is None:
            if record_button.text() != 'Start raw IQ recording':
                record_button.setText('Start raw IQ recording')      # Refresh the displayed text without changing its numerical data.
                record_button.setStyleSheet(green_action)            # Apply Qt style rules to this widget and its child states.
            record_status.setText('Raw recording available while ONLINE B210 is running')                    # Refresh the displayed text without changing its numerical data.
    mode_control.currentTextChanged.connect(lambda _: update_source_controls())          # Connect the currentTextChanged signal to a small inline callback.
    serial_auto.toggled.connect(lambda _: update_source_controls())  # Connect the toggled signal to a small inline callback.

    # Begin or stop raw IQ recording from the GUI button.
    # The recorder owns its worker and reports progress through a snapshot.
    def toggle_recording():
        if recorder is None or not ready.is_set() or stop_event.is_set():
            return
        if recorder.snapshot()['active']:
            recorder.stop()                                          # Halt the configured recording, timer or streaming operation.
        else:
            if recorder.snapshot()['busy']:
                return
            recorder.directory = Path(record_directory.text()).expanduser()
            if not recorder.directory.is_absolute():
                recorder.directory = Path(__file__).resolve().parent / recorder.directory                    # Resolve a relative recording path from the project directory.
            try:
                recorder.start()                                     # Start the configured worker, timer or session operation.
            except Exception as exc:
                QtWidgets.QMessageBox.warning(window, 'Recording error', str(exc))       # Show the recording failure in a Qt warning dialog.
    record_button.clicked.connect(toggle_recording)                  # Run toggle_recording when Qt emits the clicked signal.



    # Respond to a PSS input-channel selection in the GUI.
    # The callback forwards the selected channel to the processor.
    def set_pss_channel(ch):
        processor.set_pss_channel(ch)                                # Forward the selected RX channel to the synchronization worker.
    pss_source.currentIndexChanged.connect(set_pss_channel)          # Run set_pss_channel when Qt emits the currentIndexChanged signal.
    pss_threshold.valueChanged.connect(lambda value: processor.set_threshold(value))     # Connect the valueChanged signal to a small inline callback.


    # Execute each worker with per-session events and report failures to the GUI.
    # The producer and synchronizer signal completion separately so offline EOF drains both queues.
    def guarded_worker(name, fn, *args, done=None):
        try:
            fn(*args)
        except BaseException as exc:
            print(f'[THREAD ERROR] {name}: {exc!r}', flush=True)     # Emit this status or diagnostic message to the terminal.
            traceback.print_exc()
            state.record_dsp_error(exc)
            stop_event.set()                                         # Signal the event to waiting threads or processes.
        finally:
            if done is not None:
                done.set()                                           # Signal the event to waiting threads or processes.
            print(f'[THREAD EXIT] {name} | stopping={stop_event.is_set()}', flush=True)  # Emit this status or diagnostic message to the terminal.

    # Validate the source and create a fresh acquisition session.
    # Launch independent receive, PSS and radar workers with bounded queues and per-session events.
    def start_acquisition():
        nonlocal state, processor, data_queue, cpi_queue, stop_event, recorder
        nonlocal workers, ready, session_mode, session_frequency, session_rate
        nonlocal acquisition_pause, pending_step
        nonlocal last_scope_input, last_scope_draw, scope_data, scope_message, last_radar_display
        if workers:
            return
        mode = mode_control.currentText().lower()
        paths = tuple(field.text().strip() for field in offline_fields)                  # Create an immutable tuple of the supplied values.
        serial = selected_usrp_serial(serial_auto.isChecked(), serial_control.text())
        selected_rate = float(sample_rate_control.currentData())     # Convert the input to a floating-point number.
        selected_frequency = frequency_control.value() * 1e6         # Transform MHz input to UHD's Hz units.
        selected_gains = tuple(gain.value() for gain in gain_controls)                   # Create an immutable tuple of the supplied values.
        try:
            # Verify files before allocating a session; live UHD opening takes place in RX.
            # This avoids freezing Qt while a device connects and permits retries after errors.
            offline_source = (create_source(selected_rate, selected_frequency, selected_gains,
                                             mode='offline', reference=paths[0], echo=paths[1])
                              if mode == 'offline' else None)
            if mode == 'online':
                usrp_device_args(serial)
            new_state = SensingState(sample_rate=selected_rate)
            new_processor = ProcessData(config.offline_pss_directory(selected_rate) if mode == 'offline' else refs, selected_rate, new_state, offline=(mode == 'offline'))
            new_processor.set_mti_enabled(mti_checkbox.isChecked())
            new_processor.set_dpc_enabled(dpc_checkbox.isChecked())  # Preserve the chosen DPC setting when starting a new session.
            new_processor.set_clean_iterations(clean_iterations_control.value())
            new_processor.set_clean_enabled(clean_checkbox.isChecked())                  # Preserve the chosen CLEAN setting on restart.
            new_processor.set_columns_per_slot(columns_per_slot_control.value())
            new_processor.set_process_every_n_cpi(process_every_n_control.value())
            new_processor.set_max_detection_range(range_control.value())
            if pss_source.currentIndex() != 0:
                new_processor.set_pss_channel(pss_source.currentIndex())
            new_processor.set_threshold(pss_threshold.value())
            new_recorder = (RawIQRecorder(selected_rate, selected_frequency, selected_gains,
                            directory=record_directory.text(),
                            queue_blocks=int(config.RECORD_QUEUE_BLOCKS),
                            max_file_bytes=int(config.RECORD_MAX_FILE_BYTES),
                            sample_format=online_format) if mode == 'online' else None)
        except Exception as exc:
            source_status.setText('Cannot start — hover for details')                    # Refresh the displayed text without changing its numerical data.
            source_status.setToolTip(str(exc))                       # Expose explanatory text when the pointer hovers over the control.
            return
        state, processor, recorder = new_state, new_processor, new_recorder
        player.reset()
        set_display_paused(False)                                    # A new acquisition starts with live display updates.
        session_frequency = selected_frequency
        session_rate = selected_rate
        pss_plot.setTitle(f'NR PSS correlation scope ({selected_rate/1e6:g} MS/s)')      # Update the plot heading for the currently displayed data.
        update_speed_span()
        stop_event, ready = threading.Event(), threading.Event()
        producer_done, pss_done = threading.Event(), threading.Event()
        data_queue = queue.Queue(maxsize=int(config.PSS_QUEUE_BLOCKS))                   # Create a bounded thread-safe producer/consumer queue.
        cpi_queue = queue.Queue(maxsize=int(config.DSP_CPI_QUEUE_SIZE))                  # Create a bounded thread-safe producer/consumer queue.
        session_mode = mode
        acquisition_pause = AcquisitionPause(offline=(mode == "offline"))
        pending_step = None                                          # Use None to mark pending step as not yet available.
        source_status.setText('Connecting to USRP…' if mode == 'online' else 'Starting offline playback…')   # Refresh the displayed text without changing its numerical data.
        window.setWindowTitle('5G sensing | ' + mode.upper())        # Set the top-level window title shown by the window manager.
        scope.arm()
        reset_pss_zoom()
        scope.last_gaps = None                                       # Use None to mark last gaps as not yet available.
        last_scope_input = last_scope_draw = last_radar_display = None                   # Use None to mark last scope input as not yet available.
        scope_data, scope_message = None, 'Waiting for data'
        for curve in pss_curves:
            curve.clear()                                            # Clear the stored object state for the next update.
        plots_module.set_rx_sample_rate(selected_rate)
        for name, view in sensing_views.items():                     # Visit each dictionary key together with its corresponding value.
            if name == 'Delay profile':
                for item in (view[1][0], view[1][2], view[1][3], view[1][4]):
                    item.clear()                                     # Clear the stored object state for the next update.
            elif name == 'Targets report':
                view[1].setRowCount(0)
                view[1]._last_target_rows = None                     # Use None to mark last target rows as not yet available.
            else:
                view[1].clear()                                      # Clear the stored object state for the next update.
        for name in ('Range–Doppler (D-CLEAN)', 'Range–Doppler (FFT)'):
            sensing_views[name][2].clear()                           # Clear the stored object state for the next update.

        # Run the selected online or offline acquisition backend.
        # The source publishes paired indexed IQ to PSS; native radio setup stays outside Qt.
        def receive():
            if offline_source is not None:
                if not stop_event.is_set():
                    ready.set()                                      # Signal the event to waiting threads or processes.
                    read_data(offline_source, data_queue, stop_event, state, acquisition_pause)
            else:
                run_online_receiver(selected_rate, selected_frequency, selected_gains, serial,
                                    data_queue, stop_event, state, recorder, ready)

        rx_thread = threading.Thread(target=guarded_worker, args=('rx', receive),        # Configure a worker thread and the function it will execute.
                                     kwargs={'done': producer_done}, name='rx', daemon=True)
        pss_thread = threading.Thread(target=guarded_worker,         # Configure a worker thread and the function it will execute.
            args=('pss', processor.run, data_queue, stop_event, cpi_queue, producer_done, acquisition_pause),
            kwargs={'done': pss_done}, name='pss', daemon=True)
        dsp_thread = threading.Thread(target=guarded_worker,         # Configure a worker thread and the function it will execute.
            args=('dsp', processor.run_dsp, cpi_queue, stop_event, pss_done, acquisition_pause), name='dsp', daemon=True)
        health_thread = threading.Thread(target=report_health, name='health', daemon=True)                   # Configure a worker thread and the function it will execute.
        workers = [rx_thread, pss_thread, dsp_thread, health_thread]                     # Initialize a list of values.
        for worker in (dsp_thread, pss_thread, rx_thread, health_thread):
            worker.start()                                           # Start the configured worker, timer or session operation.
        update_source_controls()

    # Signal acquisition and recording to stop cooperatively.
    # Workers finish or release their resources while Qt polls session completion.
    def stop_acquisition():
        if workers:
            stop_event.set()                                         # Signal the event to waiting threads or processes.
            acquisition_pause.resume()
            if recorder is not None:
                recorder.stop()
            source_status.setText('Stopping — finishing active work…')                   # Refresh the displayed text without changing its numerical data.
            update_source_controls()

    start_button.clicked.connect(start_acquisition)                  # Run start_acquisition when Qt emits the clicked signal.
    stop_button.clicked.connect(stop_acquisition)                    # Run stop_acquisition when Qt emits the clicked signal.
    update_source_controls()

    # Periodically collect queue, frame and worker statistics.
    # The health thread reports acquisition and processing progress without drawing plots.
    def report_health():
        while not stop_event.wait(float(config.HEALTH_REPORT_INTERVAL_S)):               # Wait for the reporting interval or exit promptly when shutdown is signaled.
            h = state.health_snapshot()
            mode, frames, confirmations, misses = state.sync_snapshot()
            print(                                                   # Emit this status or diagnostic message to the terminal.
                f"[HEALTH] RX samples={h['rx']['samples']:,} overflows={h['rx']['overflows']} "
                f"errors={h['rx']['errors']} uhd_gaps={h['uhd_gap_events']} | "
                f"PSS samples={h['pss_processed']:,} peaks={h['pss_peaks']} "
                f"queue={data_queue.qsize()}/{data_queue.maxsize} "
                f"dropped_blocks={h['pss_queue_drop_blocks']} "
                f"dropped_samples={h['dropped_samples']:,} "
                f"resets={processor.pss_resets} discontinuities={processor.pss_discontinuities} "
                f"exceptions={processor.pss_processing_errors} | "
                f"SYNC={mode} frames={frames} confirmations={confirmations} misses={misses} | "
                f"DSP queue={cpi_queue.qsize()}/{cpi_queue.maxsize} "
                f"aligned={processor.cpi_seen_count} skipped={processor.cpi_skipped_count} "
                f"busy_drops={processor.cpi_dsp_dropped} processed={processor.cpi_timing_count} | "
                f"threads rx={workers[0].is_alive()} pss={workers[1].is_alive()} "
                f"dsp={workers[2].is_alive()} | last_error={h['last_error']}", flush=True)

    # Prepare revision tracking for PSS scope refreshes.
    # New history updates trigger state; drawing depends on the selected tab.
    last_scope_input = None                                          # Remember the revision pair last consumed by the PSS trigger.
    last_scope_draw = None                                           # Remember the last PSS capture rendered on screen.
    scope_data, scope_message = None, 'Waiting for data'

    # Refresh the PSS trigger state when its history changes.
    # Only the visible PSS page renders curves; hidden pages still track triggers.
    def refresh_scope():
        nonlocal last_scope_input, last_scope_draw, scope_data, scope_message            # Permit this callback to update variables in the enclosing function.
        input_key = (state.pss_version(), scope.revision)            # Combine history and trigger-setting revisions to detect new input.
        if input_key != last_scope_input:
            scope_data, scope_message = scope.view(state.pss_scope_snapshot(), session_rate)                 # Refresh the trigger using the latest completed PSS history bins.
            last_scope_input = input_key                             # Remember the revision pair last consumed by the PSS trigger.
        if tabs.currentWidget() is not pss_page:                     # Do not draw the scope while another page is selected.
            last_scope_draw = None                                   # Remember the last PSS capture rendered on screen.
            return
        if display_paused:                                           # Preserve the already plotted PSS samples unchanged.
            return
        if last_scope_draw == last_scope_input:
            return
        last_scope_draw = last_scope_input                           # Remember the last PSS capture rendered on screen.
        scope_state.setText('PSS scope: ' + scope_message)           # Refresh the displayed text without changing its numerical data.
        if scope_data is not None:
            x = np.linspace(0, scope.timebase_ms, scope_data.shape[1], endpoint=False)   # Compute the requested number of evenly spaced coordinates.
            for k, curve in enumerate(pss_curves):                   # Iterate over values together with their indices.
                curve.setData(x, scope_data[k])                      # Replace the curve or marker data without creating a new plot item.
        elif scope.mode in ('Normal', 'Single') and scope.held is None:
            for curve in pss_curves:
                curve.clear()                                        # Clear the stored object state for the next update.


    # Remember the last radar display request.
    # The status callback avoids duplicate rendering work.
    last_radar_display = None                                        # Use None to indicate that last radar display is not available yet.

    # Update queue labels, timing estimates and visible radar views.
    # The Qt timer selects one completed frame for all views; only the visible page is rendered.
    def refresh_status(advance=True):
        nonlocal pending_step
        nonlocal last_radar_display, workers                         # Permit this callback to update variables in the enclosing function.
        pss_queue_label.setText(f'PSS queue: {data_queue.qsize()}/{data_queue.maxsize}')                     # Refresh the displayed text without changing its numerical data.
        dsp_queue_label.setText(f'DSP queue: {cpi_queue.qsize()}/{cpi_queue.maxsize}')   # Refresh the displayed text without changing its numerical data.
        active_page = tabs.currentWidget()                           # Load the active selected tab widget by object identity.
        active_rx = next((ch for ch, page in enumerate(rx_pages)     # Locate the selected receiver channel, if its tab is visible.
                          if page is active_page), None)
        update_plots(state, active_channel=None if display_paused else active_rx)        # Monitor triggers even when drawing is paused.
        stats = state.stats_snapshot()
        event = stats['event']
        recent = ('none' if event is None else
                  f'ID={event[0]}, score={event[1]:.3f}, time={event[2]:.3f}s')
        pss_status.setText(                                          # Refresh the displayed text without changing its numerical data.
            f"PSS processed: {stats['processed']:,} samples | "
            f"PSS peaks: {stats['counts']} | block max: {stats['maxima']} | "
            f"last: {recent} | dropped IQ: {stats['dropped']:,} | "
            f"gaps: {stats['gaps']} | errors: {stats['errors']}")
        timing = state.processing_timing_snapshot()
        pss_ms = timing['pss_last_ms']
        radar_ms = timing['radar_last_ms']
        pss_timing_label.setText(                                    # Refresh the displayed text without changing its numerical data.
            f"PSS process time: {pss_ms:.1f} ms/block (ave={timing['pss_avg_ms']:.1f} ms)"
            if pss_ms is not None else 'PSS process time: -- ms/block (ave=--)')
        radar_timing_label.setText(                                  # Refresh the displayed text without changing its numerical data.
            f"DSP process time: {radar_ms:.1f} ms/CPI (ave={timing['radar_avg_ms']:.1f} ms)"
            if radar_ms is not None else 'DSP process time: -- ms/CPI (ave=--)')
        sync_mode, frames, confirmations, misses = state.sync_snapshot()
        sync_status.setText(                                         # Refresh the displayed text without changing its numerical data.
            f'Frame synchronization: {sync_mode} | 20 ms frames: {frames} | '
            f'PSS confirmations: {confirmations} | missed PSS: {misses} | '
            f'Aligned: {processor.cpi_seen_count} | DSP processed: {processor.cpi_timing_count} | '
            f'Skipped: {processor.cpi_skipped_count}')
        visible_view = next((name for name, view in sensing_views.items()                # Identify the radar page selected in the tab widget.
                             if view[0] is active_page), None)
        frames = state.display_frames()
        paused, stepping, busy, completed = acquisition_pause.snapshot()
        if pending_step is not None:
            if completed > pending_step[0]:
                # Select the specific radar frame produced by an acquisition step.
                # The pending-step counter identifies completion without skipping directly to an unrelated latest result.
                if frames and frames[-1].number > pending_step[1]:
                    player._select(frames[-1], frames)
                pending_step = None                                  # Use None to mark pending step as not yet available.
            elif not stepping or stop_event.is_set() or not workers or not workers[2].is_alive():
                pending_step = None                                  # Use None to mark pending step as not yet available.
        selected = player.update(frames, advance=advance)
        frame_number = selected.number if selected is not None else 0
        before, after = player.neighbors(frames)
        previous_button.setEnabled(pending_step is None and before is not None)          # Allow interaction only when the current session state permits it.
        display_button.setEnabled(pending_step is None)              # Allow interaction only when the current session state permits it.
        can_step_new = bool(workers) and workers[2].is_alive() and not stop_event.is_set() and paused and not stepping and not busy
        next_button.setEnabled(pending_step is None and (after is not None or can_step_new))                 # Allow interaction only when the current session state permits it.
        frame_info = (f'F {frame_number}/{frames[-1].number if frames else frame_number}'
                      if selected is not None else 'Waiting')
        if selected is not None and selected.cpi_number is not None:
            frame_info += f' | CPI {selected.cpi_number}'
        display_text = ('PAUSED' if display_paused else 'LIVE' if player.follow_live else 'PLAYING') + ' | ' + frame_info
        display_status.setText(display_text + (' *' if player.notice else ''))           # Refresh the displayed text without changing its numerical data.
        display_status.setToolTip(display_text + '\n' + (player.notice or 'Frame numbers count completed DSP results; CPI numbers include skipped CPIs.'))               # Expose explanatory text when the pointer hovers over the control.
        # Both RD pages share a selected frame and color limits. Render only the visible page.
        # Switching tabs while paused preserves the selected CPI.
        settings_key = (sensing_views['Range–Doppler (D-CLEAN)'][3].isChecked(),         # Group related values in an immutable tuple.
                        range_control.value(), doppler_unit.currentData(), doppler_limit.value(),
                        session_frequency, columns_per_slot_control.value(),
                        rd_scale_mode.currentData(), rd_min.value(), rd_max.value())
        pair_key = (frame_number, settings_key)                      # Group related values in an immutable tuple.
        page_key = (frame_number, visible_view, settings_key)        # Group related values in an immutable tuple.
        old_pair, old_page, pair, scale = last_radar_display or (None, None, None, None)
        rd_visible = visible_view in ('Range–Doppler (D-CLEAN)', 'Range–Doppler (FFT)')  # Check whether either shared range-Doppler page is currently visible.
        kwargs = dict(display_range_m=(0, range_control.value()),    # Build a mapping from keys to values.
                      doppler_unit=doppler_unit.currentData(), doppler_limit_hz=doppler_limit.value(),
                      carrier_hz=session_frequency)
        if rd_visible and pair_key != old_pair:
            try:
                pair = state.sensing_snapshot('RD pair', frame=selected, include_cfar=settings_key[0]) if selected is not None else None
            except ValueError as exc:
                # Recover from invalid on-demand CFAR settings without terminating Qt.
                # Disable the linked CFAR filters and redraw the same selected maps without detection masking.
                if not settings_key[0]:
                    raise
                print(f'[DISPLAY CFAR] {exc}', flush=True)           # Emit this status or diagnostic message to the terminal.
                for name in ('Range–Doppler (D-CLEAN)', 'Range–Doppler (FFT)'):
                    checkbox = sensing_views[name][3]
                    blocked = checkbox.blockSignals(True)            # Temporarily suppress widget signals to avoid recursive updates.
                    checkbox.setChecked(False)                       # Initialize or synchronize the checkbox state.
                    checkbox.blockSignals(blocked)                   # Temporarily suppress widget signals to avoid recursive updates.
                    checkbox.setToolTip(f'CFAR unavailable for this frame: {exc}')       # Expose explanatory text when the pointer hovers over the control.
                pair = state.sensing_snapshot('RD pair', frame=selected, include_cfar=False)
            scale = rd_color_scale(pair, rd_scale_mode.currentData(), (rd_min.value(), rd_max.value())) if pair is not None else None                # Calculate one common FFT-referenced color interval for both maps of the selected CPI.
            scale_text = f'{scale[1]:.1f} to {scale[2]:.1f} dB' if scale is not None else 'Waiting for RD frame'                 # Format the effective relative dB interval or show that no radar frame exists yet.
            rd_scale_label.setText(scale_text)                       # Refresh the displayed text without changing its numerical data.
            rd_scale_label.setToolTip(scale_text + ' | FFT peak = 0 dB')                 # Expose explanatory text when the pointer hovers over the control.
            rd_scale_mode.setToolTip(scale_text + ' | FFT peak = 0 dB')                  # Expose explanatory text when the pointer hovers over the control.
            old_pair = pair_key                                      # Mark this selected frame and color/CFAR configuration as prepared.
        if rd_visible and page_key != old_page:                      # Render the visible RD page only when its frame or display settings change.
            plots_module.update_sensing_views(sensing_views, pair, visible_view, rd_scale=scale, **kwargs)   # Use both maps' shared scale but draw only the requested range-Doppler page.
        if page_key != old_page and visible_view is not None and visible_view not in ('Range–Doppler (D-CLEAN)', 'Range–Doppler (FFT)'):
            snapshot = state.sensing_snapshot(visible_view, frame=selected) if selected is not None else None
            if visible_view == 'TDD active mask' and snapshot is None:
                snapshot = {'mask': build_tdd_mask(processor.sensing_config)}            # Group the named values into a dictionary for later lookup.
            plots_module.update_sensing_views(sensing_views, snapshot, visible_view, **kwargs)
        last_radar_display = (old_pair, page_key, pair, scale)       # Cache the frame, display request, prepared RD pair and scale for the next GUI refresh.
        # Poll session completion and finalize the worker lifecycle.
        # Offline EOF drains the PSS and radar queues before another Start is permitted.
        if workers:
            if all(not t.is_alive() for t in workers[:3]):
                stop_event.set()                                     # Signal the event to waiting threads or processes.
                if recorder is not None:
                    recorder.stop()
            if not stop_event.is_set() and ready.is_set():
                if paused:
                    detail = 'single CPI step' if stepping else 'finishing current CPI' if busy else 'paused'
                    source_status.setText(('Offline — ' if session_mode == 'offline' else 'Online RX/PSS active — radar ') + detail)                 # Refresh the displayed text without changing its numerical data.
                elif session_mode == 'offline' and not workers[0].is_alive():
                    source_status.setText('Offline EOF — finishing queued CPIs…')        # Refresh the displayed text without changing its numerical data.
                elif session_mode == 'offline':
                    source_status.setText('Offline replay — paced, lossless' if float(config.OFFLINE_PLAYBACK_SPEED) > 0 else 'Offline replay — unpaced, lossless')      # Refresh the displayed text without changing its numerical data.
                else:
                    source_status.setText(f'Online B210 running | serial: {selected_usrp_serial(serial_auto.isChecked(), serial_control.text())}')   # Refresh the displayed text without changing its numerical data.
            if stop_event.is_set() and any(t.is_alive() for t in workers):
                source_status.setText('Stopping — waiting for workers…')                 # Refresh the displayed text without changing its numerical data.
            if all(not t.is_alive() for t in workers) and (recorder is None or not recorder.snapshot()['busy']):
                error = state.health_snapshot()['last_error']
                source_status.setText(f'Stopped: {error}' if error else 'Stopped — ready to Start again')    # Refresh the displayed text without changing its numerical data.
                if error:
                    source_status.setText('USRP / input error — hover for details' if session_mode == 'online' else 'Input error — hover for details')                   # Refresh the displayed text without changing its numerical data.
                    source_status.setToolTip(str(error))             # Expose explanatory text when the pointer hovers over the control.
                window.setWindowTitle('5G sensing | Stopped')        # Set the top-level window title shown by the window manager.
                workers = []                                         # Start an empty list for the results collected below.
        update_source_controls()
        if recorder is not None:
            r = recorder.snapshot()
            record_text = 'Stop raw IQ recording' if r['active'] else 'Start raw IQ recording'
            if record_button.text() != record_text:
                record_button.setStyleSheet(red_action if r['active'] else green_action)                     # Apply Qt style rules to this widget and its child states.
                record_button.setText(record_text)                   # Refresh the displayed text without changing its numerical data.
            record_button.setEnabled(bool(workers) and ready.is_set() and not stop_event.is_set() and not (r['busy'] and not r['active']))           # Turn on or disable interaction with this widget.
            record_directory.setEnabled(bool(workers) and ready.is_set() and not stop_event.is_set() and not r['busy'])          # Turn on or disable interaction with this widget.
            record_browse.setEnabled(bool(workers) and ready.is_set() and not stop_event.is_set() and not r['busy'])             # Turn on or disable interaction with this widget.
            record_status.setText('Raw recording: ' + r['status'] +  # Refresh the displayed text without changing its numerical data.
                f" | {r['samples']:,} written samples/ch | {r['queued_samples'] / session_rate:.2f} s received" +
                (f" | {r['filename']}" if r['filename'] else ''))
            record_status.setToolTip(record_status.text() + ('\n' + str(r['error']) if r['error'] else ''))  # Expose explanatory text when the pointer hovers over the control.


    # Toggle the display state without touching the stop event or worker queues.
    # Show Play/Pause is independent of the source pause.
    def toggle_display():
        nonlocal last_scope_draw
        frames = state.display_frames()
        if display_paused:
            player.play(frames)                                      # Resume display review and eventually follow the newest radar frame.
            set_display_paused(False)
            last_scope_draw = None                                   # Use None to mark last scope draw as not yet available.
        else:
            player.pause(frames)                                     # Pin the displayed result without suspending the receiver or DSP by itself.
            set_display_paused(True)
        refresh_status(advance=False)                                # Redraw control changes without consuming the next historical frame.
        if not display_paused:
            refresh_scope()

    # Pause or resume the active acquisition session.
    # Offline checkpoints retain pending work; online pause keeps RX/PSS running and blocks radar jobs.
    def toggle_acquisition_pause():
        nonlocal pending_step, last_scope_draw
        if not workers or stop_event.is_set():
            return
        paused, _, _, _ = acquisition_pause.snapshot()
        frames = state.display_frames()
        if paused:
            pending_step = None                                      # Use None to mark pending step as not yet available.
            acquisition_pause.resume()
            player.play(frames)                                      # Resume display review and eventually follow the newest radar frame.
            set_display_paused(False)
            last_scope_draw = None                                   # Use None to mark last scope draw as not yet available.
        else:
            dropped = acquisition_pause.pause(cpi_queue)
            processor.cpi_dsp_dropped += dropped
            player.pause(frames)                                     # Pin the displayed result without suspending the receiver or DSP by itself.
            set_display_paused(True)
        refresh_status(advance=False)                                # Redraw control changes without consuming the next historical frame.

    # Navigate retained radar frames and optionally request one new CPI.
    # The display stays paused; at the newest frame Next can step a paused acquisition.
    def step_display(direction):
        nonlocal pending_step
        frames = state.display_frames()
        player.pause(frames)                                         # Pin the displayed result without suspending the receiver or DSP by itself.
        set_display_paused(True)
        before, after = player.neighbors(frames)
        if direction < 0 or after is not None:
            player.step(direction, frames)
        elif workers and workers[2].is_alive() and not stop_event.is_set():
            # Request a new processed CPI only when Next has no retained successor.
            # A paused acquisition grants one step and the GUI waits for its completion counter.
            paused, _, _, completed = acquisition_pause.snapshot()
            if paused and acquisition_pause.request_step():
                pending_step = (completed, frames[-1].number if frames else 0)           # Group related values in an immutable tuple.
        refresh_status(advance=False)                                # Redraw control changes without consuming the next historical frame.

    pause_button.clicked.connect(toggle_acquisition_pause)           # Run toggle_acquisition_pause when Qt emits the clicked signal.
    display_button.clicked.connect(toggle_display)                   # Run toggle_display when Qt emits the clicked signal.
    previous_button.clicked.connect(lambda: step_display(-1))        # Connect the clicked signal to a small inline callback.
    next_button.clicked.connect(lambda: step_display(1))             # Connect the clicked signal to a small inline callback.
    # Keep the two RD CFAR checkboxes in the same display state.
    # Block recursive signals while mirroring the toggle, then redraw the selected frame.
    def sync_cfar_checkbox(checked):
        for name in ('Range–Doppler (D-CLEAN)', 'Range–Doppler (FFT)'):
            control = sensing_views[name][3]
            previous = control.blockSignals(True)                    # Temporarily suppress widget signals to avoid recursive updates.
            control.setChecked(checked)                              # Initialize or synchronize the checkbox state.
            control.blockSignals(previous)                           # Temporarily suppress widget signals to avoid recursive updates.
        refresh_status(advance=False)                                # Redraw control changes without consuming the next historical frame.

    for name in ('Range–Doppler (D-CLEAN)', 'Range–Doppler (FFT)'):
        sensing_views[name][3].toggled.connect(sync_cfar_checkbox)   # Run sync_cfar_checkbox when Qt emits the toggled signal.
    tabs.currentChanged.connect(lambda _index: refresh_status(advance=False))            # Connect the currentChanged signal to a small inline callback.
    for control in (rd_min, rd_max):
        control.valueChanged.connect(lambda _: refresh_status(advance=False))            # Connect the valueChanged signal to a small inline callback.
    rd_scale_mode.currentIndexChanged.connect(lambda _: refresh_status(advance=False))   # Connect the currentIndexChanged signal to a small inline callback.

    # Schedule periodic status and PSS scope callbacks.
    # Qt executes both timers on the GUI thread.
    timer = QtCore.QTimer(window)                                    # Initialize a Qt timer for periodic GUI callbacks.
    timer.timeout.connect(refresh_status)                            # Run refresh_status when Qt emits the timeout signal.
    timer.start(figure_update_time)                                  # Start the configured worker, timer or session operation.
    scope_timer = QtCore.QTimer(window)                              # Initialize a Qt timer for periodic GUI callbacks.
    scope_timer.timeout.connect(refresh_scope)                       # Run refresh_scope when Qt emits the timeout signal.
    scope_timer.start(20)                                            # Start the configured worker, timer or session operation.

    # Execute the Qt event loop and coordinate shutdown.
    # The shared stop event and joins allow background workers to finish.
    window.show()                                                    # Make the application window visible.
    tabs.setCurrentWidget(sensing_views['Range–Doppler (D-CLEAN)'][0])                   # Open RD-D-CLEAN by default without depending on its numeric tab index.
    try:
        app.exec()                                                   # Execute the Qt event loop until the application closes.
    finally:
        stop_acquisition()
        for worker in workers:
            worker.join()                                            # Do not release a device until the receive thread has stopped.
        if recorder is not None:
            recorder.join()                                          # Wait for the worker to exit before releasing shared resources.



# Provide the direct-execution entry point.
# Importing this module defines its helpers without launching the program.
if __name__ == '__main__':                                           # Execute the entry point only when this file is executed directly.
    main()
