"""Single-line status labels whose text never changes layout size."""
# Load the dependencies used by this module.
# The widget keeps changing session and player messages from expanding the main window.
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets                    # Qt widgets, timers, event handling and drawing through the selected binding.


# Implement a status label that does not resize its parent layout.
# Qt uses fixed geometry hints while the painter elides long messages and hover exposes full text.
class StatusLabel(QtWidgets.QLabel):
    # Configure the one-line status widget.
    # The toolbar and acquisition area can show changing messages without requesting more layout space.
    def __init__(self, text='', *, width=0, parent=None):
        super().__init__(text, parent)                               # Initialize the Qt QLabel base class with its text and parent widget.
        self._preferred_width = width                                # Store a width independent of changing status text.
        self.setWordWrap(False)                                      # Keep status text on one line to avoid changing toolbar height.
        self.setTextFormat(QtCore.Qt.TextFormat.PlainText)           # Interpret status and error messages as literal text, not markup.
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,     # Ignore text width when distributing horizontal layout space.
                           QtWidgets.QSizePolicy.Policy.Fixed)       # Keep vertical geometry fixed while status text changes.
        self.setToolTip(text)                                        # Make the complete, potentially elided message available on hover.

    # Report preferred widget geometry to Qt.
    # Use a fixed requested width rather than measuring the current message.
    def sizeHint(self):
        return QtCore.QSize(self._preferred_width, self.fontMetrics().height() + 4)      # Tell Qt the preferred layout width and one-line text height.

    # Permit a compact horizontal layout.
    # Keep one line of vertical space while allowing the label width to shrink.
    def minimumSizeHint(self):
        return QtCore.QSize(0, self.fontMetrics().height() + 4)      # Permit horizontal shrinkage without hiding the label's height.

    # Update status text only when the value changes.
    # The full tooltip and repaint remain synchronized with the visible label.
    def setText(self, text):
        if text == self.text():                                      # Avoid repainting a label when its message is unchanged.
            return
        super().setText(text)                                        # Update the QLabel text only on a real state change.
        self.setToolTip(text)                                        # Make the complete, potentially elided message available on hover.
        self.update()                                                # Schedule a repaint through Qt's event loop.

    # Draw a single clipped status line using Qt font metrics.
    # The tooltip retains the full message even when the window is too narrow.
    def paintEvent(self, event):
        painter = QtGui.QPainter(self)                               # Create a painter for the label's own widget surface.
        rect = self.contentsRect()                                   # Get the content area available inside the widget.
        text = self.fontMetrics().elidedText(' '.join(self.text().split()),              # Collapse whitespace and truncate long text to the visible area.
                                             QtCore.Qt.TextElideMode.ElideRight,         # Add an ellipsis at the right side when the message is too long.
                                             max(0, rect.width()))   # Ensure the width passed to font metrics cannot be negative.
        painter.setPen(self.palette().color(QtGui.QPalette.ColorRole.WindowText))        # Use the current theme's standard foreground text color.
        painter.drawText(rect, int(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter), text)              # Draw a left-aligned, vertically centered single-line label.
