import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtCore, QtGui, QtWidgets

    from anylabeling.views.labeling.shape import Shape
    from anylabeling.views.labeling.widgets.canvas import Canvas

    PYQT_AVAILABLE = True
except Exception:
    PYQT_AVAILABLE = False


@unittest.skipUnless(
    PYQT_AVAILABLE, "PyQt6 is required for canvas brush drawing tests"
)
class TestCanvasBrushDrawing(unittest.TestCase):

    def setUp(self):
        self.app = QtWidgets.QApplication.instance()
        if self.app is None:
            self.app = QtWidgets.QApplication([])
        self.canvas = Canvas(parent=None)
        self.canvas.resize(100, 100)
        self.canvas.pixmap = QtGui.QPixmap(100, 100)
        self.canvas.scale = 1.0
        self.canvas.set_editing(False)
        self.canvas.create_mode = "polygon"
        self.canvas._brush_drawing = True
        self.canvas.current = Shape(shape_type="polygon")
        self.canvas.current.points = [
            QtCore.QPointF(10.0, 10.0),
            QtCore.QPointF(10.0, 50.0),
            QtCore.QPointF(50.0, 50.0),
        ]
        self.canvas.line.points = [
            QtCore.QPointF(50.0, 50.0),
            QtCore.QPointF(50.0, 50.0),
        ]

    def tearDown(self):
        self.canvas.close()
        self.app.processEvents()

    def mouse_move(self, pos, buttons):
        event = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseMove,
            QtCore.QPointF(*pos),
            QtCore.QPointF(*pos),
            QtCore.Qt.MouseButton.NoButton,
            buttons,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        self.canvas.mouseMoveEvent(event)

    def test_mouse_move_without_left_button_samples_freehand_points(self):
        self.mouse_move((80.0, 50.0), QtCore.Qt.MouseButton.NoButton)

        self.assertEqual(len(self.canvas.current.points), 5)
        self.assertEqual(
            self.canvas.current.points[-2], QtCore.QPointF(65.0, 50.0)
        )
        self.assertEqual(
            self.canvas.current.points[-1], QtCore.QPointF(80.0, 50.0)
        )

    def test_crossing_start_is_detected_as_closed(self):
        self.canvas.current.points[-1] = QtCore.QPointF(50.0, 10.0)

        can_close = self.canvas._brush_drawing_can_close(
            QtCore.QPointF(0.0, 10.0)
        )

        self.assertTrue(can_close)

    def test_mouse_move_near_start_does_not_finalize_polygon(self):
        self.mouse_move((11.0, 11.0), QtCore.Qt.MouseButton.NoButton)

        self.assertIsNotNone(self.canvas.current)
        self.assertEqual(len(self.canvas.shapes), 0)
        self.assertEqual(len(self.canvas.current.points), 3)

    def test_click_near_start_closes_polygon(self):
        self.canvas._append_brush_click_point(
            QtCore.QPointF(11.0, 11.0),
            QtCore.Qt.KeyboardModifier.NoModifier,
        )

        self.assertTrue(self.canvas.current.is_closed())

    def test_release_near_start_closes_polygon(self):
        self.assertTrue(
            self.canvas._finish_brush_on_release(QtCore.QPointF(11.0, 11.0))
        )
        self.assertIsNone(self.canvas.current)
        self.assertTrue(self.canvas.shapes[-1].is_closed())

    def test_escape_keeps_brush_tool_selected(self):
        event = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Escape,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )

        self.canvas.keyPressEvent(event)

        self.assertIsNone(self.canvas.current)
        self.assertTrue(self.canvas._brush_drawing)

    def test_undo_to_empty_keeps_brush_tool_selected(self):
        self.canvas.current.points = [QtCore.QPointF(10.0, 10.0)]

        self.canvas.undo_last_point()

        self.assertIsNone(self.canvas.current)
        self.assertTrue(self.canvas._brush_drawing)

    def test_completed_brush_polygon_simplifies_sampled_points(self):
        self.canvas.brush_simplify_epsilon_px = 1.5
        self.canvas.current.points = [
            QtCore.QPointF(10.0, 10.0),
            QtCore.QPointF(20.0, 10.4),
            QtCore.QPointF(30.0, 9.8),
            QtCore.QPointF(40.0, 10.2),
            QtCore.QPointF(40.0, 40.0),
            QtCore.QPointF(10.0, 40.0),
        ]

        self.canvas.finalise()

        self.assertLess(len(self.canvas.shapes[-1].points), 6)

        self.assertGreaterEqual(len(self.canvas.shapes[-1].points), 3)
