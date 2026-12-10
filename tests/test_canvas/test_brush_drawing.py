import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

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

    def mouse_button_event(self, event_type, pos, button, buttons):
        event = QtGui.QMouseEvent(
            event_type,
            QtCore.QPointF(*pos),
            QtCore.QPointF(*pos),
            button,
            buttons,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        if event_type == QtCore.QEvent.Type.MouseButtonPress:
            self.canvas.mousePressEvent(event)
        else:
            self.canvas.mouseReleaseEvent(event)

    @staticmethod
    def tablet_event(event_type, pos, button, buttons, pressure=None):
        event = SimpleNamespace(
            type=lambda: event_type,
            position=lambda: QtCore.QPointF(*pos),
            button=lambda: button,
            buttons=lambda: buttons,
            modifiers=lambda: QtCore.Qt.KeyboardModifier.NoModifier,
            accept=lambda: None,
            ignore=lambda: None,
        )
        if pressure is not None:
            event.pressure = lambda: pressure
        return event

    def test_mouse_move_without_left_button_only_updates_preview(self):
        self.mouse_move((80.0, 50.0), QtCore.Qt.MouseButton.NoButton)

        self.assertEqual(len(self.canvas.current.points), 3)

    def test_left_drag_samples_until_move_and_release_adds_no_endpoint(self):
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonPress,
            (50.0, 50.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        self.mouse_move((80.0, 50.0), QtCore.Qt.MouseButton.LeftButton)
        sampled_count = len(self.canvas.current.points)
        self.assertGreater(sampled_count, 3)

        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            (90.0, 50.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
        self.assertEqual(len(self.canvas.current.points), sampled_count)

    def test_single_click_adds_one_point(self):
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonPress,
            (80.0, 50.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            (80.0, 50.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
        self.assertEqual(len(self.canvas.current.points), 4)

    def test_clicking_start_closes_polygon(self):
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonPress,
            (10.0, 10.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            (10.0, 10.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
        self.assertIsNone(self.canvas.current)
        self.assertTrue(self.canvas.shapes[-1].is_closed())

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

    def test_release_helper_does_not_add_point_or_close_polygon(self):
        count = len(self.canvas.current.points)
        self.assertFalse(
            self.canvas._finish_brush_on_release(QtCore.QPointF(11.0, 11.0))
        )
        self.assertEqual(len(self.canvas.current.points), count)
        self.assertFalse(self.canvas.current.is_closed())

    def test_escape_keeps_brush_tool_selected(self):
        event = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Escape,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )

        self.canvas.keyPressEvent(event)

        self.assertIsNone(self.canvas.current)
        self.assertTrue(self.canvas._brush_drawing)

    def test_escape_allows_brush_drawing_to_continue(self):
        event = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Escape,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        self.canvas.keyPressEvent(event)

        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonPress,
            (80.0, 20.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            (80.0, 20.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )

        self.assertIsNotNone(self.canvas.current)
        self.assertEqual(len(self.canvas.current.points), 1)
        self.assertTrue(self.canvas._brush_drawing)

    def test_undo_to_empty_keeps_brush_tool_selected(self):
        self.canvas.current.points = [QtCore.QPointF(10.0, 10.0)]

        self.canvas.undo_last_point()

        self.assertIsNone(self.canvas.current)
        self.assertTrue(self.canvas._brush_drawing)

    def test_backspace_to_empty_keeps_brush_tool_selected(self):
        self.canvas.current.points = [QtCore.QPointF(10.0, 10.0)]
        event = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_Backspace,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )

        self.canvas.keyPressEvent(event)

        self.assertIsNone(self.canvas.current)
        self.assertTrue(self.canvas._brush_drawing)
        self.assertTrue(self.canvas.drawing())
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonPress,
            (80.0, 20.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            (80.0, 20.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
        self.assertIsNotNone(self.canvas.current)

    def test_switching_to_another_creation_tool_discards_draft(self):
        self.canvas.set_drawing_tool("rectangle")
        self.assertIsNone(self.canvas.current)
        self.assertEqual(self.canvas.line.points, [])

    def test_switching_through_selection_mode_discards_draft(self):
        self.canvas.set_drawing_tool("rectangle", editing=True)
        self.assertIsNone(self.canvas.current)
        self.canvas.set_drawing_tool("polygon", brush_drawing=True)
        self.assertIsNone(self.canvas.current)

    def test_middle_drag_pan_emits_scroll_without_changing_draft(self):
        from PyQt6.QtTest import QSignalSpy

        spy = QSignalSpy(self.canvas.scroll_request)
        original = self.canvas.current.copy()
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonPress,
            (10.0, 10.0),
            QtCore.Qt.MouseButton.MiddleButton,
            QtCore.Qt.MouseButton.MiddleButton,
        )
        move = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseMove,
            QtCore.QPointF(40.0, 30.0),
            QtCore.QPointF(40.0, 30.0),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.MiddleButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        self.canvas.mouseMoveEvent(move)
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            (40.0, 30.0),
            QtCore.Qt.MouseButton.MiddleButton,
            QtCore.Qt.MouseButton.NoButton,
        )

        self.assertEqual(len(spy), 2)
        self.assertEqual(self.canvas.current.points, original.points)

    def test_middle_pan_ignores_local_coordinate_change_caused_by_scroll(self):
        from PyQt6.QtTest import QSignalSpy

        spy = QSignalSpy(self.canvas.scroll_request)
        press = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QPointF(10, 10), QtCore.QPointF(100, 100),
            QtCore.Qt.MouseButton.MiddleButton, QtCore.Qt.MouseButton.MiddleButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        self.canvas.mousePressEvent(press)
        for local_x in (40, 70):
            move = QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPointF(local_x, 30), QtCore.QPointF(130, 120),
                QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.MiddleButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
            self.canvas.mouseMoveEvent(move)
        self.assertEqual([event[0] for event in spy], [-30, -20])

    def test_right_hold_repeats_undo_and_stops_on_release(self):
        from PyQt6.QtTest import QTest

        self.canvas.current.points = [QtCore.QPointF(x, 20) for x in range(30)]
        with patch(
            "anylabeling.views.labeling.widgets.canvas.POINT_UNDO_HOLD_DELAY_MS", 5
        ), patch(
            "anylabeling.views.labeling.widgets.canvas.POINT_UNDO_REPEAT_INTERVAL_MS", 5
        ):
            self.mouse_button_event(
                QtCore.QEvent.Type.MouseButtonPress, (80, 80),
                QtCore.Qt.MouseButton.RightButton, QtCore.Qt.MouseButton.RightButton,
            )
            QTest.qWait(80)
            count = len(self.canvas.current.points)
            self.assertLessEqual(count, 28)
            self.mouse_button_event(
                QtCore.QEvent.Type.MouseButtonRelease, (80, 80),
                QtCore.Qt.MouseButton.RightButton, QtCore.Qt.MouseButton.NoButton,
            )
            self.assertEqual(len(self.canvas.current.points), count)
            QTest.qWait(40)
            self.assertEqual(len(self.canvas.current.points), count)
            self.assertFalse(self.canvas._point_undo_timer.isActive())

    def test_right_hold_stops_at_empty_draft_without_deleting_saved_shapes(self):
        saved = self.canvas.current.copy()
        saved.close()
        self.canvas.shapes = [saved]
        self.canvas._start_point_undo()
        for _ in range(6):
            self.canvas._repeat_point_undo()
        self.assertIsNone(self.canvas.current)
        self.assertTrue(self.canvas._brush_drawing)
        self.assertEqual(self.canvas.shapes, [saved])
        self.assertFalse(self.canvas._point_undo_timer.isActive())

    def test_changing_tool_cancels_right_hold(self):
        self.canvas._start_point_undo()
        self.assertTrue(self.canvas._point_undo_timer.isActive())
        self.canvas.set_drawing_tool("point")
        self.assertFalse(self.canvas._point_undo_timer.isActive())
        self.assertIsNone(self.canvas._point_undo_target)

    def test_focus_loss_stops_right_hold_and_consumes_its_release(self):
        points = list(self.canvas.current.points)
        self.canvas._start_point_undo()
        self.canvas.focusOutEvent(None)
        self.assertFalse(self.canvas._point_undo_timer.isActive())
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonRelease, (80, 80),
            QtCore.Qt.MouseButton.RightButton, QtCore.Qt.MouseButton.NoButton,
        )
        self.assertEqual(self.canvas.current.points, points)

    def test_pen_near_tip_button_pans_and_does_not_route_as_mouse_drag(self):
        from PyQt6.QtTest import QSignalSpy

        spy = QSignalSpy(self.canvas.scroll_request)
        press = self.tablet_event(
            QtCore.QEvent.Type.TabletPress,
            (10.0, 10.0),
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.MouseButton.RightButton,
        )
        move = self.tablet_event(
            QtCore.QEvent.Type.TabletMove,
            (40.0, 30.0),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.RightButton,
        )
        release = self.tablet_event(
            QtCore.QEvent.Type.TabletRelease,
            (40.0, 30.0),
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.MouseButton.NoButton,
        )
        with (
            patch.object(self.canvas, "mousePressEvent") as mouse_press,
            patch.object(self.canvas, "mouseReleaseEvent") as mouse_release,
        ):
            self.canvas.tabletEvent(press)
            self.canvas.tabletEvent(move)
            self.canvas.tabletEvent(release)

        self.assertEqual(len(spy), 2)
        self.assertEqual(spy[0][0], 75.0)
        self.assertEqual(spy[0][2], 2)
        self.assertEqual(spy[1][0], 50.0)
        self.assertEqual(spy[1][2], 2)
        mouse_press.assert_not_called()
        mouse_release.assert_not_called()

    def test_right_click_only_undoes_one_draft_point_without_menu(self):
        original = list(self.canvas.current.points)
        with patch.object(self.canvas.menus[0], "exec") as menu:
            for kind in (
                QtCore.QEvent.Type.MouseButtonPress,
                QtCore.QEvent.Type.MouseButtonRelease,
            ):
                self.mouse_button_event(
                    kind,
                    (80.0, 80.0),
                    QtCore.Qt.MouseButton.RightButton,
                    QtCore.Qt.MouseButton.NoButton,
                )
            self.assertEqual(self.canvas.current.points, original[:-1])
            self.assertTrue(self.canvas._brush_drawing)
            self.canvas.current = None
            self.mouse_button_event(
                QtCore.QEvent.Type.MouseButtonRelease,
                (80.0, 80.0),
                QtCore.Qt.MouseButton.RightButton,
                QtCore.Qt.MouseButton.NoButton,
            )
            menu.assert_not_called()

    def test_custom_keyboard_binding_disables_right_click_undo(self):
        self.canvas.undo_point_binding = "Ctrl+Z"
        original = list(self.canvas.current.points)
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            (80.0, 80.0),
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.MouseButton.NoButton,
        )
        self.assertEqual(self.canvas.current.points, original)

    def test_wheel_zooms_without_modifiers_and_preserves_points(self):
        from PyQt6.QtTest import QSignalSpy

        spy = QSignalSpy(self.canvas.zoom_request)
        original = list(self.canvas.current.points)
        for delta in (120, -120):
            self.canvas.wheelEvent(
                QtGui.QWheelEvent(
                    QtCore.QPointF(30, 30),
                    QtCore.QPointF(30, 30),
                    QtCore.QPoint(),
                    QtCore.QPoint(0, delta),
                    QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.KeyboardModifier.NoModifier,
                    QtCore.Qt.ScrollPhase.NoScrollPhase,
                    False,
                )
            )
        self.assertEqual([entry[0] for entry in spy], [120, -120])
        self.assertEqual(self.canvas.current.points, original)

    def test_pen_near_tip_button_click_remains_right_click(self):
        press = self.tablet_event(
            QtCore.QEvent.Type.TabletPress,
            (10.0, 10.0),
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.MouseButton.RightButton,
        )
        release = self.tablet_event(
            QtCore.QEvent.Type.TabletRelease,
            (10.0, 10.0),
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.MouseButton.NoButton,
        )
        with (
            patch.object(self.canvas, "mousePressEvent") as mouse_press,
            patch.object(self.canvas, "mouseReleaseEvent") as mouse_release,
        ):
            self.canvas.tabletEvent(press)
            self.canvas.tabletEvent(release)

        mouse_press.assert_called_once_with(release)
        mouse_release.assert_called_once_with(release)

    def test_pen_far_side_button_vertical_drag_zooms_both_directions(self):
        from PyQt6.QtTest import QSignalSpy

        spy = QSignalSpy(self.canvas.zoom_request)
        self.canvas.tabletEvent(
            self.tablet_event(
                QtCore.QEvent.Type.TabletPress,
                (20.0, 50.0),
                QtCore.Qt.MouseButton.MiddleButton,
                QtCore.Qt.MouseButton.MiddleButton,
            )
        )
        self.canvas.tabletEvent(
            self.tablet_event(
                QtCore.QEvent.Type.TabletMove,
                (20.0, 20.0),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.MiddleButton,
            )
        )
        self.canvas.tabletEvent(
            self.tablet_event(
                QtCore.QEvent.Type.TabletMove,
                (20.0, 50.0),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.MiddleButton,
            )
        )
        self.canvas.tabletEvent(
            self.tablet_event(
                QtCore.QEvent.Type.TabletRelease,
                (20.0, 50.0),
                QtCore.Qt.MouseButton.MiddleButton,
                QtCore.Qt.MouseButton.NoButton,
            )
        )

        self.assertEqual(len(spy), 6)
        self.assertEqual(spy[0][0], 120)
        self.assertEqual(spy[2][0], 120)
        self.assertEqual(spy[3][0], -120)
        self.assertEqual(spy[5][0], -120)

    def test_pen_far_side_button_reported_as_hover_left_button_zooms(self):
        from PyQt6.QtTest import QSignalSpy

        spy = QSignalSpy(self.canvas.zoom_request)
        left = QtCore.Qt.MouseButton.LeftButton
        self.canvas.tabletEvent(
            self.tablet_event(
                QtCore.QEvent.Type.TabletPress,
                (20.0, 50.0),
                left,
                left,
                pressure=0.0,
            )
        )
        self.canvas.tabletEvent(
            self.tablet_event(
                QtCore.QEvent.Type.TabletMove,
                (20.0, 42.0),
                QtCore.Qt.MouseButton.NoButton,
                left,
                pressure=0.0,
            )
        )
        self.canvas.tabletEvent(
            self.tablet_event(
                QtCore.QEvent.Type.TabletRelease,
                (20.0, 42.0),
                left,
                QtCore.Qt.MouseButton.NoButton,
                pressure=0.0,
            )
        )

        self.assertEqual(len(spy), 1)
        self.assertEqual(spy[0][0], 120)

    def test_pen_zoom_recognizes_middle_button_state_without_press_button(
        self,
    ):
        from PyQt6.QtTest import QSignalSpy

        spy = QSignalSpy(self.canvas.zoom_request)
        middle = QtCore.Qt.MouseButton.MiddleButton
        self.canvas.tabletEvent(
            self.tablet_event(
                QtCore.QEvent.Type.TabletPress,
                (20.0, 50.0),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton | middle,
            )
        )
        self.canvas.tabletEvent(
            self.tablet_event(
                QtCore.QEvent.Type.TabletMove,
                (20.0, 26.0),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton | middle,
            )
        )
        self.canvas.tabletEvent(
            self.tablet_event(
                QtCore.QEvent.Type.TabletRelease,
                (20.0, 26.0),
                middle,
                QtCore.Qt.MouseButton.LeftButton,
            )
        )

        self.assertEqual(len(spy), 3)
        self.assertEqual(spy[0][0], 120)

    def test_pen_shape_dialog_signal_waits_until_tablet_release(self):
        from PyQt6.QtTest import QSignalSpy

        self.canvas.create_mode = "rectangle"
        self.canvas._brush_drawing = False
        self.canvas.current = Shape(shape_type="rectangle")
        self.canvas.current.points = [QtCore.QPointF(10.0, 10.0)]
        self.canvas.line.points = [
            QtCore.QPointF(10.0, 10.0),
            QtCore.QPointF(10.0, 10.0),
        ]
        spy = QSignalSpy(self.canvas.new_shape)

        self.canvas.tabletEvent(
            self.tablet_event(
                QtCore.QEvent.Type.TabletPress,
                (80.0, 80.0),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
            )
        )

        self.assertEqual(len(self.canvas.shapes), 1)
        self.assertEqual(len(spy), 0)
        self.assertTrue(self.canvas._tablet_shape_notification_pending)

        self.canvas.tabletEvent(
            self.tablet_event(
                QtCore.QEvent.Type.TabletRelease,
                (80.0, 80.0),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
            )
        )

        self.assertEqual(len(spy), 1)
        self.assertFalse(self.canvas._tablet_shape_notification_pending)

    def test_mouse_shape_dialog_signal_still_emits_on_completion(self):
        from PyQt6.QtTest import QSignalSpy

        self.canvas.create_mode = "rectangle"
        self.canvas._brush_drawing = False
        self.canvas.current = Shape(shape_type="rectangle")
        self.canvas.current.points = [QtCore.QPointF(10.0, 10.0)]
        self.canvas.line.points = [
            QtCore.QPointF(10.0, 10.0),
            QtCore.QPointF(10.0, 10.0),
        ]
        spy = QSignalSpy(self.canvas.new_shape)

        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonPress,
            (80.0, 80.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )

        self.assertEqual(len(spy), 1)
        self.assertFalse(self.canvas._tablet_shape_notification_pending)

    def test_cancelled_shape_keeps_all_points_for_continuation(self):
        points = [
            QtCore.QPointF(10.0, 10.0),
            QtCore.QPointF(10.0, 50.0),
            QtCore.QPointF(50.0, 50.0),
        ]
        shape = Shape(shape_type="polygon")
        shape.points = list(points)
        shape.close()
        self.canvas.shapes = [shape]
        self.canvas.create_mode = "polygon"
        self.canvas.current = None

        self.canvas.undo_last_line()

        self.assertIs(self.canvas.current, shape)
        self.assertFalse(self.canvas.current.is_closed())
        self.assertEqual(self.canvas.current.points, points)
        self.assertEqual(self.canvas.line.points, [points[-1], points[0]])

    def test_cancelled_fixed_shape_keeps_points_and_allows_next_shape(self):
        points = [
            QtCore.QPointF(10.0, 10.0),
            QtCore.QPointF(10.0, 50.0),
            QtCore.QPointF(50.0, 50.0),
            QtCore.QPointF(50.0, 10.0),
        ]
        shape = Shape(shape_type="rectangle")
        shape.points = list(points)
        shape.close()
        self.canvas.shapes = [shape]
        self.canvas.create_mode = "rectangle"
        self.canvas.current = None

        self.canvas.undo_last_line()

        self.assertEqual(self.canvas.shapes, [shape])
        self.assertEqual(shape.points, points)
        self.assertTrue(shape.is_closed())
        self.assertIsNone(self.canvas.current)

        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonPress,
            (70.0, 70.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        self.assertEqual(shape.points, points)
        self.assertIsNotNone(self.canvas.current)
        self.assertEqual(len(self.canvas.current.points), 1)

    def test_mouse_middle_button_does_not_trigger_pen_zoom_mapping(self):
        from PyQt6.QtTest import QSignalSpy

        spy = QSignalSpy(self.canvas.zoom_request)
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonPress,
            (20.0, 50.0),
            QtCore.Qt.MouseButton.MiddleButton,
            QtCore.Qt.MouseButton.MiddleButton,
        )
        self.mouse_move((20.0, 20.0), QtCore.Qt.MouseButton.MiddleButton)

        self.assertEqual(len(spy), 0)

    def test_stale_highlight_index_is_cleared_during_repaint(self):
        shape = self.canvas.current
        self.canvas.h_shape = shape
        self.canvas.h_vertex = 12
        self.canvas.prev_h_shape = shape
        self.canvas.prev_h_vertex = 12
        shape.highlight_vertex(12, Shape.NEAR_VERTEX)
        path = QtGui.QPainterPath()

        self.canvas._clear_stale_shape_hover(shape)
        shape.draw_vertex(path, 12)

        self.assertIsNone(shape._highlight_index)
        self.assertIsNone(self.canvas.h_vertex)
        self.assertIsNone(self.canvas.prev_h_vertex)

    def test_completed_brush_polygon_simplifies_sampled_points(self):
        self.canvas.brush_simplify_epsilon_px = 1.5
        original_points = [
            QtCore.QPointF(10.0, 10.0),
            QtCore.QPointF(20.0, 10.4),
            QtCore.QPointF(30.0, 9.8),
            QtCore.QPointF(40.0, 10.2),
            QtCore.QPointF(40.0, 40.0),
            QtCore.QPointF(10.0, 40.0),
        ]
        self.canvas.current.points = list(original_points)

        self.canvas.finalise()

        self.assertLess(len(self.canvas.shapes[-1].points), 6)

        self.assertGreaterEqual(len(self.canvas.shapes[-1].points), 3)

        self.canvas.undo_last_line()

        self.assertEqual(self.canvas.current.points, original_points)
        self.assertEqual(self.canvas.current[0], original_points[0])

    def test_cancel_brush_close_click_does_not_add_or_move_vertices(self):
        self.canvas.brush_simplify_epsilon_px = 1.5
        original_points = [
            QtCore.QPointF(10.0, 10.0),
            QtCore.QPointF(20.0, 10.4),
            QtCore.QPointF(30.0, 9.8),
            QtCore.QPointF(40.0, 10.2),
            QtCore.QPointF(40.0, 40.0),
            QtCore.QPointF(10.0, 40.0),
        ]
        self.canvas.current.points = list(original_points)
        self.canvas.line.points = [original_points[-1], original_points[0]]

        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonPress,
            (10.0, 10.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            (10.0, 10.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
        self.assertEqual(len(self.canvas.shapes), 1)

        self.canvas.undo_last_line()

        self.assertEqual(self.canvas.current.points, original_points)
        self.assertEqual(self.canvas.current[0], original_points[0])

    def test_orphan_release_after_cancel_does_not_add_brush_vertex(self):
        original_points = list(self.canvas.current.points)
        # This is the state after the closing gesture opened the label dialog
        # and was cancelled. The dialog's release must not become a new point.
        self.canvas._brush_gesture_start = None
        self.canvas._brush_gesture_moved = False

        self.mouse_button_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            (80.0, 80.0),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )

        self.assertEqual(self.canvas.current.points, original_points)
        self.assertEqual(self.canvas.current[0], original_points[0])
