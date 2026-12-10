import os
import random
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtGui, QtWidgets
from shapely.geometry import Polygon
from shapely.ops import unary_union

from anylabeling.views.labeling.shape import Shape
from anylabeling.views.labeling.utils.polygon_split import split_polygon
from anylabeling.views.labeling.widgets.canvas import Canvas


class TestPolygonSplitGeometry(unittest.TestCase):
    def setUp(self):
        self.polygon = [(10, 10), (90, 10), (90, 90), (10, 90)]

    def test_complete_boundary_to_boundary_cut_returns_two_equal_area_parts(self):
        parts = split_polygon(self.polygon, [(50, 0), (50, 100)])

        self.assertIsNotNone(parts)
        self.assertEqual(len(parts), 2)
        self.assertAlmostEqual(
            sum(
                abs(
                    sum(
                        ring[i][0] * ring[(i + 1) % len(ring)][1]
                        - ring[(i + 1) % len(ring)][0] * ring[i][1]
                        for i in range(len(ring))
                    )
                    / 2
                )
                for ring in parts
            ),
            6400,
        )

    def test_dangling_tangent_and_three_way_cuts_are_rejected(self):
        self.assertIsNone(split_polygon(self.polygon, [(50, 50), (90, 50)]))
        self.assertIsNone(split_polygon(self.polygon, [(0, 0), (10, 10)]))
        self.assertIsNone(
            split_polygon(
                self.polygon,
                [(0, 50), (50, 50), (50, 0), (50, 100)],
            )
        )

    def test_invalid_or_self_crossing_input_is_rejected(self):
        bowtie = [(10, 10), (90, 90), (10, 90), (90, 10)]
        self.assertIsNone(split_polygon(bowtie, [(0, 50), (100, 50)]))
        self.assertIsNone(
            split_polygon(self.polygon, [(0, 0), (100, 100), (0, 100), (100, 0)])
        )

    def test_completed_cut_simplifies_only_shared_seam_without_gaps(self):
        source = [(10, 10), (30, 10), (90, 10), (90, 90), (10, 90)]
        stroke = [(50, 0)] + [
            (50 + (0.3 if i % 2 else -0.3), i) for i in range(10, 91, 2)
        ] + [(50, 100)]
        raw = split_polygon(source, stroke)
        reduced = split_polygon(source, stroke, simplify_tolerance=2)
        self.assertIsNotNone(reduced)
        self.assertLess(sum(map(len, reduced)), sum(map(len, raw)))
        parts = [Polygon(ring) for ring in reduced]
        self.assertAlmostEqual(parts[0].intersection(parts[1]).area, 0)
        self.assertAlmostEqual(
            unary_union(parts).symmetric_difference(Polygon(source)).area, 0
        )
        self.assertTrue(any((30, 10) in ring for ring in reduced))

    def test_simplification_does_not_turn_incomplete_cut_into_valid_cut(self):
        self.assertIsNone(split_polygon(
            self.polygon, [(50, 50), (50, 100)], simplify_tolerance=2
        ))

    def test_slanted_decimal_outline_reduces_dense_seam_without_fallback(self):
        source = [(10.3, 10.7), (90.9, 13.3), (88.6, 91.2), (12.8, 87.6)]
        rng = random.Random(17)
        for index in range(100):
            with self.subTest(stroke=index):
                stroke = [(50 + rng.uniform(-0.6, 0.6), y) for y in range(0, 101, 2)]
                raw = split_polygon(source, stroke)
                reduced = split_polygon(source, stroke, simplify_tolerance=2)
                self.assertIsNotNone(reduced)
                self.assertLess(sum(map(len, reduced)), sum(map(len, raw)))
                parts = [Polygon(ring) for ring in reduced]
                shared = parts[0].boundary.intersection(parts[1].boundary)
                self.assertEqual(shared.geom_type, 'LineString')
                self.assertEqual(len(shared.coords), 2)
                self.assertAlmostEqual(parts[0].intersection(parts[1]).area, 0)
                self.assertAlmostEqual(
                    unary_union(parts).symmetric_difference(Polygon(source)).area, 0
                )
                for vertex in source:
                    self.assertTrue(any(vertex in ring for ring in reduced))


class TestCanvasPolygonSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.canvas = Canvas(parent=None)
        self.canvas.resize(100, 100)
        self.canvas.scale = 1.0
        self.canvas.pixmap = QtGui.QPixmap(100, 100)
        self.canvas.pixmap.fill(QtGui.QColor(30, 60, 90))
        self.shape = Shape(label="test", shape_type="polygon")
        self.shape.points = [
            QtCore.QPointF(10, 10),
            QtCore.QPointF(90, 10),
            QtCore.QPointF(90, 90),
            QtCore.QPointF(10, 90),
        ]
        self.shape.close()
        self.canvas.load_shapes([self.shape])
        self.canvas.set_editing(True)
        self.canvas.selected_shapes = [self.shape]
        self.shape.selected = True
        self.canvas.selection_changed.connect(self.select_shapes)

    def select_shapes(self, shapes):
        for shape in self.canvas.selected_shapes:
            shape.selected = False
        self.canvas.selected_shapes = list(shapes)
        for shape in shapes:
            shape.selected = True

    def mouse_event(self, event_type, point, button, buttons):
        event = QtGui.QMouseEvent(
            event_type, QtCore.QPointF(*point), QtCore.QPointF(*point),
            button, buttons, QtCore.Qt.KeyboardModifier.NoModifier,
        )
        handlers = {
            QtCore.QEvent.Type.MouseButtonPress: self.canvas.mousePressEvent,
            QtCore.QEvent.Type.MouseButtonRelease: self.canvas.mouseReleaseEvent,
            QtCore.QEvent.Type.MouseMove: self.canvas.mouseMoveEvent,
        }
        handlers[event_type](event)

    def click(self, point):
        self.mouse_event(
            QtCore.QEvent.Type.MouseButtonPress, point,
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.LeftButton,
        )
        self.mouse_event(
            QtCore.QEvent.Type.MouseButtonRelease, point,
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton,
        )

    def tearDown(self):
        self.canvas.cancel_polygon_split()
        self.canvas.close()
        self.app.processEvents()

    def set_stroke(self, points):
        self.canvas.set_polygon_split_mode(True)
        self.canvas._choose_polygon_split_target(self.shape)
        self.canvas._polygon_split_pressed = True
        self.canvas._polygon_split_stroke = [QtCore.QPointF(*point) for point in points]

    def test_success_replaces_target_once_and_preserves_label(self):
        emitted = []
        self.canvas.polygon_split.connect(lambda original, children: emitted.append(children))
        self.set_stroke([(50, 0), (50, 100)])

        self.canvas._finish_polygon_split()

        self.assertEqual(len(self.canvas.shapes), 2)
        self.assertTrue(all(shape.label == "test" for shape in self.canvas.shapes))
        self.assertTrue(all(shape is not self.shape for shape in self.canvas.shapes))
        self.assertEqual(len(emitted), 1)
        self.assertTrue(self.canvas.is_shape_restorable)

    def test_completed_cut_selects_only_smaller_piece(self):
        for x in (30, 70, 50):
            with self.subTest(cut_x=x):
                self.canvas.load_shapes([self.shape])
                self.select_shapes([self.shape])
                self.set_stroke([(x, 0), (x, 100)])

                self.canvas._finish_polygon_split()

                children = self.canvas.shapes
                self.assertEqual(len(children), 2)
                selected = self.canvas.selected_shapes
                self.assertEqual(len(selected), 1)
                self.assertTrue(selected[0].selected)
                areas = {
                    id(child): Polygon(
                        [(p.x(), p.y()) for p in child.points]
                    ).area
                    for child in children
                }
                self.assertEqual(areas[id(selected[0])], min(areas.values()))
                self.assertEqual(sum(child.selected for child in children), 1)

    def test_incomplete_cut_leaves_original_in_place_and_mode_ready(self):
        failures = []
        self.canvas.polygon_split_failed.connect(failures.append)
        self.set_stroke([(50, 50), (90, 50)])

        self.canvas._finish_polygon_split()

        self.assertEqual(self.canvas.shapes, [self.shape])
        self.assertTrue(self.canvas.is_polygon_split_mode)
        self.assertEqual(len(failures), 1)
        self.assertEqual(len(self.canvas._polygon_split_stroke), 2)

    def test_icon_enters_edit_mode_before_object_selection(self):
        self.canvas.set_editing(False)
        self.canvas.set_polygon_split_mode(True)

        self.assertTrue(self.canvas.editing())
        self.assertIsNone(self.canvas._polygon_split_target)
        self.click((50, 50))
        self.assertIs(self.canvas._polygon_split_target, self.shape)
        self.assertTrue(self.shape.selected)
        self.assertEqual(self.canvas._polygon_split_stroke, [])
        self.assertEqual(self.canvas.shapes, [self.shape])

    def test_clicks_accumulate_until_cut_is_complete(self):
        self.canvas.set_polygon_split_mode(True)
        self.click((50, 50))
        self.click((50, 0))
        self.click((45, 40))
        self.click((55, 65))

        self.assertEqual(len(self.canvas._polygon_split_stroke), 3)
        self.assertEqual(self.canvas.shapes, [self.shape])
        self.click((50, 100))
        self.assertEqual(len(self.canvas.shapes), 2)
        self.canvas.restore_shape()
        self.assertEqual(len(self.canvas.shapes), 1)
        self.assertEqual(self.canvas.shapes[0].points, self.shape.points)

    def test_drag_sampling_stops_on_release_and_click_resumes(self):
        self.canvas.set_polygon_split_mode(True)
        self.click((50, 50))
        self.mouse_event(
            QtCore.QEvent.Type.MouseButtonPress, (50, 0),
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.LeftButton,
        )
        self.mouse_event(
            QtCore.QEvent.Type.MouseMove, (50, 50),
            QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.LeftButton,
        )
        count = len(self.canvas._polygon_split_stroke)
        self.assertEqual(count, 2)
        self.mouse_event(
            QtCore.QEvent.Type.MouseButtonRelease, (50, 55),
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton,
        )
        self.assertEqual(len(self.canvas._polygon_split_stroke), count)
        self.mouse_event(
            QtCore.QEvent.Type.MouseMove, (60, 80),
            QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.NoButton,
        )
        self.assertEqual(len(self.canvas._polygon_split_stroke), count)
        self.click((50, 100))
        self.assertEqual(len(self.canvas.shapes), 2)

    def test_escape_discards_only_cut_and_keeps_original_points(self):
        self.set_stroke([(50, 0), (50, 40)])
        original_points = list(self.shape.points)
        event = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Escape,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        self.canvas.keyPressEvent(event)
        self.assertFalse(self.canvas.is_polygon_split_mode)
        self.assertEqual(self.canvas.shapes, [self.shape])
        self.assertEqual(self.shape.points, original_points)

    def test_drag_filters_close_samples_in_screen_space_without_interpolation(self):
        for scale in (1.0, 2.0, 0.5):
            with self.subTest(scale=scale):
                self.set_stroke([(50, 30)])
                self.canvas.scale = scale
                self.canvas._sample_polygon_split_points(
                    QtCore.QPointF(50, 30 + 9 / scale)
                )
                self.assertEqual(len(self.canvas._polygon_split_stroke), 1)
                point = QtCore.QPointF(50, 30 + 11 / scale)
                self.canvas._sample_polygon_split_points(point)
                self.assertEqual(
                    self.canvas._polygon_split_stroke,
                    [QtCore.QPointF(50, 30), point],
                )

    def test_fast_pointer_move_adds_one_real_sample_and_keeps_manual_points(self):
        self.canvas.brush_simplify_epsilon_px = 0
        self.set_stroke([(50, 0), (45, 20), (46, 21)])
        self.canvas.brush_point_distance = 1
        self.canvas._sample_polygon_split_points(QtCore.QPointF(50, 80))
        self.assertEqual(len(self.canvas._polygon_split_stroke), 4)
        self.canvas._append_polygon_split_point(QtCore.QPointF(51, 81))
        self.assertEqual(len(self.canvas._polygon_split_stroke), 5)
        self.canvas._append_polygon_split_point(QtCore.QPointF(50, 100))
        self.canvas._finish_polygon_split()
        self.assertEqual(len(self.canvas.shapes), 2)
        for shape in self.canvas.shapes:
            self.assertIn(QtCore.QPointF(45, 20), shape.points)
            self.assertIn(QtCore.QPointF(46, 21), shape.points)

    def test_boundary_crossing_is_kept_even_below_sampling_threshold(self):
        self.set_stroke([(50, 0), (50, 85)])
        self.canvas._sample_polygon_split_points(QtCore.QPointF(50, 91))
        self.canvas._finish_polygon_split(quiet=True)
        self.assertEqual(len(self.canvas.shapes), 2)

    def test_drag_completes_before_release_and_remaining_gesture_is_consumed(self):
        self.canvas.set_polygon_split_mode(True)
        self.click((50, 50))
        self.mouse_event(
            QtCore.QEvent.Type.MouseButtonPress, (50, 0),
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.LeftButton,
        )
        self.mouse_event(
            QtCore.QEvent.Type.MouseMove, (50, 100),
            QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.LeftButton,
        )
        self.assertEqual(len(self.canvas.shapes), 2)
        self.assertFalse(self.canvas.is_polygon_split_mode)
        self.assertTrue(self.canvas._polygon_split_suppress_until_release)
        points = [list(shape.points) for shape in self.canvas.shapes]
        backups = len(self.canvas.shapes_backups)
        self.mouse_event(
            QtCore.QEvent.Type.MouseMove, (70, 80),
            QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.LeftButton,
        )
        self.mouse_event(
            QtCore.QEvent.Type.MouseButtonRelease, (70, 80),
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton,
        )
        self.assertEqual([shape.points for shape in self.canvas.shapes], points)
        self.assertEqual(len(self.canvas.shapes_backups), backups)
        self.assertFalse(self.canvas._polygon_split_suppress_until_release)

    def test_right_click_removes_only_last_cut_point(self):
        self.set_stroke([(50, 0), (45, 40), (55, 65)])
        original_points = list(self.shape.points)
        for event_type, buttons in (
            (QtCore.QEvent.Type.MouseButtonPress, QtCore.Qt.MouseButton.RightButton),
            (QtCore.QEvent.Type.MouseButtonRelease, QtCore.Qt.MouseButton.NoButton),
        ):
            self.mouse_event(
                event_type, (60, 70), QtCore.Qt.MouseButton.RightButton, buttons,
            )
        self.assertEqual(
            self.canvas._polygon_split_stroke,
            [QtCore.QPointF(50, 0), QtCore.QPointF(45, 40)],
        )
        self.assertEqual(self.shape.points, original_points)
        self.assertEqual(self.canvas.shapes, [self.shape])

    def test_right_hold_removes_cut_points_until_empty_without_changing_target(self):
        self.set_stroke([(50, 0), (45, 40), (55, 65)])
        points = list(self.shape.points)
        self.mouse_event(
            QtCore.QEvent.Type.MouseButtonPress, (60, 70),
            QtCore.Qt.MouseButton.RightButton, QtCore.Qt.MouseButton.RightButton,
        )
        for _ in range(5):
            self.canvas._repeat_point_undo()
        self.mouse_event(
            QtCore.QEvent.Type.MouseButtonRelease, (60, 70),
            QtCore.Qt.MouseButton.RightButton, QtCore.Qt.MouseButton.NoButton,
        )
        self.assertEqual(self.canvas._polygon_split_stroke, [])
        self.assertEqual(self.shape.points, points)
        self.assertTrue(self.canvas.is_polygon_split_mode)
        self.assertFalse(self.canvas._point_undo_timer.isActive())

    def test_selecting_target_changes_its_display_color(self):
        self.canvas.show()
        self.canvas.set_polygon_split_mode(True)
        self.app.processEvents()
        before = self.canvas.grab().toImage().pixelColor(10, 50)
        self.click((50, 50))
        self.app.processEvents()
        after = self.canvas.grab().toImage().pixelColor(10, 50)
        self.assertNotEqual(before, after)
        self.assertEqual(self.canvas._polygon_split_stroke, [])

    def test_cut_target_interior_is_transparent_and_fill_returns_on_exit(self):
        self.canvas.show_masks = True
        self.canvas.set_fill_drawing(True)
        self.canvas.show_labels = False
        self.canvas.show_texts = False
        self.canvas.show_groups = False
        self.canvas.cross_line_show = False
        self.canvas.show()
        self.canvas.set_polygon_split_mode(True)
        self.click((50, 50))
        self.app.processEvents()
        original = self.canvas.pixmap.toImage().pixelColor(30, 60)
        cutting = self.canvas.grab().toImage().pixelColor(30, 60)
        self.assertEqual(cutting, original)
        self.canvas.cancel_polygon_split()
        self.app.processEvents()
        restored = self.canvas.grab().toImage().pixelColor(30, 60)
        self.assertNotEqual(restored, original)


if __name__ == "__main__":
    unittest.main()
