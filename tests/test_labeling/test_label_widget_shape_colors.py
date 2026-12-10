import copy
import os
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtGui, QtWidgets

from anylabeling.views.labeling.label_widget import LabelingWidget
from anylabeling.views.labeling.settings.schema import load_template_config
from anylabeling.views.labeling.shape import Shape


class TestLabelWidgetShapeColors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            []
        )

    def test_label_coloring_preserves_configured_selected_outline(self):
        config = copy.deepcopy(load_template_config())
        config["shape"]["select_line_color"] = [17, 83, 201, 127]
        widget = SimpleNamespace(
            _config=config, _get_rgb_by_label=lambda label: (220, 40, 90)
        )
        shape = Shape(label="test", shape_type="polygon")
        shape.points = [
            QtCore.QPointF(10, 10),
            QtCore.QPointF(90, 10),
            QtCore.QPointF(50, 90),
        ]
        shape.close()

        LabelingWidget._update_shape_color(widget, shape)

        expected = QtGui.QColor(17, 83, 201, 127)
        self.assertEqual(shape.select_line_color, expected)
        self.assertEqual(shape.line_color, QtGui.QColor(220, 40, 90))
        shape.selected = True
        image = QtGui.QImage(100, 100, QtGui.QImage.Format.Format_ARGB32)
        image.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(image)
        try:
            shape.paint(painter)
            self.assertEqual(painter.pen().color(), expected)
        finally:
            painter.end()

    def test_vertex_colors_survive_label_refresh_and_shape_copy(self):
        config = copy.deepcopy(load_template_config())
        config["shape"]["vertex_fill_color"] = [31, 171, 83, 129]
        config["shape"]["hvertex_fill_color"] = [211, 71, 161, 203]
        widget = SimpleNamespace(
            _config=config, _get_rgb_by_label=lambda label: (220, 40, 90)
        )
        original = Shape(label="test", shape_type="polygon")
        original.points = [
            QtCore.QPointF(20, 20),
            QtCore.QPointF(80, 20),
            QtCore.QPointF(50, 80),
        ]
        original.close()
        LabelingWidget._update_shape_color(widget, original)

        for shape in (original, original.copy()):
            with self.subTest(copied=shape is not original):
                # Loading, cutting, and label changes all recolor objects.
                widget._get_rgb_by_label = lambda label: (41, 99, 177)
                LabelingWidget._update_shape_color(widget, shape)
                self.assertEqual(
                    shape.vertex_fill_color, QtGui.QColor(31, 171, 83, 129)
                )
                self.assertEqual(
                    shape.hvertex_fill_color, QtGui.QColor(211, 71, 161, 203)
                )
                shape.selected = True
                shape.fill = False
                for mode in (None, Shape.NEAR_VERTEX, Shape.MOVE_VERTEX):
                    with self.subTest(highlight_mode=mode):
                        shape.highlight_clear()
                        if mode is not None:
                            shape.highlight_vertex(1, mode)
                        image = QtGui.QImage(
                            100, 100, QtGui.QImage.Format.Format_ARGB32
                        )
                        image.fill(QtCore.Qt.GlobalColor.transparent)
                        painter = QtGui.QPainter(image)
                        painter.setCompositionMode(
                            QtGui.QPainter.CompositionMode.CompositionMode_Source
                        )
                        try:
                            shape.paint(painter)
                        finally:
                            painter.end()
                        expected = (
                            shape.vertex_fill_color
                            if mode is None
                            else shape.hvertex_fill_color
                        )
                        actual = image.pixelColor(80, 20)
                        self.assertEqual(actual.alpha(), expected.alpha())
                        # Rasterization rounds premultiplied RGB channels.
                        for channel, target in zip(
                            actual.getRgb()[:3], expected.getRgb()[:3]
                        ):
                            self.assertLessEqual(abs(channel - target), 1)

    def test_polygon_start_marker_is_hidden_after_completion_unless_selected(
        self,
    ):
        shape = Shape(label="test", shape_type="polygon")
        shape.points = [
            QtCore.QPointF(20, 20),
            QtCore.QPointF(80, 20),
            QtCore.QPointF(80, 80),
            QtCore.QPointF(20, 80),
        ]
        shape.point_size = 12
        shape.line_width = 1
        shape.scale = 1
        shape.fill = False
        shape.vertex_fill_color = QtGui.QColor("green")
        shape.select_line_color = QtGui.QColor("red")
        for closed, selected, marker_visible in (
            (False, False, True),
            (True, False, False),
            (True, True, True),
        ):
            with self.subTest(closed=closed, selected=selected):
                shape._closed = closed
                shape.selected = selected
                image = QtGui.QImage(
                    100, 100, QtGui.QImage.Format.Format_ARGB32
                )
                image.fill(QtCore.Qt.GlobalColor.transparent)
                painter = QtGui.QPainter(image)
                try:
                    shape.paint(painter)
                finally:
                    painter.end()
                # Outside the contour, inside the start marker's radius.
                self.assertEqual(
                    image.pixelColor(17, 20).alpha() > 0, marker_visible
                )
                if selected:
                    self.assertEqual(
                        image.pixelColor(20, 20), QtGui.QColor("green")
                    )

    def test_completed_polygon_path_closes_but_open_strokes_do_not(self):
        for kind, closed, expect_closure in (
            ("polygon", True, True),
            ("polygon", False, False),
            ("linestrip", True, False),
        ):
            with self.subTest(kind=kind, closed=closed):
                shape = Shape(shape_type=kind)
                shape.points = [
                    QtCore.QPointF(20, 20),
                    QtCore.QPointF(80, 20),
                    QtCore.QPointF(80, 80),
                ]
                shape._closed = closed
                path = shape.make_path()
                self.assertEqual(
                    path.currentPosition() == shape.points[0], expect_closure
                )


if __name__ == "__main__":
    unittest.main()
