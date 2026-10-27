import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtCore

    from anylabeling.views.labeling.label_widget import LabelingWidget
    from anylabeling.views.labeling.shape import Shape

    PYQT_AVAILABLE = True
except Exception:
    PYQT_AVAILABLE = False


@unittest.skipUnless(PYQT_AVAILABLE, "PyQt6 is required")
class TestLabelWidgetUnion(unittest.TestCase):
    @staticmethod
    def make_shape(shape_type, points):
        shape = Shape(label="test", shape_type=shape_type)
        shape.points = [QtCore.QPointF(x, y) for x, y in points]
        return shape

    def make_widget(self, shapes):
        canvas = SimpleNamespace(
            selected_shapes=shapes,
            current=None,
            create_mode="polygon",
            _brush_drawing=False,
            drawing=Mock(return_value=False),
            delete_selected=Mock(return_value=shapes),
        )
        return SimpleNamespace(
            canvas=canvas,
            add_label=Mock(),
            remove_labels=Mock(),
            set_dirty=Mock(),
            no_shape=Mock(return_value=False),
            _sync_brush_polygon_action_state=Mock(),
            _restore_brush_polygon_drawing_state=Mock(),
        )

    def test_union_of_polygons_keeps_existing_operation(self):
        shapes = [
            self.make_shape("polygon", [(10, 10), (30, 10), (30, 30)]),
            self.make_shape(
                "polygon", [(20, 20), (40, 20), (40, 40), (20, 40)]
            ),
        ]
        widget = self.make_widget(shapes)

        LabelingWidget.union_selection(widget)

        widget.add_label.assert_called_once()
        widget.remove_labels.assert_called_once_with(shapes)

    def test_union_of_rectangles_keeps_existing_operation(self):
        shapes = [
            self.make_shape(
                "rectangle", [(10, 10), (30, 10), (30, 30), (10, 30)]
            ),
            self.make_shape(
                "rectangle", [(20, 20), (40, 20), (40, 40), (20, 40)]
            ),
        ]
        widget = self.make_widget(shapes)

        LabelingWidget.union_selection(widget)

        widget.add_label.assert_called_once()
        widget.remove_labels.assert_called_once_with(shapes)

    def test_union_ignores_empty_selection(self):
        widget = self.make_widget([])

        LabelingWidget.union_selection(widget)

        widget.add_label.assert_not_called()

    def test_union_ignores_incomplete_shape(self):
        shapes = [
            self.make_shape("polygon", [(10, 10), (30, 10)]),
            self.make_shape("polygon", [(20, 20), (40, 20), (40, 40)]),
        ]
        widget = self.make_widget(shapes)

        LabelingWidget.union_selection(widget)

        widget.add_label.assert_not_called()
