import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtGui, QtWidgets

from anylabeling.views.labeling.label_widget import LabelingWidget
from anylabeling.views.labeling.shape import Shape
from anylabeling.views.labeling.widgets.canvas import Canvas
from anylabeling.views.labeling.widgets.label_list_widget import (
    LabelListWidget,
    LabelListWidgetItem,
)


class TestPolygonSplitLabelList(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_split_button_accepts_empty_and_loaded_canvas_states(self):
        canvas = Canvas(parent=None)
        split_action = QtGui.QAction()
        widget = SimpleNamespace(
            canvas=canvas,
            actions=SimpleNamespace(
                edit_brush_mode=QtGui.QAction(),
                split_polygon_mode=split_action,
            ),
            label_list=QtWidgets.QListView(),
        )
        try:
            for pixmap, expected in (
                (None, False),
                (QtGui.QPixmap(), False),
                (QtGui.QPixmap(100, 100), True),
            ):
                with self.subTest(has_image=expected, pixmap=pixmap):
                    canvas.pixmap = pixmap
                    self.assertIs(canvas._has_valid_pixmap(), expected)
                    LabelingWidget.on_brush_mode_changed(widget, False)
                    self.assertEqual(split_action.isEnabled(), expected)
        finally:
            canvas.close()
            widget.label_list.close()

    def test_replace_preserves_order_and_does_not_trigger_reorder_reload(self):
        label_list = LabelListWidget()
        original, neighbour, first, second = [
            Shape(label=label, shape_type="polygon")
            for label in ("original", "neighbour", "original", "original")
        ]
        for shape in (original, neighbour):
            label_list.add_iem(LabelListWidgetItem(shape.label, shape))
        on_reorder = Mock()
        label_list.item_dropped.connect(on_reorder)
        widget = SimpleNamespace(
            label_list=label_list,
            label_order_changed=on_reorder,
            add_label=lambda shape, **kwargs: label_list.add_iem(
                LabelListWidgetItem(shape.label, shape)
            ),
            _refresh_shape_filters=Mock(),
            canvas=SimpleNamespace(is_shape_restorable=True),
            actions=SimpleNamespace(undo=Mock()),
            set_dirty=Mock(),
            status=Mock(),
            tr=lambda text: text,
        )

        LabelingWidget.on_canvas_polygon_split(widget, original, [first, second])

        self.assertEqual(
            [item.shape() for item in label_list], [first, second, neighbour]
        )
        on_reorder.assert_not_called()
        widget.set_dirty.assert_called_once()
        self.assertFalse(widget._no_selection_slot)
        # Normal user reordering remains connected after the replacement.
        label_list.item_dropped.emit()
        on_reorder.assert_called_once()
        label_list.close()
        self.app.processEvents()

    def test_action_can_start_without_selected_object(self):
        order = []
        widget = SimpleNamespace(
            toggle_draw_mode=lambda edit: order.append(("edit", edit)),
            set_text_editing=Mock(),
            canvas=SimpleNamespace(
                set_polygon_split_mode=lambda enabled: order.append(("split", enabled)),
                is_polygon_split_mode=True,
            ),
            status=Mock(),
            tr=lambda text: text,
        )
        LabelingWidget.toggle_polygon_split_mode(widget, True)
        self.assertEqual(order, [("edit", True), ("split", True)])


if __name__ == "__main__":
    unittest.main()
