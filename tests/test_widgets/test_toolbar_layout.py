import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6 import QtCore, QtGui, QtWidgets

    import anylabeling.resources.resources  # noqa: F401
    from anylabeling.views.labeling.utils.qt import new_icon
    from anylabeling.views.labeling.utils.theme import init_theme
    from anylabeling.views.labeling.widgets.toolbar import ToolBar

    PYQT_AVAILABLE = True
except Exception:
    PYQT_AVAILABLE = False


@unittest.skipUnless(PYQT_AVAILABLE, "PyQt6 is required for toolbar tests")
class TestToolBarLayout(unittest.TestCase):

    def setUp(self):
        self.app = QtWidgets.QApplication.instance()
        if self.app is None:
            self.app = QtWidgets.QApplication([])
        self._widgets = []

    def tearDown(self):
        for widget in self._widgets:
            widget.close()
        init_theme("light")
        self.app.processEvents()

    def test_hover_hint_follows_action_updates(self):
        from anylabeling.views.labeling.settings.runtime_applier import (
            SettingsRuntimeApplier,
        )

        toolbar = ToolBar("Tools")
        self._widgets.append(toolbar)
        action = QtGui.QAction("Undo last point", toolbar)
        action.setToolTip("Undo last drawn point")
        toolbar.addAction(action)
        applier = SettingsRuntimeApplier(toolbar)
        applier._set_action_shortcut(action, "MouseRight")
        button = toolbar.widgetForAction(action)
        self.assertEqual(button.toolButtonStyle(), QtCore.Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.assertIn("Undo last drawn point", button.toolTip())
        self.assertIn("鼠标右键", button.toolTip())
        self.assertNotIn("鼠标右键", button.text())
        applier._set_action_shortcut(action, "Ctrl+Z")
        self.assertIn("Ctrl+Z", button.toolTip())
        self.assertNotIn("鼠标右键", button.toolTip())
        applier._set_action_shortcut(action, "MouseRight")
        applier._set_action_shortcut(action, None)
        self.assertIn("未设置", button.toolTip())

    def test_first_tool_button_stays_inside_vertical_toolbar(self):
        init_theme("dark")
        toolbar = ToolBar("Tools")
        self._widgets.append(toolbar)
        toolbar.setOrientation(QtCore.Qt.Orientation.Vertical)
        toolbar.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonIconOnly
        )
        toolbar.setIconSize(QtCore.QSize(24, 24))
        toolbar.setMaximumWidth(40)

        action = QtGui.QAction("Open Dir", toolbar)
        action.setIcon(new_icon("open"))
        toolbar.addAction(action)

        toolbar.resize(40, 80)
        toolbar.show()
        self.app.processEvents()

        button = toolbar.widgetForAction(action)
        self.assertIsNotNone(button)
        self.assertGreaterEqual(
            button.height(), toolbar.iconSize().height() + 4
        )
        self.assertGreater(button.geometry().top(), 0)
        self.assertGreaterEqual(button.geometry().left(), 0)
        self.assertLessEqual(button.geometry().right(), toolbar.width())
