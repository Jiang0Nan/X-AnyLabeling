import copy
import os
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtGui, QtWidgets

from anylabeling.views.labeling.settings import editors
from anylabeling.views.labeling.settings.controller import SettingsController
from anylabeling.views.labeling.settings.dialog import SettingsDialog
from anylabeling.views.labeling.settings.schema import load_template_config


class TestSettingsColorDialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            []
        )

    def test_mac_native_picker_keeps_settings_open(self):
        for confirm in (True, False):
            with self.subTest(confirm=confirm):
                controller = SettingsController(
                    config=copy.deepcopy(load_template_config()),
                    apply_callback=mock.Mock(),
                    save_callback=mock.Mock(return_value=True),
                    defer_runtime_apply=True,
                )
                settings = SettingsDialog(None, controller)
                settings.show()
                self.app.processEvents()
                settings._render_primary("Shape")
                picker = settings.findChild(editors.HexColorPickerEditor)
                original = picker.get_value()
                changed = []
                closed = []
                observations = []
                picker.value_changed.connect(changed.append)
                settings.finished.connect(closed.append)

                def click_color_button():
                    dialog = picker._color_dialog
                    observations.append(
                        (
                            dialog.parentWidget() is settings,
                            dialog.testOption(
                                QtWidgets.QColorDialog.ColorDialogOption.DontUseNativeDialog
                            ),
                            dialog.windowModality(),
                        )
                    )
                    dialog.setCurrentColor(QtGui.QColor(17, 83, 201, 127))
                    # Native panels do not expose Qt button widgets. Deliver
                    # their completion result without using a nested exec().
                    settings.accept()
                    settings.reject()
                    settings.close()
                    self.assertTrue(settings.isVisible())
                    if confirm:
                        dialog.accept()
                    else:
                        dialog.reject()

                try:
                    with mock.patch.object(editors.sys, "platform", "darwin"):
                        picker._on_pick_color()
                        self.assertIsNotNone(picker._color_dialog)
                        click_color_button()
                    self.app.processEvents()
                    self.assertEqual(
                        observations,
                        [(True, False, QtCore.Qt.WindowModality.WindowModal)],
                    )
                    self.assertTrue(settings.isVisible())
                    self.assertEqual(settings._active_primary, "Shape")
                    self.assertEqual(closed, [])
                    self.assertIsNone(picker._color_dialog)
                    self.assertFalse(
                        settings.property("settingsColorPickerActive")
                    )
                    if confirm:
                        self.assertEqual(len(changed), 1)
                        self.assertNotEqual(picker.get_value(), original)
                    else:
                        self.assertEqual(changed, [])
                        self.assertEqual(picker.get_value(), original)
                    settings.reject()
                    self.assertFalse(settings.isVisible())
                finally:
                    settings.close()
                    self.app.processEvents()

    def test_windows_uses_existing_native_picker(self):
        with mock.patch.object(editors.sys, "platform", "win32"):
            with mock.patch.object(
                QtWidgets.QColorDialog,
                "getColor",
                return_value=QtGui.QColor("red"),
            ) as get_color:
                color = editors._pick_native_color(show_alpha=True)
        self.assertEqual(color, QtGui.QColor("red"))
        self.assertEqual(get_color.call_count, 1)
        options = get_color.call_args.args[3]
        self.assertTrue(
            options & QtWidgets.QColorDialog.ColorDialogOption.ShowAlphaChannel
        )
        self.assertFalse(
            options
            & QtWidgets.QColorDialog.ColorDialogOption.DontUseNativeDialog
        )


if __name__ == "__main__":
    unittest.main()
