"""Smoke test of the GUI (runs headless with QT_QPA_PLATFORM=offscreen)."""
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("RAW_KI_DATA", str(tmp_path / "appdata"))
    from raw_ki.gui import theme
    from raw_ki.gui.mainwindow import MainWindow

    for name in ("warning", "information", "critical", "question"):
        monkeypatch.setattr(QtWidgets.QMessageBox, name, staticmethod(lambda *a, **k: None))
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.apply(app)
    w = MainWindow()
    w.card_timer.stop()
    w.show()
    yield app, w
    w.close()


def pump(app, seconds, cond=lambda: False):
    t = time.time()
    while time.time() - t < seconds:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def test_gui_workflow(window, tmp_path):
    from PIL import Image

    app, w = window
    folder = tmp_path / "fotos"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for i in range(3):
        Image.fromarray((rng.random((90, 120, 3)) * 255).astype(np.uint8)).save(folder / f"bild{i}.png")
    (folder / "kaputt.arw").write_bytes(b"not a raw file")

    w.add_paths([str(folder)])
    assert len(w.library.items) == 4
    assert pump(app, 20, lambda: all(i.thumb is not None or i.error for i in w.library.items))

    # open the first photo in the editor (AI denoise off to keep the test fast)
    w._open_index(w.proxy.index(0, 0), edit=True)
    w.cb_denoise.setChecked(False)
    assert pump(app, 30, lambda: w._last_result is not None)
    w.s_exposure.setValue(0.5, emit=True)
    w.s_exposure.committed.emit()
    assert w.current.state.settings.exposure == pytest.approx(0.5)
    w.do_undo()
    assert w.current.state.settings.exposure == 0.0
    w.do_redo()
    assert w.current.state.settings.exposure == pytest.approx(0.5)
    # history list (newest on top), jump back by clicking, snapshot, split view
    assert w.hist_list.item(0).text().startswith("Belichtung")
    w._hist_clicked(w.hist_list.item(w.hist_list.count() - 1))
    assert w.current.state.settings.exposure == 0.0
    w.do_redo()
    assert w.current.state.settings.exposure == pytest.approx(0.5)
    monkeypatch_snap = QtWidgets.QInputDialog.getText
    QtWidgets.QInputDialog.getText = staticmethod(lambda *a, **k: ("Hell", True))
    try:
        w.create_snapshot()
    finally:
        QtWidgets.QInputDialog.getText = monkeypatch_snap
    assert w.snap_list.count() == 1
    w.s_exposure.setValue(-1.0, emit=True)
    w.s_exposure.committed.emit()
    w._snap_clicked(w.snap_list.item(0))
    assert w.current.state.settings.exposure == pytest.approx(0.5)
    assert w.hist_list.item(0).text() == "Schnappschuss: Hell"
    w.btn_split.setChecked(True)
    assert not w.btn_compare.isChecked()
    w._refresh_views()
    assert w.view._split_img is not None
    w.btn_split.setChecked(False)
    # XMP for Lightroom: save, change, import again
    w.xmp_save()
    assert w.current.path.with_suffix(".xmp").exists()
    w.s_exposure.setValue(1.5, emit=True)
    w.s_exposure.committed.emit()
    w.xmp_load()
    assert w.current.state.settings.exposure == pytest.approx(0.5)
    # new denoise/detail sliders reach the settings
    w.s_sharpen.setValue(0.3, emit=True)
    w.s_grain.setValue(0.2, emit=True)
    assert w.current.state.settings.sharpen == pytest.approx(0.3)
    assert w.current.state.settings.grain == pytest.approx(0.2)

    # one-click auto optimisation, then untick a recommendation
    w.auto_optimize()
    assert pump(app, 120, lambda: getattr(w, "_auto", None) is not None)
    assert w.auto_list.count() >= 2 and "Erkannt" in w.auto_label.text()
    base, analysis = w._auto
    look = next(i for i, r in enumerate(analysis.recommendations) if r.key == "look")
    expected = analysis.recommendations[look].changes["local_contrast"]
    assert w.current.state.settings.local_contrast == pytest.approx(expected)
    from PySide6.QtCore import Qt

    w.auto_list.item(look).setCheckState(Qt.Unchecked)
    assert w.current.state.settings.local_contrast == pytest.approx(base.local_contrast)
    # auto strength: 0 % gives back the settings from before the optimisation
    w.s_auto_amount.setValue(0.0, emit=True)
    assert w.current.state.settings.exposure == pytest.approx(base.exposure)
    w.s_auto_amount.setValue(1.0, emit=True)
    w.do_undo()

    # denoising never starts by itself – only with the button (D)
    assert not w.current.state.settings.denoise
    w.denoise_request()
    assert pump(app, 60, lambda: w.current.state.settings.denoise and w.cb_denoise.isChecked())
    w.cb_denoise.setChecked(False)

    # rating, preset, crop, rotation
    w.rate(4)
    assert w.current.state.rating == 4
    w.apply_preset("Schwarzweiß")
    assert w.current.state.settings.saturation == -1.0
    w._rotate(1)
    w._crop_changed((0.1, 0.1, 0.5, 0.5))
    assert w.current.state.settings.crop == (0.1, 0.1, 0.5, 0.5)
    # curve, masks, auto straighten
    w.curve.set_points([(0, 0), (0.5, 0.65), (1, 1)])
    w.curve.changed.emit(w.curve.points)
    w.curve.committed.emit()
    assert w.current.state.settings.curve == ((0.0, 0.0), (0.5, 0.65), (1.0, 1.0))
    w.s_sky_exp.setValue(-0.5, emit=True)
    w.mask_view.setCurrentIndex(1)
    assert pump(app, 120, lambda: w.engine.small_masks is not None)
    w.mask_view.setCurrentIndex(0)
    w.auto_straighten()
    w.btn_detail.setChecked(True)
    pump(app, 30, lambda: (w._last_result or {}).get("mode") == "detail")
    w.btn_detail.setChecked(False)

    # broken file: shown with an error, no crash
    broken = w.library.find(folder / "kaputt.arw")
    w._set_current(broken)
    assert pump(app, 10, lambda: bool(broken.error))

    # batch export of all photos (broken one is reported, the others exported)
    from raw_ki.settings import ExportOptions

    for it in w.library.items:
        it.state.settings.denoise = False
    w._flush_save()
    w._start_export(list(w.library.items), ExportOptions(out_dir=str(tmp_path / "out"), max_size=100,
                                                         formats=["JPG", "WEBP"], watermark_text="© Test"))
    assert pump(app, 60, lambda: not w.jobs.busy)
    pump(app, 1)
    out = sorted(p.name for p in (tmp_path / "out").glob("*.jpg"))
    assert out == ["bild0_ki.jpg", "bild1_ki.jpg", "bild2_ki.jpg"]
    assert len(list((tmp_path / "out").glob("*.webp"))) == 3

    # series detection, export dialog, light theme
    w.find_series()
    assert pump(app, 30, lambda: not w.jobs.busy)
    from raw_ki.gui import theme
    from raw_ki.gui.dialogs import ExportDialog

    dlg = ExportDialog(w, ExportOptions(), 1, 3)
    dlg._show_info("HEIC")
    assert "Apple" in dlg.info.text()
    theme.apply(app, "light")
    pump(app, 0.2)
    theme.apply(app, "dark")
    assert (folder / "bild0.png.rawki.json").exists()
    w.app_cfg["restore_session"] = False
