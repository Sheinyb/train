# Übergabe: RAW KI – Weiterarbeit in einer lokalen Sitzung

## Projekt
Repository `Sheinyb/train`, Branch `claude/sony-alpha-denoise-app-pxkoru` (Version 3.1.0).
Desktop-App für **Windows und macOS** (eine Codebasis, Python 3.12 + PySide6), die Sony-Alpha-RAWs
(Ziel: α6700, `.ARW`) mit lokaler KI entrauscht, automatisch verbessert und exportiert.
Ausführliche Doku: `README.md`.

## Stand – fertig und getestet
- **RAW-Entwicklung** `raw_ki/raw_io.py` (rawpy/LibRaw, linear → sRGB), Metadaten/EXIF `raw_ki/metadata.py`.
- **KI-Modelle** (ONNX, erzeugt mit `python tools/export_models.py` nach `models/`, nicht im Git):
  SCUNet-Entrauschen, Image-Adaptive-3D-LUT (Look), IS-Net (Motivmaske), YuNet (Gesichter).
  GPU: DirectML (Windows) / CoreML (macOS) mit Selbsttest und CPU-Fallback (`raw_ki/models.py`, `raw_ki/denoise.py`).
- **Objektivkorrektur** `raw_ki/lens.py`, `raw_ki/geometry.py`: eingebettete Sony-Korrekturdaten aus der ARW
  (Verzeichnung, CA, Vignettierung; Formeln wie darktable), Fallback lensfun-DB (`raw_ki/data/lensfun`).
- **Pipeline** `raw_ki/pipeline.py`: Entrauschen → Vignette/WB/Belichtung (linear) → Drehen → Geometrie/Zuschnitt
  → KI-Look → Klarheit/Dynamik/Sättigung → Masken (Himmel/Motiv) → Kurve → Export.
- **Masken** `raw_ki/masks.py`, **Auto-Begradigen** `raw_ki/autostraighten.py`, **HDR/Panorama** `raw_ki/merge.py`,
  **Serien** `raw_ki/series.py`, **11 Exportformate + Wasserzeichen** `raw_ki/export_formats.py`.
- **Ein-Klick-Auto-Optimierung** `raw_ki/autoopt.py` (Taste A): Szenenerkennung + begründete, abwählbare Empfehlungen.
- **GUI** `raw_ki/gui/` (Galerie, Editor, Presets, Einstellungen pro Foto als `*.rawki.json`, Undo, SD-Import,
  Ordnerüberwachung, macOS-nativer Stil), **CLI** `raw_ki/cli.py` (`--auto`, `--list-formats`).
- **Build/CI** `.github/workflows/build.yml`: Windows (PyInstaller + Inno-Setup-Installer) und macOS (App + DMG),
  zuletzt grün. Lokal: `build_windows.bat` bzw. `build_macos.sh`.
- **Tests**: `python -m pytest -q` (66 bestanden, 3 übersprungen; GUI-Test mit `QT_QPA_PLATFORM=offscreen`).
  Optional `RAW_KI_TEST_ARW=pfad/zur.ARW` für Tests mit echter Datei.

## Bisherige Kalibrierung der Auto-Optimierung (Ergebnisse, bereits im Code)
- Rauschmessung nur in gleichmäßigen Flächen (`estimate_noise_robust`); Entrauschen bis ISO 200 selten, ab ISO 800 immer.
- Belichtung folgt dem in der ARW eingebetteten Kamera-JPEG (`camera_ev`, Faktor 0,8), nur ab ½ Blende,
  Spitzlichter-Schutz am Vordergrund (Himmel separat über `sky_exposure`).
- Weißabgleich: Graumessung ohne Himmel/Vegetation; automatisch nur bei Kunstlicht (EV100 < 9,5), sonst nur Vorschlag.
- Begradigen: nur automatisch, wenn Waagerechte und Senkrechte übereinstimmen (max. 3°), sonst Vorschlag.
- Szenen über Lichtwert EV100 (Nacht < 5, Innen < 9,5), Himmel muss hell sein und oben anliegen,
  Motivmaske nur kompakt und sicher (`clean_subject`).

## Nächste Aufgabe
Die Auto-Optimierung mit **eigenen α6700-RAWs** im lokalen Ordner `RAW Testbilder` feinjustieren.
Dort liegen Dateien mit dem Zusatz **„enhanced“** = in Lightroom bearbeitete Referenzen.

1. Ordner prüfen: Paare Original ↔ „enhanced“ finden. Klären, ob „enhanced“ DNGs sind (Lightroom-Export /
   „Enhance“) → Pixelvergleich, oder ARW + XMP → Lightroom-Reglerwerte aus der XMP lesen.
2. Für jedes Original `Processor().auto_settings(pfad)` ausführen (`raw_ki/pipeline.py`), Ergebnis rendern
   (z. B. `process_image` mit `max_size=1600`, ohne Entrauschen für Tempo) und mit der Lightroom-Referenz vergleichen:
   Helligkeit der Mitteltöne (EV), Kontrast/Kurve, Schatten/Lichter, Weißabgleich (Farbtemperatur auf grauen
   Flächen), Sättigung/Dynamik, Himmel- und Motivbehandlung, Zuschnitt/Begradigung, Rauschen.
3. Abweichungen je Szene auswerten und die Regeln in `raw_ki/autoopt.py` (`_classify`, `_recommend`),
   ggf. `raw_ki/masks.py` und `raw_ki/autostraighten.py` anpassen. Ziel: mittlere Abweichung zu Lightroom minimieren,
   ohne Fehlalarme. Kontaktbögen/Vorher-Nachher-Bilder zur Sichtprüfung erzeugen.
4. Alle übrigen Ein-Klick-Ergebnisse auf den restlichen Fotos sichten (Szenenerkennung, Himmel-, Motiv-,
   Gesichtserkennung, Belichtung, Rauschen, WB, Objektivkorrektur) und Fehlklassifikationen beheben.
5. Tests ergänzen (`tests/test_autoopt.py`), `python -m pytest -q` grün halten, committen, pushen
   und prüfen, dass der GitHub-Build (Windows + macOS) grün ist.

## Hinweise
- RAWs von Testseiten nicht automatisch laden: photographyblog.com verbietet KI-Agenten per robots.txt,
  dpreview.com blockt per Cloudflare. Frei nutzbar: raw.pixls.us (CC0).
- Eigene Fotos nicht ins Repository committen (Größe, Privatsphäre).
- Commit-Nachrichten auf Deutsch, kurze Zusammenfassung + Stichpunkte.
