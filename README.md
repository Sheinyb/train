# RAW KI – Sony-Alpha-RAWs mit lokaler KI entrauschen und verbessern

Windows-Programm für RAW-Fotos (z. B. **Sony α6700, `.ARW`**):

1. **RAW entwickeln**: LibRaw/rawpy, Weißabgleich aus der Kamera, AHD-Demosaicing, 16 Bit.
2. **KI-Entrauschen**: [SCUNet](https://github.com/cszn/SCUNet), ein neuronales Netz, das auf *echtes* Kamerarauschen trainiert ist. Es entfernt Luminanz- und Farbrauschen und erhält dabei die Details.
3. **KI-Farben & Kontrast**: [Image-Adaptive 3D-LUT](https://github.com/HuiZeng/Image-Adaptive-3DLUT). Ein kleines Netz analysiert jedes Foto und erzeugt dafür eine eigene Farb- und Tonwert-Tabelle. Trainiert wurde es auf den Bearbeitungen eines Profi-Retuscheurs (MIT-Adobe FiveK).
4. **Feinabstimmung** nach Geschmack: Belichtung, lokaler Kontrast (Klarheit), Dynamik.
5. **JPG-Export** mit sRGB-Profil und EXIF-Daten der Kamera (Datum, Objektiv, ISO …).

**Alles läuft lokal** auf dem PC, es wird kein Foto hochgeladen. Wenn vorhanden, nutzt das Programm die Grafikkarte über DirectML (NVIDIA, AMD, Intel).

## Installation (fertige .exe)

1. Auf GitHub unter **Actions → Windows-Build** den neuesten erfolgreichen Lauf öffnen und unten das Artefakt **RawKI-windows** herunterladen.
   Bei einem Release (Tag `v…`) liegt dort auch `RawKI-windows.zip`.
2. ZIP entpacken, z. B. nach `C:\Programme\RawKI`.
3. **`RawKI.exe`** starten. Windows SmartScreen meldet eventuell „Unbekannter Herausgeber“: *Weitere Informationen → Trotzdem ausführen*.

## Bedienung

| | |
|---|---|
| **Fotos hinzufügen** | *Fotos …*, *Ordner …* oder Dateien bzw. Ordner per Drag & Drop ins Fenster ziehen |
| **Vorschau** | Foto in der Liste anklicken. Die KI-Entrauschung der Vorschau läuft im Hintergrund. |
| **Rauschen beurteilen** | Ins Bild klicken: Die **100 %-Ansicht** zeigt diese Stelle in voller Auflösung. |
| **Vergleich** | *Vorher* gedrückt halten oder *Vorher/Nachher nebeneinander* einschalten |
| **Export** | *Ausgewählte exportieren* oder *Alle exportieren*. Ohne Zielordner landen die JPGs im Unterordner `KI_JPG` neben den RAWs. |

Alle Regler gelten für den gesamten Export, und die Einstellungen bleiben gespeichert.

### Geschwindigkeit

Eine α6700-Aufnahme hat 26 Megapixel. Die KI-Entrauschung ist rechenintensiv:

* **mit Grafikkarte (DirectML)**: je nach GPU etwa 10–60 s pro Foto
* **nur CPU**: mehrere Minuten pro Foto

Tipp: Unter *Größe* z. B. **4000 px** oder **3000 px** wählen. Das Bild wird dann *vor* dem Entrauschen verkleinert, was 2–4× schneller ist und für Bildschirm, Web und Abzüge bis 30×45 cm reicht.

### Stapelverarbeitung per Kommandozeile

```bat
RawKI-cli.exe D:\Fotos\2024-Urlaub -o D:\Fotos\JPG --max-size 4000
RawKI-cli.exe --help
```

## Selbst bauen

Voraussetzung: Python 3.11 oder 3.12 von python.org.

```bat
build_windows.bat
```

Das Skript lädt die vortrainierten KI-Gewichte, konvertiert sie nach ONNX (`tools/export_models.py`), installiert alles in `.venv` und baut `dist\RawKI\RawKI.exe`. `start_windows.bat` startet das Programm danach direkt aus dem Quellcode.

Unter Linux/macOS (CPU):

```bash
pip install torch einops onnx && python tools/export_models.py
pip install -r requirements.txt
python run_raw_ki.py
```

## Aufbau

```
raw_ki/raw_io.py     RAW lesen (rawpy), JPG schreiben (Pillow, sRGB-ICC, EXIF)
raw_ki/denoise.py    KI-Entrauschen in überlappenden Kacheln (ONNX Runtime)
raw_ki/enhance.py    KI-3D-LUT, Belichtung, lokaler Kontrast, Dynamik
raw_ki/pipeline.py   Gesamter Ablauf und Einstellungen
raw_ki/gui.py        Programmfenster (PySide6/Qt)
raw_ki/cli.py        Kommandozeile
tools/               Modell-Export nach ONNX (nur zum Bauen)
```

## Lizenzen der KI-Modelle

* SCUNet: © Kai Zhang et al., Apache License 2.0
* Image-Adaptive-3DLUT: © Hui Zeng et al., Apache License 2.0

Die Netzarchitekturen in `tools/arch/` sind angepasste Fassungen aus diesen Projekten.
