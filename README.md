# RAW KI – Sony- und Canon-RAWs mit lokaler KI entrauschen und verbessern

Programm für **Windows und macOS** für RAW-Fotos, z. B. von der **Sony α6700** (`.ARW`) und der **Canon EOS R8** (`.CR3`, ebenso andere Canon-Kameras mit CR3/CR2). Alles läuft lokal auf dem Rechner, es wird kein Foto hochgeladen. Die KI nutzt die Grafikkarte: unter Windows über DirectML (NVIDIA, AMD, Intel), auf dem Mac über CoreML (GPU und Neural Engine).

Auf dem Mac sieht RAW KI wie ein natives Programm aus: macOS-Bedienelemente, automatisch Hell/Dunkel und System-Akzentfarbe, Menüleiste oben, ⌘-Kurzbefehle, „Öffnen mit …“ im Finder. Unter Windows gibt es ein eigenes dunkles oder helles Design.

## Funktionen

**✨ Auto-Optimierung mit einem Klick** (Taste **A**)

RAW KI erkennt, was auf dem Foto zu sehen ist, und wendet die passenden Korrekturen an. Jede Empfehlung wird begründet und lässt sich einzeln abwählen.

- **Erkannte Szenen**: Landschaft/Stadtansicht, Natur, Architektur, Porträt, Menschen, Nahaufnahme/Freisteller, Gegenlicht, hoher Kontrast, Sonnenuntergang, Nacht/wenig Licht, Innenraum/Kunstlicht, hell/Schnee, flau/dunstig.
- **Grundlage der Erkennung**:
  - Kameradaten: ISO, Belichtungszeit, Blende, Lichtwert
  - Bildstatistik: Helligkeit, Kontrastumfang, Rauschen in gleichmäßigen Flächen, Farbstich
  - KI-Gesichtserkennung (YuNet) und KI-Motiverkennung (IS-Net)
  - Himmelserkennung und Linienanalyse
- **Empfohlene Korrekturen**: Belichtung (am Vordergrund gemessen), Weißabgleich, Look und Klarheit je nach Szene, Auto-Tonwerte (an Lightroom-Auto angelehnt, aber mit festem Schwarzpunkt und mehr Kontrast – ohne Grauschleier), Himmel abdunkeln oder kräftigen, Motiv bzw. Gesicht aufhellen oder betonen, Begradigen und Objektivkorrektur.
- **Abgestimmt auf eigene Lightroom-Bearbeitungen**: Grundlage sind 120 α6700-Fotos mit Lightroom-XMP. Der KI-Look ist jetzt zurückhaltender (Sony 0,3, Canon 0,5 statt 0,6). Die Abweichung zu diesen Bearbeitungen sinkt von ΔE 8,2 auf 6,4, zu den 33 Lightroom-Auto-Paaren von 7,3 auf 5,9. Mit `tools/compare_lightroom_xmp.py <Ordner>` lässt sich das für eigene Ordner nachmessen.
- **Stärke-Regler (0–100 %)**: Wie stark die Auto-Optimierung eingreift. Jede Korrektur und die Tonkurve werden anteilig angewendet, auch nachträglich. Der Wert gilt auch für die Stapelverarbeitung (`RawKI-cli --auto --auto-staerke 60`).
- **Auch für viele Fotos**: Im Rechtsklick-Menü der Galerie, als Option „Neue Fotos automatisch optimieren“ oder per `RawKI-cli --auto`.
- **Abgestimmt auf echte Fotos**: Die Regeln sind an knapp 300 Beispiel-RAWs aus 25 Sony-Kameras abgestimmt, darunter die frei lizenzierten Beispieldateien von raw.pixls.us (CC0). Ergebnisse daraus:
  - **Belichtung** richtet sich nach dem in der RAW-Datei eingebetteten Kamera-JPEG. Bei der α6700 trifft es die neutrale Lightroom-Entwicklung auf ±0,1 Blenden genau.
  - **Auto-Tonwerte**: Lightroom-Auto ist pro Foto praktisch eine einzige Tonkurve. RAW KI sagt diese Kurve aus dem Histogramm voraus (abgeglichen mit 33 Lightroom-Auto-Bearbeitungen von α6700-Fotos): Tiefen aufhellen, Lichter schützen, Mitteltöne halten. Abweichung zu Lightroom-Auto ΔE 6,0 statt 9,7 vorher (direkt aus der ARW: 6,8 statt 7,2).
  - **Entrauschen** startet nie von selbst: Die Auto-Optimierung schlägt es nur vor (bis ISO 200 bei 7 % der Fotos, ab ISO 800 immer). Ausgelöst wird es mit dem Knopf **KI-Entrauschen** (Taste D) – für das offene Foto oder alle markierten; die Stärke richtet sich nach dem gemessenen Rauschen.
  - **Canon**: eigenes Kameraprofil, abgestimmt an 31 RAWs der EOS R8 (dpreview-Galerie): Belichtungsbezug am objektivkorrigierten Bild (RF-Objektive werden in der Kamera korrigiert), Vollformat rauscht eine Blende weniger. Die Sony-Abstimmung bleibt davon unberührt.
  - **Weißabgleich**: Der Kamera-Weißabgleich ist im Tageslicht zuverlässig. Automatisch korrigiert wird nur bei Kunstlicht, sonst gibt es höchstens einen Vorschlag.
  - **Begradigen** wird nur automatisch angewendet, wenn Waagerechte und Senkrechte übereinstimmen. Schräge Fassaden lösen keine Korrektur aus.

**Bildbearbeitung**
- **KI-Entrauschen** mit [SCUNet](https://github.com/cszn/SCUNet), einem Netz, das auf echtes Kamerarauschen trainiert ist (Bereich *Details*):
  - **Luminanz** und **Farbe** getrennt: Helligkeitsrauschen (Körnigkeit) und Farbrauschen (bunte Flecken) lassen sich unabhängig einstellen.
  - **Details**: Holt feine Strukturen wie Haare, Laub und Stoff zurück; flache Flächen wie Himmel bleiben glatt. Gemessen mit künstlichem Sensorrauschen auf einer ISO-100-Aufnahme: +0,3 dB bei ISO-1600-Rauschen (Standard 20 %). Bei starkem Rauschen (ab etwa ISO 3200) wird die Wirkung automatisch zurückgenommen, sonst käme Rauschen zurück. Das ergab der Vergleich mit Lightroom-Entrauschen an sieben eigenen Fotos.
  - **Vorschlag**: Wenn sich Entrauschen lohnt, schlägt die Analyse 85–100 % vor. Mit weniger blieb in glatten Flächen wie Haut und Wänden sichtbar Rauschen, das Lightroom entfernt.
  - **Himmel/Motiv** (maskenbasiert): Himmel und Hintergrund werden stärker entrauscht, das Motiv schonender.
  - **RAW-Vorentrauschen** direkt auf den Sensordaten vor dem Demosaicing (Varianzstabilisierung + Wavelets, Rauschmodell aus dem Foto selbst). Ohne KI-Modell bringt es gemessen rund +1 dB und wird dann automatisch leicht zugeschaltet. Vor dem KI-Entrauschen kostete es 0,3–2 dB, deshalb ist es dort ein optionaler Regler.
  - **Schnelle Vorschau**: Die Gesamtansicht zeigt das Entrauschen als Näherung in unter einer Sekunde. Die KI rechnet nur den sichtbaren Ausschnitt der 100 %-Ansicht, das ganze Foto erst beim Export.
- **Schärfen** (kantenbetont, schärft kein Rauschen in glatten Flächen) und **Filmkorn**.
- **KI-Farben & Kontrast** mit [Image-Adaptive 3D-LUT](https://github.com/HuiZeng/Image-Adaptive-3DLUT). Die KI berechnet für jedes Foto einen eigenen Look nach dem Vorbild eines Profi-Retuscheurs.
- **Automatische Objektivkorrektur** für Verzeichnung, Farbsäume (CA) und Vignettierung:
  1. Sony-Kameras speichern die Korrekturdaten des angesetzten Objektivs in jeder ARW-Datei. RAW KI liest sie aus und funktioniert damit für alle Sony-E-Objektive und praktisch alle Autofokus-Objektive anderer Hersteller (Sigma, Tamron, Samyang, Viltrox, Zeiss …).
  2. Fehlen diese Daten (z. B. bei Canon), sucht RAW KI das Objektiv in der lensfun-Datenbank (rund 450 Objektive): Canon RF/RF-S, EF/EF-S (auch am Adapter EF-EOS R) und EF-M, Sigma für Canon EF/RF (Art, Contemporary, Sports; spiegellose DG DN/DC DN mit den gleichen Optiken wie an L-/E-Mount), dazu Sony E. Gesucht wird nur unter Objektiven, die an die Kamera passen; Versionen mit anderer Optik (z. B. Sigma DG DN statt DG HSM, EF vs. RF, II/III, STM) werden nicht verwechselt.
- **Weißabgleich** über Temperatur und Tönung oder per **Pipette**, dazu **Belichtung**, **Klarheit**, **Dynamik** und **Sättigung** (bis Schwarzweiß).
- **Drehen** in 90°-Schritten, **Begradigen** (auch **automatisch** anhand von Horizont und Kanten) und **Zuschneiden** mit Seitenverhältnissen und Drittel-Raster.
- **Gradationskurve** mit frei setzbaren Punkten über dem Histogramm.
- **KI-Masken für gezielte Anpassungen**:
  - **Motiv**: Das Netz IS-Net erkennt das Hauptobjekt bzw. die Person, die sich dann gezielt aufhellen, schärfen oder in der Sättigung ändern lässt.
  - **Himmel**: Eine Bildanalyse erkennt den Himmel. Er lässt sich abdunkeln, kräftigen oder wärmer/kühler machen.
    - Die Helligkeit der Szene aus den Aufnahmedaten verhindert, dass Wände in Innenräumen als Himmel gelten. Graublaue Türen und Wände werden ebenfalls abgelehnt.
    - Angestrahlte Wolken bei Sonnenuntergang werden mit erfasst.
    - Geprüft an 138 Fotos (α6700, EOS R8): 18 falsche „Himmel“ fallen weg, echte Himmel werden vollständiger erkannt.
  - Die Maske kann zur Kontrolle farbig angezeigt werden.
- **HDR** aus Belichtungsreihen: Ausrichten mit Subpixel-Genauigkeit und Exposure Fusion.
- **Panorama** aus überlappenden Fotos, mit automatischem Beschnitt der Ränder.

**Komfort**
- **Galerie** mit Miniaturen, **Sternen** (1–5), **Ablehnen** (X), Filtern, Suche und Sortierung.
- **Serien erkennen**: Ähnliche Fotos (Serienbilder) werden gruppiert und das schärfste markiert. Auf Wunsch lassen sich die übrigen mit einem Klick ablehnen, und ein Filter zeigt nur das beste Foto je Serie.
- **Einstellungen pro Foto**: Sie werden automatisch neben dem RAW als `*.rawki.json` gespeichert. Auf schreibgeschützten Karten landen sie im App-Datenordner.
- **Verlauf und Schnappschüsse** im linken Bedienfeld (wie in Lightroom, **F7**):
  - Jeder Bearbeitungsschritt erscheint mit Namen im Verlauf, z. B. „Belichtung: +0.50 EV“. Ein Klick springt zu diesem Stand.
  - Schnappschüsse sind benannte Zwischenstände (**Strg+N**).
  - Verlauf und Schnappschüsse werden mit dem Foto gespeichert.
- **Vorher/Nachher** gedrückt halten (**B**), nebeneinander oder **geteilt** mit verschiebbarer Trennlinie (**Y**).
- **Rückgängig/Wiederholen** in beliebig vielen Schritten.
- **Austausch mit Lightroom über XMP**:
  - **Speichern**: *Datei → Einstellungen als XMP speichern* oder als Option beim Export. Lightroom bzw. Camera Raw übernimmt Belichtung, Gradationskurve, Klarheit, Dynamik, Sättigung, Freistellen/Begradigen, Objektivprofil, Rauschreduzierung, Schärfen, Korn und Sterne. In Lightroom dazu *Metadaten → Metadaten aus Datei lesen* wählen.
  - **Importieren**: *Datei → XMP aus Lightroom importieren* liest dieselben Werte, auch Lightroom-XMPs ab Version 15 mit KI-Entrauschen.
    - Kontrast, Lichter, Tiefen, Weiß und Schwarz werden in eine Gradationskurve umgerechnet. Die Umrechnung ist an 33 echten Lightroom-Exporten angepasst: Die Farbabweichung zum Lightroom-Ergebnis sinkt von ΔE 6,3 auf 4,3 (4,6 bei Kreuzvalidierung).
    - Lightroom-„Entrauschen“ (KI) schaltet das KI-Entrauschen mit 100 % ein. Gemessen an Lightroom-Ergebnissen deiner Fotos entspricht das am ehesten Lightrooms Stärke.
    - Der KI-Look wird beim Import ausgeschaltet, damit die Töne nicht doppelt bearbeitet werden.
  - Nicht übertragen werden der Weißabgleich in Kelvin (RAW KI arbeitet relativ zum Kamera-Weißabgleich), lokale Korrekturen, HSL und Farbprofile.
  - Eine vorhandene Lightroom-XMP wird ergänzt statt ersetzt, und das Original bleibt als `.xmp.bak` erhalten. Alle RAW-KI-Werte stehen zusätzlich exakt in der XMP.
- **Presets**: Natürlich, Kräftig, High-ISO/Nacht, Landschaft, Porträt, Schwarzweiß und eigene. Ein Preset lässt sich als Standard für neue Fotos festlegen.
- **Stapelverarbeitung**: Einstellungen kopieren und einfügen (wahlweise nur Entrauschen, Look, Weißabgleich, Objektiv oder Zuschnitt), auf mehrere markierte Fotos übertragen und Presets auf eine Auswahl anwenden.
- **Export in 11 Formaten**, auch mehrere gleichzeitig (siehe Tabelle unten). Dazu kommen ein Text-**Wasserzeichen**, eine optionale Web-Kopie, ein Dateinamen-Schema (`{date}_{name}` …) und ein Filter nach Bewertung. Der Export läuft im Hintergrund weiter, während du bearbeitest.
- **SD-Karten-Import**: Eingesteckte Karten werden erkannt, neue Fotos in Datumsordner kopiert und Duplikate übersprungen.
- **Ordner überwachen**: Neue Dateien erscheinen automatisch in der Galerie. Dazu gibt es *Zuletzt geöffnet* und eine Wiederherstellung der letzten Sitzung.
- **Windows-Integration**: Installer mit Startmenü- und Desktop-Symbol, Explorer-Rechtsklick *„In RAW KI öffnen“* und *„Mit RAW KI als JPG exportieren“*.

## Exportformate

| Format | Farbtiefe | Qualität und Einsatz |
|---|---|---|
| **JPEG** | 8 Bit | Läuft überall. Bei Qualität 90–95 praktisch verlustfrei für das Auge (ca. 5–12 MB bei 26 MP). |
| **HEIC/HEIF** | 10 Bit | Apple-Standard. Etwa halb so groß wie JPEG, feinere Verläufe. Windows braucht die HEIF-Erweiterung. |
| **AVIF** | 8 Bit | Sehr klein, ideal fürs Web. In älteren Programmen nicht lesbar. |
| **JPEG XL** | 8 Bit | Moderner JPEG-Nachfolger, bei Qualität 100 verlustfrei. Läuft auf macOS/iOS, in Photoshop und Lightroom. |
| **WebP** | 8 Bit | Web-Format, bei Qualität 100 verlustfrei. |
| **PNG** | 8 / 16 Bit | Verlustfrei, groß. 16 Bit eignet sich als Austauschformat. |
| **TIFF** | 8 / 16 Bit | Verlustfrei. **16 Bit ist die beste Wahl zum Weiterbearbeiten**, 8 Bit für den Druck. |
| **TIFF 32 Bit Gleitkomma** | 32 Bit | Lineares Licht für HDR-Programme und Compositing, sehr groß. |
| **JPEG 2000** | 8 Bit | Archivformat, kaum noch verbreitet. |

Im Export-Fenster steht zu jedem Format ein Infotext, und der Qualitätsregler zeigt an, was die gewählte Stufe bedeutet. Mit `RawKI-cli --list-formats` erscheint dieselbe Übersicht in der Kommandozeile.

OpenEXR fehlt, weil die verwendete OpenCV-Version es nicht schreiben kann; *TIFF 32 Bit Gleitkomma* übernimmt diese Rolle. DNG wird nicht erzeugt, weil RAW KI fertig entwickelte Bilder ausgibt.

## Installation

Unter **Actions → Build** auf GitHub den neuesten erfolgreichen Lauf öffnen. Unten gibt es die Downloads. Bei einem Release (Tag `v…`) liegen sie unter *Releases*.

**Windows**
- **RawKI-Windows-Setup**: Installer, empfohlen. SmartScreen meldet eventuell „Unbekannter Herausgeber“: *Weitere Informationen → Trotzdem ausführen*.
- **RawKI-Windows-portable**: Ordner zum Entpacken, ohne Installation.

**macOS** (ab macOS 12, Apple Silicon M1–M4)
- **RawKI-macOS**: DMG öffnen und *RAW KI* in *Programme* ziehen.
- Beim ersten Start meldet macOS, dass die App nicht von einem verifizierten Entwickler stammt, weil sie keine Apple-Signatur hat. Abhilfe:
  - **Rechtsklick → Öffnen → Öffnen**, oder
  - *Systemeinstellungen → Datenschutz & Sicherheit → Trotzdem öffnen*, oder
  - im Terminal: `xattr -dr com.apple.quarantine "/Applications/RAW KI.app"`.
- Für Intel-Macs gibt es keinen fertigen Build. Dort läuft das Programm aus dem Quellcode (siehe unten).

## Bedienung

| Taste | Funktion |
|---|---|
| **G / E** | Galerie / Bearbeiten |
| **← →** | Vorheriges / nächstes Foto |
| **A** | Automatisch optimieren |
| **D** | KI-Entrauschen (Foto bzw. alle markierten) |
| **1–5, 0, X** | Sterne, Bewertung entfernen, Ablehnen |
| **Z** | 100 %-Ansicht (vorher ins Bild klicken, um die Stelle zu wählen) |
| **B** (halten) | Vorher-Ansicht |
| **Y** | Vorher/Nachher geteilt |
| **F7** | Verlauf & Schnappschüsse ein/aus |
| **Strg+N** | Schnappschuss erstellen |
| **Strg+Umschalt+X / L** | XMP für Lightroom speichern / importieren |
| **C / W** | Zuschneiden / Pipette |
| **Strg+Umschalt+A** | Automatisch begradigen |
| **Strg+Umschalt+H / P / S** | HDR / Panorama / Serien erkennen |
| **Strg+Z / Strg+Y** | Rückgängig / Wiederholen |
| **Strg+Umschalt+C / V** | Einstellungen kopieren / einfügen |
| **Strg+E / Strg+I** | Exportieren / Speicherkarte importieren |

Auf dem Mac steht ⌘ statt Strg. Ein Doppelklick auf einen Regler setzt ihn zurück. Ein Rechtsklick in der Galerie öffnet das Menü für Stapelfunktionen.

### Geschwindigkeit

In der Gesamtansicht wird das Entrauschen nur angenähert, damit sie sofort reagiert. Die KI rechnet in der 100 %-Ansicht nur den sichtbaren Ausschnitt.

Eine α6700-Aufnahme hat 26 Megapixel. Das KI-Entrauschen beim Export dauert mit Grafikkarte je nach GPU etwa 10–60 s pro Foto, nur mit der CPU mehrere Minuten. Wählst du beim Export eine kleinere Größe (z. B. 4000 px), wird *vor* dem Entrauschen verkleinert. Das ist 2–4× schneller. Bei Fotos mit niedrigem ISO lohnt es sich auch, das Entrauschen abzuschalten.

### Kommandozeile

```bat
RawKI-cli.exe D:\Fotos\Urlaub -o D:\Fotos\JPG --max-size 4000 -p "Landschaft"
RawKI-cli.exe D:\Fotos -r --min-rating 3 -f JPG,HEIC,TIFF16 --name "{date}_{name}" --watermark "© Max"
RawKI-cli.exe D:\Fotos\Neu --auto -o D:\Fotos\JPG      (Szene erkennen und automatisch optimieren)
RawKI-cli.exe D:\Fotos\Neu --auto --auto-staerke 60 --denoise --details 30 --korn 10 --xmp
RawKI-cli.exe --list-formats
RawKI-cli.exe --help
```

Fotos, die in der App bearbeitet wurden, werden mit ihren eigenen Einstellungen exportiert. Auf dem Mac liegt das Programm unter `"/Applications/RAW KI.app/Contents/MacOS/RawKI-cli"`.

## Selbst bauen

Voraussetzung ist Python 3.11 oder 3.12.

- **Windows**: `build_windows.bat` ausführen. Das Skript lädt die KI-Gewichte, konvertiert sie nach ONNX und baut `dist\RawKI\RawKI.exe`. Den Installer erzeugt `iscc installer\rawki.iss` (Inno Setup 6).
- **macOS**: `./build_macos.sh` ausführen. Das ergibt `dist/RAW KI.app` und ein DMG; das funktioniert auch auf Intel-Macs.

Direkt aus dem Quellcode (z. B. Linux):

```bash
pip install torch einops onnx && python tools/export_models.py
pip install -r requirements.txt && python run_raw_ki.py
```

Tests: `python -m pytest`. Mit `RAW_KI_TEST_ARW=pfad/zu/foto.ARW` läuft zusätzlich ein Test mit einer echten RAW-Datei.

## Aufbau

```
raw_ki/raw_io.py       RAW lesen (rawpy/LibRaw), Miniaturen, JPG/TIFF schreiben (atomar)
raw_ki/metadata.py     EXIF (auch Canon CR3) + eingebettete Sony-Objektivkorrektur lesen
raw_ki/lens.py         Objektivprofile (Sony eingebettet, lensfun inkl. Canon/Sigma), Bajonett-Zuordnung
raw_ki/masks.py        KI-Motivmaske (IS-Net), Himmelsmaske, lokale Anpassungen
raw_ki/autostraighten.py  Horizont-/Kantenerkennung
raw_ki/merge.py        HDR (Exposure Fusion) und Panorama
raw_ki/series.py       Serienerkennung und Schärfebewertung
raw_ki/autoopt.py      Szenenerkennung und Ein-Klick-Optimierung
raw_ki/export_formats.py  Exportformate mit Qualitätsinfos, Wasserzeichen
raw_ki/geometry.py     Verzeichnung, CA, Begradigen, Zuschnitt in einem Schritt
raw_ki/denoise.py      KI-Entrauschen in Kacheln (ONNX Runtime, GPU mit CPU-Fallback), Luminanz/Farbe,
                       Details, Maskengewichtung, Schärfen, Korn, schnelle Vorschau-Näherung
raw_ki/rawdenoise.py   Vorentrauschen der Bayer-Sensordaten vor dem Demosaicing
raw_ki/history.py      Verlauf und Schnappschüsse
raw_ki/xmp.py          XMP-Austausch mit Lightroom/Camera Raw (inkl. Umrechnungsmodell der Tonregler)
tools/compare_lightroom_xmp.py  Auto-Optimierung gegen eigene Lightroom-XMPs vergleichen
raw_ki/enhance.py      KI-3D-LUT, Klarheit, Dynamik
raw_ki/pipeline.py     Gesamter Ablauf und Export
raw_ki/settings.py     Einstellungen pro Foto, Presets, Sidecar-Dateien
raw_ki/importer.py     Speicherkarten-Import
raw_ki/gui/            Oberfläche (PySide6, an Lightroom Classic angelehnt): Galerie, Bearbeiten, Dialoge
installer/rawki.iss    Windows-Installer
```

Protokoll und Programmdaten liegen unter `%LOCALAPPDATA%\RawKI` bzw. auf dem Mac unter `~/Library/Application Support/RawKI` (*Hilfe → Protokolldatei öffnen*).

Windows und macOS teilen sich denselben Code. Plattformspezifisch sind nur wenige Stellen: Design, Kontextmenü bzw. Finder-Integration, Installer bzw. DMG und der GPU-Zugang (DirectML bzw. CoreML).

## Lizenzen

- SCUNet: © Kai Zhang et al., Apache 2.0
- Image-Adaptive-3DLUT: © Hui Zeng et al., Apache 2.0
- IS-Net / DIS (Motiverkennung): © Xuebin Qin et al., Apache 2.0; ONNX-Fassung aus dem rembg-Projekt (MIT)
- YuNet (Gesichtserkennung): © Shiqi Yu et al., OpenCV Zoo, MIT
- lensfun-Objektivdatenbank (`raw_ki/data/lensfun`): CC BY-SA 3.0
- Die eingebetteten Sony-Korrekturdaten werden nach dem Verfahren von darktable ausgewertet.
