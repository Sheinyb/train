# Übergabe: RAW KI – Weiterarbeit in einer lokalen Sitzung

## Projekt
Repository `Sheinyb/train`, Branch `claude/sony-alpha-denoise-app-pxkoru` (Version 3.5.0).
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

## Kalibrierung gegen Lightroom-Auto (α6700, Ordner `RAW Testbilder`) – erledigt
- **Referenzen**: Alle „Enhanced“-Dateien sind Lightroom-**Auto** (`AutoToneDigest` in der XMP, WB „Wie Aufnahme“,
  kein Zuschnitt/keine Masken). Nutzbar: 33 JPG-Paare `NAME.jpg` (unbearbeitet) ↔ `NAME-Enhanced-NR.jpg` (Auto),
  dazu 5 ARWs (145/149/152/154/155), deren DNG-Vorschau das Auto-Ergebnis zeigt. Die übrigen DNG-Vorschauen sind
  neutral bzw. nur entrauscht; zu DSC00176–00323 gibt es keine ARWs.
- **Befund**: Lightroom-Auto ist pro Foto fast genau eine globale Tonkurve (Rest 1,3 L*) + ca. 26 % mehr Chroma.
  Die alte Ein-Klick-Optimierung war weiter weg als das unbearbeitete Bild (zu hell, zu kontrastreich, Tiefen zu dunkel).
- **Umgesetzt** (`raw_ki/autoopt.py`): `autotone()` sagt die Kurve aus L*-Perzentilen des gerenderten Looks voraus
  (Ridge-Regression `AUTOTONE_W`, an der Mitte verankert); `Processor.analyze` übergibt dafür `render`.
  Look-Standard: KI-Look 0,6, Klarheit/Dynamik 0 (Gitter-Suche). Belichtung folgt dem Kamera-JPEG voll
  (trifft Lightroom-Neutral auf ±0,1 EV). Himmel nur noch bei Ausfressen/Gegenlicht abdunkeln.
- **Ergebnis**: ΔE zu Lightroom-Auto auf den 33 Paaren 9,7 → 6,0, direkt aus der ARW (5 Fotos) 7,2 → 6,8.
  Die Mitteltöne bleiben bewusst stehen: Lightroom hebt bei Nebel Belichtung und Weiß stark an; ein Modell, das
  das lernte, verschlechterte die anderen Szenen. Ohne Kamera-JPEG keine Belichtungsänderung außer bei sehr
  dunklen Bildern (dunkler Vordergrund unter großem Himmel war der größte Ausreißer).
- **Szenen**: Innenräume am Abend (EV 3–7) nicht mehr „Nacht“ (Nacht nur EV < 3 oder dunkler oberer Bildrand);
  „Himmel“ in Innenräumen nur, wenn ≥ 3× heller als der Raum (Fenster), „Landschaft“ nur bei Außenlicht.
- **Nachprüfen**: `python tools/calibrate_lightroom.py "C:/RAW Testbilder"` (`--refit` gibt neue `AUTOTONE_W` aus).
- **Offen / Ideen**: Mehr Auto-Referenzen zu vorhandenen ARWs (z. B. die 17 ARW+DNG-Paare aus Lightroom mit Auto als
  JPG exportieren) würden die Kurve auf RAW-Eingang prüfbar machen. Die Belichtungsgrenze (+0,5 EV, wenn Lampen
  ausfressen) greift in Innenräumen oft.

## Robustheit und dpreview-Galerie (Sony a6700) – erledigt
- **Grenzfälle** (Schwarz/Weiß/Einfarbig, 1-px- und 2×3000-px-Bilder, Graustufen, RGBA, 16-Bit-/Float-TIFF,
  9000-px-JPG, EXIF-Drehung, Umlaute im Pfad, leere/kaputte/abgeschnittene ARWs, falsche Endung): Auto-Optimierung,
  Verarbeitung und Export laufen durch; unlesbare Dateien enden mit verständlicher Meldung, CLI/GUI machen weiter.
- **dpreview-Galerie** 7692340468: 26 von 56 RAWs ausgewertet (Download im Browser-Fenster brach danach ab;
  Tele-Aufnahmen fehlen). Verglichen mit dem Kamera-JPEG und per Sichtprüfung.
- **Behoben**: „Gegenlicht“ nur noch bei Gesichtern oder Motiv vor Himmel (schwarzes Motorrad wurde aufgehellt);
  mit Kamera-JPEG als Bezug darf die Belichtung kleine ausgefressene Lichter (Sonne, Lampen) hinnehmen
  (+1,5 statt +0,5 EV über dem Spielraum) – Gegenlicht-Sonnenfoto −1,7 → −0,9 EV zum Kamera-JPEG;
  Tonkurve verschiebt keinen Tonwert um mehr als 0,2. Lightroom-Abweichung unverändert (6,0 / 6,8).
- **Bekannt**: YuNet erkennt Hundegesichter gelegentlich als Gesicht. (Himmelsmaske: in 3.4.0 verbessert, s. u.)

## Canon EOS R8 / Canon- und Sigma-Objektive – erledigt
- **RAW**: CR3/CR2 entwickelt LibRaw (rawpy ≥ 0.28 = LibRaw 0.22, kennt EOS R8 samt Farbmatrix).
  `metadata.py` liest CR3-Metadaten aus den Boxen CMT1 (Kamera, Ausrichtung) und CMT2 (EXIF).
- **Objektive**: lensfun `mil-canon.xml`, `slr-canon.xml`, `slr-sigma.xml`, aktualisiertes `mil-sigma.xml`
  (≈ 450 Objektive). `lens.camera_mount()` ordnet die Kamera einem Bajonett zu, `MOUNT_FITS` erlaubt Adapter,
  `_CRITICAL` verhindert Verwechslungen (DN/DC/DG, II/III/IV, STM, Art/C/S, RF/EF/-S/-M).
- **Kalibrierung Canon** an 31 EOS-R8-RAWs der dpreview-Galerie 1916332853 (6 RF-Objektive, ISO 100–16000;
  eine Galeriedatei ist auf dem Server defekt). Eigenes Profil `autoopt.camera_profile()`, Sony bleibt Standard:
  Kamera-Belichtungsbezug am objektivkorrigierten Bild (RF-Objektive haben im RAW schwarze Ecken – vorher bis
  1 EV zu hell), Belichtung bis −2,5 EV, Vollformat-ISO zählt beim Entrauschen halb (R8 ISO 1600 ≈ a6700 ISO 800).
  Ergebnis gegenüber Canon-JPEG: Ø +0,48 → +0,26 EV, |EV| 0,51 → 0,34, ΔE 13,8 → 12,0.
- **Sony unverändert nachgewiesen**: identische Ein-Klick-Ergebnisse für alle 74 Sony-Testdateien (Prüfsumme über
  Einstellungen, Szenen, Empfehlungen), Lightroom-Abgleich weiter ΔE 5,96.
- **Offen**: keine Lightroom-Referenzen für Canon (nur Kamera-JPEG); dunkle Szenen werden durch die Auto-Tonkurve
  heller als das Canon-JPEG (wie Lightroom-Auto).

## Rückmeldungen aus dem Test von 3.2.0 – erledigt (Version 3.3.0)
- **Entrauschen nur auf Anforderung**: `Settings.denoise` ist standardmäßig aus; die Auto-Optimierung schlägt es nur
  vor (nicht angehakt). Knopf „KI-Entrauschen“ (Taste D, Werkzeuge-Menü, Rechtsklick) misst das Rauschen
  (`Processor.denoise_settings`, `autoopt.denoise_advice`) – für das offene oder alle markierten Fotos.
  Presets ändern den Schalter nur, wenn sie ihn selbst setzen. CLI: neu `--denoise`.
- **Gelber Kasten** (Markierung des 100-%-Ausschnitts) wird nicht mehr gezeichnet.
- **Oberfläche an Lightroom Classic angelehnt**: neutrale Grautöne, Modulumschalter „Galerie | Bearbeiten“ oben
  rechts, Histogramm + Aufnahmedaten oben im Bedienfeld, Bereiche Automatik / Grundeinstellungen / Gradationskurve /
  Details · KI-Entrauschen / Masken / Objektivkorrekturen / Freistellen & Drehen / Presets, Werkzeugleiste unter dem Bild.
- **Weniger Schleier**: Auto-Tonkurve gedämpft (`AUTOTONE_SHADOWS` 0,4, `AUTOTONE_HIGHLIGHTS` 0,7, Schwarzpunkt fest,
  `AUTOTONE_CONTRAST` 0,2). Gegen Kamera-JPEGs: Kontrast −3,2 → −0,8 L*, Schwarzpunkt +2,1 → −0,6 L*;
  Lightroom-Abweichung 5,96 → 7,29 ΔE (unbearbeitet 7,43, alte Ein-Klick-Version 9,7).

## Version 3.5.0 – Abgleich mit den eigenen Lightroom-Bearbeitungen (`D:\Fotos 2026`)
- **Daten**: 561 ARWs, 374 Lightroom-XMPs (Lightroom 15.4).
  - Die Werte sind fast alle Lightroom-Auto (Kontrast 4–7, Dynamik +15), dazu KI-Entrauschen bei 368 Fotos.
  - 360 `.acr`-Dateien enthalten Lightrooms entrauschtes Bild als JPEG-XL-TIFF ab Offset 0x70 (Kamera-RGB, gamma-kodiert).
  - Lesbar mit `tifffile` + `imagecodecs`; Abgleich mit der ARW ohne Versatz.
  - Fotos meist ISO 1600–6400, Innenräume und Porträts. Keine Fotos ins Repo!
- **XMP-Import** (`raw_ki/xmp.py`):
  - Nur die oberste rdf:Description gilt, denn Profile, Filter und Masken bringen eigene Werte mit.
  - Der Denoise-Filter wird als `lr:Denoise` erkannt → KI-Entrauschen 100 %.
  - Tonregler über `LR_BANDS`: je Regler ein Band aus Amplitude, Zentrum und Breite, per least squares an Pro-Foto-Optimalkurven der 33 JPG-Paare gefittet.
    - LOO ΔE 4,6 gegenüber 5,4 (nur Belichtung) und 6,3 (alte Handschätzung).
    - Beste globale Kurve je Foto: 2,3.
  - Kontrast hat in den Daten kaum variiert und ist von Hand gesetzt (0,5).
  - Beim Import aus Lightroom wird `enhance` ausgeschaltet.
- **Grundhelligkeit**: Ein Vergleich mit den DNG-Vorschauen war nicht möglich, die Vorschauen sind abweichend beschnitten bzw. nicht neutral.
  - Annahme aus 3.2: Lightroom-Neutral ≈ Kamera-JPEG.
  - Zugriff auf `D:\Fotos 2025` (mögliche ARWs zu den JPG-Paaren) wurde vom Rechte-System abgelehnt; der Nutzer kann ihn freigeben.
- **Auto-Optimierung**: 120 Fotos gecacht und mit dem XMP-Importmodell eine Lightroom-Referenz gebaut (Kamera-JPEG-Helligkeit + Lightroom-Regler).
  - Ergebnis: Unsere Helligkeit stimmt (EV −0,04), aber der KI-Look 0,6 machte Schwarz ~9 L* tiefer und Mitten heller.
  - Gitter über KI-Look-Stärke und Autotone-Dämpfung:

    | Variante | Eigene Bearbeitungen | 33 LR-Paare |
    |---|---|---|
    | Bisher (Look 0,6, Dämpfung 0,4/0,7/Kontrast 0,2) | 8,2 | 7,4 |
    | Look 0,3, Dämpfung wie bisher (**übernommen**) | 6,4 | 5,8 |
    | Look 0,3, mehr Lightroom-Anhebung 0,7/0,85/0,1 | 6,0 | 5,3 |

  - Die letzte Variante war gegen die Kamera-JPEGs wieder flau (Kontrast −3,3 L*), also die „Schleier“-Rückmeldung aus 3.2 – verworfen.
  - Szenenwerte: Porträt 0,3, Nacht 0,25, Sonnenuntergang 0,45. Canon-Profil `look_scale` 5/3 (→ 0,5), sonst Schwarz +3,4 L* über dem Kamera-JPEG.
  - Gegen Kamera-JPEGs: Sony ΔE 8,8 → 7,9, |EV| 0,56 → 0,38; Canon ΔE 11,7 → 11,3. `calibrate_lightroom.py`: ΔE 7,26 → 5,90.
  - Neues Werkzeug `tools/compare_lightroom_xmp.py`.
- **Entrauschen**: 7 Fotos (ISO 100–6400) gegen Lightroom-Denoise verglichen, jeweils ein Ausschnitt mit Struktur und ein glatter.
  - Lightroom in unseren Farbraum gebracht: Kanal-Mapping ACR ↔ Kamera-linear, dann 3×3-Matrix.
  - Am nächsten kommt KI-Stärke 100 %. Bei 80–90 % bleiben 10–20 % Rauschen in glatten Flächen.
  - „Details“ hilft bei wenig Rauschen und schadet bei viel Rauschen → `denoise.detail_weight(σ)`.
  - Der Vorschlag in `denoise_advice` liegt jetzt bei 0,85–1,0.
  - Skripte nicht im Repo (`/home/claude/xc`, `/home/claude/f26`).

## Version 3.4.0 – Vorschläge aus der 3.3.0-Rückmeldung umgesetzt
- **Entrauschen** (`raw_ki/denoise.py`, `pipeline.denoise_finish`), neue Felder in `Settings`
  (`denoise_color`, `denoise_detail`, `denoise_masked`, `raw_denoise`, `sharpen`, `grain`):
  - Luminanz/Farbe getrennt (Mischung in Y/Chroma).
  - „Details“ gibt in strukturierten Bereichen (Kantenmaske über dem Rauschniveau) Original zurück.
  - Maskenbasiert: Himmel/Hintergrund stärker, Motiv schwächer (`mask_weight`).
  - Kantenbetontes Schärfen, Filmkorn (auflösungsabhängig, in der Vorschau feiner).
- **Messung mit synthetischem Sensorrauschen** (Poisson-Gauss im RAW, Parameter an echten α6700-ISO-6400-RAWs
  gemessen, auf eine ISO-100-ARW gelegt, PSNR gegen das saubere Bild; Skripte nicht im Repo):
  - SCUNet allein: 39,9 dB (ISO-6400-Niveau) bzw. 41,3 dB (ISO 1600).
  - „Details“ 20–50 %: +0,1 bis +0,3 dB.
  - RAW-Vorentrauschen vor SCUNet: −0,3 bis −2 dB, mit klassischem Entrauscher +1 dB.
  - Daher `Processor.raw_denoise_for`: automatisch nur ohne KI-Modell, sonst optionaler Regler.
  - LibRaw `noise_thr` stürzt in rawpy 0.28 ab (Segfault), deshalb eigene Umsetzung `raw_ki/rawdenoise.py`:
    GAT + à-trous-Wavelets je Bayer-Ebene, Rauschmodell aus dem Foto.
- **Vorschau**: Gesamtansicht mit schneller NLM-Näherung (`preview_approx`, ≈ 0,4 s), KI nur im
  100-%-Ausschnitt und beim Export. SCUNet braucht hier auf der CPU ≈ 25 s je 512² px.
- **Auto-Stärke** 0–100 % (`Analysis.apply(base, amount)`, `autoopt.scaled_change`): Zahlen werden interpoliert,
  die Kurve wird zur Ausgangskurve gemischt, Schalter wechseln ab 50 %. GUI-Regler unter „Automatik“
  (gespeichert in QSettings `auto_amount`), CLI `--auto-staerke`.
- **Himmelserkennung** (`masks.sky_mask(img, subject, ev)`):
  - Szenenhelligkeit aus EXIF (`masks.scene_ev`): unter EV 7,5 kein Himmel, unter EV 9,5 nur blaue Bereiche.
  - Matte blaugraue Flächen ohne Kontakt zum oberen Rand werden abgelehnt (Tür r8_2968, Wand 7353).
  - Große helle Flächen zählen auch ohne oberen Rand (Fisheye-Ecken).
  - Angestrahlte Sonnenuntergangswolken werden zum Himmel hinzugenommen.
  - Geprüft an 138 gecachten Fotos per Kontaktbogen: 18 Fehlerkennungen weg (Innenwände, Tür, Wände bei Tageslicht).
  - Gewonnen: Sonnenuntergang dpr_4971 (8 → 24 %), r8_7144 (14 → 46 %), überstrahlte Himmel DSC00248/249.
  - Verloren: Abendhimmel r8_0581 (EV 8,6) und ein kleiner Himmelsrest r8_8186.
  - Ein-Klick-Ergebnisse: 18 von 74 Sony-Dateien geändert, u. a. Innenräume nicht mehr „Gegenlicht/Landschaft“
    (DSC00872: Motiv +1,25 EV entfällt), dpr_4971 jetzt „Sonnenuntergang“.
  - Noch falsch: weiße Hauswand im unscharfen Hintergrund (r8_4813), Wand hinter Tisch (r8_6687).
- **Verlauf/Schnappschüsse** (`raw_ki/history.py`, linkes Bedienfeld, F7): Undo/Redo laufen über `History`.
  Beschriftungen kommen aus `describe_change`. Verlauf (max. 100 Schritte) und Schnappschüsse stehen im Sidecar
  (`history`, `snapshots`). Geteilte Vorher/Nachher-Ansicht: `ImageView.set_split`, Taste Y.
- **XMP** (`raw_ki/xmp.py`):
  - `write_xmp`/`read_xmp`; crs-Werte für Lightroom, dazu alle eigenen Werte exakt im Namensraum `rawki`.
  - Vorhandene Lightroom-XMP wird zusammengeführt (Sicherung `.xmp.bak`).
  - Import rechnet Kontrast/Lichter/Tiefen/Weiß/Schwarz in eine Kurve um; Kelvin-Weißabgleich wird nicht übertragen.
  - Erreichbar über das Menü Datei, die Export-Option `xmp_sidecar` und CLI `--xmp`.
  - **Nicht mit echtem Lightroom geprüft** – nur mit selbst gebauten Lightroom-artigen XMPs.
  - Offen: Vorzeichen von CropAngle und die Zuordnung der Lightroom-Regler (Klarheit ↔ lokaler Kontrast,
    Schärfen 40 = 0 %) an einer echten Lightroom-XMP nachjustieren.
- **Nicht umgesetzt** (bewusst): automatische Releases per Workflow.

## Ursprüngliche Aufgabe (siehe oben, erledigt)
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
