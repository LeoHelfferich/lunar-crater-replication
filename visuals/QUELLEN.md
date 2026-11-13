# Quellen und Lizenzen der Visuals

Stand: 2026-11-12 UTC, ergänzt 2026-11-13 UTC.

Die fertigen PNGs liegen nicht in diesem Repository; hier stehen die Koordinaten und diese Quellenliste.
Kein Bild verwendet Sombench-Kacheln (CC BY 4.0, Testset). Kein NASA-Logo.

## Gemeinsame Bildquelle (Mondaufnahmen)

- Produkt: USGS LROC WAC Global Morphology Mosaic, 100 m/Pixel, Juni 2013 (uint8-Darstellung, nicht die rohen I/F-Kanäle).
- Seite: https://astrogeology.usgs.gov/search/map/moon_lro_lroc_wac_global_morphology_mosaic_100m
- Datei: `Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif` (über USGS/PDS, S3).
- Lizenz: gemeinfrei (US-Behörde; USGS-Mosaik). Die zugrunde liegenden LROC-Daten stammen von NASA/GSFC/Arizona State University und sind über das PDS ebenfalls gemeinfrei.
- Pflichtnennung: NASA/GSFC/Arizona State University (LROC WAC), USGS-Mosaik Juni 2013.
- Ausschnitte: jeweils 512 × 512 Pixel, 100 m/Pixel, also rund 51,2 km Kantenlänge. Koordinaten unten je Bild.

## Gemeinsame Hinweis zur Erkennung (für alle Kraterbilder)

- Modell: eigenes Fein-Tuning, Lauf (Startwert) 46, Datei `out1/lunar_real/runs/seed46/ckpt/best.ckpt` (höchste Test-mAP der drei Läufe: 0,2551).
- Schwelle: 0,7 (in den NASA-Beispielen oft 0,5; hier strenger, für ein ruhigeres Bild).
- Das Modell gibt Rechtecke aus. Die goldenen Kreise sind daraus abgeleitet (Mittelpunkt und mittlerer Halbmesser aus Breite und Höhe).
- Eingabe für diese Bilder: das einbandige USGS-Mosaik, standardisiert und auf fünf Kanäle verdoppelt, damit es durch die offizielle Normierung läuft. Das ist eine Visualisierung, kein Messlauf und kein Vergleich mit der veröffentlichten mAP. Die mAP 0,2546 kommt aus den Läufen auf den offiziellen fünfkanaligen Testbildern.
- Kreise, die über den Bildrand hinausragen würden, sind auf den veröffentlichten PNGs weggelassen, damit nichts abgeschnitten wirkt. Die Rohvorhersagen liegen unter `detections/*_preds.npz`.

## Die einzelnen Dateien

### 1. `infografik-nachgestellt.png` — 2160 × 2700, 4:5

Infografik im Referenzstil (creme, Leiste „KI-EXPERIMENTE“). Blickfang: Ausschnitt Clavius mit Markierungen. Zahlen: eigenes Mittel 0,2546 (drei Läufe 0,2551 · 0,2548 · 0,2539) neben 0,2581 laut NASA-IBM-Modellkarte. Fakten: 0 €, knapp 10 Minuten pro Runde, 30 Runden je Lauf.

- Mondbild: wie oben, Ausschnitt Clavius, Mitte 58,05° S, 13,55° W (Mosaikzeile 44638, Spalte 50217).
- Lizenz Mondbild: gemeinfrei, Nennung NASA/GSFC/ASU, USGS.
- Kreise und Layout: eigenes Werk.

### 2. `highlight-clavius.png` — 2160 × 2700, 4:5

Dieselbe Clavius-Aufnahme, größer, als Einzelbild.

- Mitte 58,05° S, 13,55° W. 17 Kreise bei Schwelle 0,7 (2 randüberschreitende Markierungen weggelassen).
- Lizenz: Mondbild gemeinfrei (NASA/GSFC/ASU, USGS); Kreise eigenes Werk.

### 3. `highlight-hochland.png` — 2160 × 2700, 4:5

Mondhochland, Mitte 12,0° N, 44,0° O (Mosaikzeile 23396, Spalte 67668). 51 Kreise bei Schwelle 0,7 (1 randüberschreitende Markierung weggelassen).

- Lizenz: Mondbild gemeinfrei (NASA/GSFC/ASU, USGS); Kreise eigenes Werk.

### 4. `highlight-tycho.png` — 2160 × 2700, 4:5

Umgebung von Tycho (der Krater selbst ist größer als der 51-km-Ausschnitt, deshalb ist nur der Randbereich zu sehen und nicht als Ganzes markiert). Mitte 42,5° S, 10,5° W (Mosaikzeile 39922, Spalte 51142). 12 Kreise bei Schwelle 0,7 (2 leicht randüberschreitende Markierungen weggelassen).

- Lizenz: Mondbild gemeinfrei (NASA/GSFC/ASU, USGS); Kreise eigenes Werk.

### 5. Quadratische Reinzeichnungen, 2160 × 2160, ohne Rahmen und Titel

Dieselben Aufnahmen, nur Mond und goldene Kreise, ohne Infografik-Rahmen. Nutzbar, wenn ein Bild ohne Text gebraucht wird.

| Datei | Ausschnitt | Mitte | Schwelle | Kreise | Lizenz Mondbild |
|---|---|---|---|---|---|
| `krater-clavius.png` | Clavius | 58,05° S, 13,55° W | 0,7 | 17 | gemeinfrei, NASA/GSFC/ASU, USGS |
| `krater-hochland.png` | Hochland | 12,0° N, 44,0° O | 0,7 | 51 | gemeinfrei, NASA/GSFC/ASU, USGS |
| `krater-tycho.png` | Umgebung Tycho | 42,5° S, 10,5° W | 0,7 | 12 | gemeinfrei, NASA/GSFC/ASU, USGS |
| `krater-copernicus.png` | Rand von Copernicus | 10,2° N, 19,5° W | 0,7 | 9 | gemeinfrei, NASA/GSFC/ASU, USGS |

`krater-copernicus.png` zeigt den Rand von Copernicus. Markiert sind kleinere Krater am Rand und auf dem Boden.

## Lizenzgrenzen

- `detections/` enthält keine Sombench-Kacheln.
- LROC Featured Images von lroc.asu.edu sind nicht verwendet (ASU-Copyright).

## 6. Titelbilder (`titel/`)

Stand: 2026-11-13 UTC.

Zwei Varianten (creme und dunkel), jeweils 2160×2700.

### Mondscheibe

- Produkt: NASA Scientific Visualization Studio, „Moon Phase and Libration, 2026“, unbeschriftete Bildfolge (`plain`).
- Seite: https://svs.gsfc.nasa.gov/5587/
- Datei: `moon.7864.tif`, 5760×3240, RGBA mit Alphakanal.
  https://svs.gsfc.nasa.gov/vis/a000000/a005500/a005587/frames/5760x3240_16x9_30p/plain/moon.7864.tif
- Zeitpunkt: 24. November 2026, 15:00 UTC (Bild 7864), Phase 99,81 %, scheinbarer Durchmesser 1986,7″, Entfernung 360.755 km. Sub-Earth-Punkt 6,466° S, 2,461° W, Positionswinkel 347,892°. Bestätigt über die Dial-A-Moon-API: https://svs.gsfc.nasa.gov/api/dialamoon/2026-11-24T15:00
- Datengrundlage der Visualisierung (laut SVS): LROC WAC Color Mosaic, Natural Color Hapke Normalized (NASA/GSFC / Arizona State University), LOLA-Höhenmodell, JPL-DE421.
- Lizenz: gemeinfrei (Werk der US-Behörde; NASA Scientific Visualization Studio).
- Pflichtnennung: NASA’s Scientific Visualization Studio (NASA/GSFC).
- Kein NASA-Logo, keine Beschriftungen aus der „fancy“-Fassung, kein generiertes Mondbild.

### Ausschnitte und Markierungen auf dem Titelbild

- Hochland, 12,0° N 44,0° O, 51 Kreise bei Schwelle 0,7: dieselbe Reinzeichnung wie `krater-hochland.png` (USGS LROC WAC Global Morphology Mosaic 100 m, Juni 2013, gemeinfrei; Nennung NASA/GSFC/ASU, USGS). Visualisierung, kein Messlauf.
- Umgebung von Tycho, 42,5° S 10,5° W, 12 Kreise bei Schwelle 0,7: dieselbe Reinzeichnung wie `krater-tycho.png`, gleiche Quelle und Lizenz.
- Die goldenen Fadenkreuze auf der Mondscheibe liegen an den geografisch korrekten Stellen. Rechnung: orthografische Projektion mit dem Sub-Earth-Punkt und dem Positionswinkel des SVS-Bildes 7864, geprüft gegen Tycho, Copernicus, Aristarchus, Mare Crisium, Plato und Clavius.
- Kreise: eigenes Modell, Startwert 46, Schwelle 0,7, wie in den übrigen Visuals. Ein weicher Goldschein ist nur eine grafische Verstärkung der vorhandenen Kreise, keine neuen Erkennungen.
- Zahlen auf dem Bild: 0,2546 (Mittel der drei eigenen Läufe) und 0,2581 laut NASA und IBM, dieselben geprüften Werte wie in der README.
- Keine Sombench-Kacheln.
