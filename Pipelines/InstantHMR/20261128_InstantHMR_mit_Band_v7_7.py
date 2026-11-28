"""
run_instanthmr.py (v7.7)
InstantHMR (RF-DETR + ONNX) + rotes Theraband (Griffpunkt zu Griffpunkt) -> CSV, SegDev-CSV, Meta-JSON, HUD.
Gleicher Aufbau und gleiches Ausgabeformat wie run_mediapipe.py. Eigenständig, keine weiteren Dateien nötig.
Muss im Repo-Ordner `instanthmr/` liegen (neben demo.py), conda env `instanthmr` aktiv.

Änderungen v7.7 gegenüber v7.6:
  - Kurve unter dem Video zeigt die drei Momente um die Schulter getrennt: Bandmoment (orange), Armmoment durch die
    Gewichtskraft der Arme (blau), Gesamtmoment (grün), je Mittel aus links und rechts, zusätzlich die Bandkraft (rot).
    Maxima aller Kurven markiert. Arm- und Gesamtkurve erscheinen nur mit Körpergewicht (--body-kg > 0).
    Legende gekürzt, Momentachse (rechts) neutral grau. CSV und Meta unverändert.

Änderungen v7.6 gegenüber v7.5:
  - Zweites Moment: Gewichtsmoment der Arme um die Schulter, links und rechts getrennt. Eingabe Körpergewicht
    (Abfrage, Argument --body-kg, 0 = keine Gewichtsmomente). Gewichtskraft G = m * g (Richard/Kullmer, S. 16, Gl. 2.1).
    Segmentgewichte nach Bild 1-7 (S. 7): Oberarm 3,6 %, Unterarm 2,2 %, Hand 0,7 % des Körpergewichts. Schwerpunkt
    vom proximalen Ende: Oberarm 43 %, Unterarm 43 %, Hand 30 % der Segmentlänge. Handlänge (Handgelenk bis
    Fingerspitze, im Buch nicht angegeben): --hand-len-m, Standard 0.19 m, Richtung Handgelenk -> Griffpunkt.
  - Rechnung als Vektoren um die Schulter S (S. 32, Gl. 2.32: M = r x F): Band: M_B = (Griff - S) x F_Band,
    Gewicht: M_G = Summe (Schwerpunkt_i - S) x G_i, Schwerkraft entlang +y (Y-down, aufrecht stehende Kamera).
    Gesamt: |M_B + M_G| (S. 35 bis 36, Gl. 2.41 bis 2.43). Beide Anteile stehen nicht immer senkrecht,
    deshalb Vektorsumme und nicht Wurzel der Quadratsumme. Das Körpermoment ist betragsgleich, mit umgekehrtem Drehsinn.
  - CSV (vor scale_src): moment_grav_<gelenk>_nm, moment_tot_<gelenk>_nm für l_shoulder, r_shoulder. moment_<gelenk>_nm
    bleibt das Bandmoment. HUD: Zeilen Moment Band, Moment Arm, Moment gesamt. Kurve: zusätzlich Gesamtmoment (grün).
    Meta: body_kg, hand_len_m, arm_mass_frac, arm_com_frac.
  - Grenzen: nur statisch (keine Trägheit), Gewichtsrichtung = Kamera-y (Kamera nicht kippen), Tiefe z geht in die
    horizontale Hebelarmlänge ein, Hand vereinfacht als Punkt.

Änderungen v7.5 gegenüber v7.4:
  - Ellbogenmoment komplett entfernt (Code, HUD, Kurve, CSV). LOAD_JOINTS = Schulter links, Schulter rechts.
    CSV-Spalten lever_l_elbow_m, lever_r_elbow_m, moment_l_elbow_nm, moment_r_elbow_nm entfallen.
  - Wiederholungszähler automatisch: Signal = Abstand der Handgelenke (3D, korrigiert, m), geglättet. Eine Wiederholung
    = Anstieg um mindestens --rep-min-amp (Standard 0.25 m) und Rückgang um denselben Betrag (Umkehrpunkt-Erkennung
    mit Hysterese), mindestens --rep-min-gap-s (Standard 0.5 s) zwischen zwei Zählungen. Läuft auch mit --no-show.
    Tasten: Leertaste +1, z -1 (Korrektur). Spalte rep_id enthält den Zählerstand. Meta: reps, rep_min_amp_m.

Änderungen v7.4 gegenüber v7.3:
  - Freie Bandlänge wird nicht mehr abgefragt: Startposition = Band gerade und ungedehnt, freie Länge = Startlänge L0
    in m (L0 in px / Skala s). Override: --band-rest-m. Warnung in der Konsole, wenn die Startlänge im
    Kalibrierfenster mehr als 1.5 % schwankt. Meta: band_rest_m (verwendet), band_rest_source, band_l0_cv.
  - Abfrage und Argument Bildskala entfallen (--scale-px-per-m, scale_src 1). Skala s nur automatisch.
  - Abfrage "erste N Frames" entfällt (Argument --max-frames bleibt).
  - HUD bereinigt: Skelett, Gelenkwinkel, Bandlinie, Band-Korridor, Dehnung (nur bei erkanntem Band), Kraft,
    Gelenkmomente (Schulter, Ellbogen), Rep-Zähler oben bei den Metriken, Fusszeile (Modell, Frame, rep, ms, fps).
    Unter dem Video läuft eine Kurve (10 s) mit Kraft, Schulter- und Ellbogenmoment, Maxima markiert.
    Rote Statuszeile nur bei Problem (Band nicht erkannt, Startlänge wird
    gemessen, Skala nicht messbar). CSV-Spalten unverändert.

Änderungen v7.3 gegenüber v7.2 (Aufnahme von oben, Beine nicht im Bild: v7.2 fiel still auf v6 zurück):
  - Bildskala s hat eine Rangfolge: --scale-px-per-m (manuell) vor Rumpf/Beine vor Armen. Fallback Arme:
    90. Perzentil des Frame-Medians von Pixellänge / Solllänge der Armsegmente über alle bisherigen Frames
    (gestreckte Arme in der Bildebene, Taylor Gl. 3). Erst ab 90 gültigen Frames, davor nur Skalierung.
  - Kein stilles Zurückfallen mehr: Ohne Skala keine Tiefenkorrektur (nur Skalierung). Meldung in der Konsole
    beim Wechsel der Quelle, CSV-Spalte scale_src (0 keine, 1 manuell, 2 Rumpf/Beine, 3 Arme), Meta scale.
  - --depth-segs none: Tiefenkorrektur ganz aus (nur Skalierung, Winkel = Modellwinkel).
  - Nahe Kamera von oben: Perspektive verletzt die Annahme der skalierten Orthografie (Taylor S. 1 bis 2).
    Dann Skala messen oder --depth-segs none.

Änderungen v7.2 gegenüber v7.1:
  - Bandkraft: Kraft-Dehnungs-Tabelle des roten Therabands (ein Strang, kgf, Herstellertabelle), Dehnung
    bezogen auf die freie Länge (--band-rest-m), Stränge parallel (--band-strands, doppelt gelegt = 2).
    CSV band_force_n. Ohne freie Länge bleibt die Kraft leer.
  - Gelenkmomente durch das Band (Schulter, Ellbogen, links/rechts): Hebelarm = Abstand des Gelenks zur Linie
    Griff links -> Griff rechts (3D, korrigierte Koordinaten), Moment = Kraft * Hebelarm.
    CSV lever_<gelenk>_m, moment_<gelenk>_nm. Nur das Band, ohne Armgewicht und Beschleunigung.

Änderungen v7.1 gegenüber v7 (gemessen an REVERSEBUTTERFLY2: Knie 148 Grad roh, 106 Grad mit v7):
  - Tiefenkorrektur nur noch an Oberarm und Unterarm (--depth-segs arms, Standard). Rumpf, Beine, Füsse
    werden nur skaliert, ihre Winkel bleiben die des Modells. --depth-segs all = Verhalten von v7.
  - Skala s = Median von Pixellänge / Solllänge über Rumpf und Beine (vorher Maximum): Eine einzelne zu kurze
    Tabellenlänge hebt s nicht mehr an. Pixel/Soll aller Segmente stehen in der Meta-JSON (scale).

Änderungen v7 gegenüber v6 (Segmentkorrektur nach Taylor, "Reconstruction of Articulated Objects from Point
Correspondences in a Single Uncalibrated Image", Gl. 2 und 3):
  - DepthCorrector, Modus taylor (Standard, --segment-mode): dx, dy der Tiefenkorrektur kommen aus Bildpixeln
    geteilt durch die Bildskala s (px/m) statt aus den Modell-Weltkoordinaten. s: siehe v7.1. Ein falscher
    Modellmassstab (MediaPipe Arme, InstantHMR Rumpf) wird so nicht mehr als Tiefe gelesen.
    Hysterese 5 % / 3 %, Vorzeichen-Gedächtnis, Visibility-Sperre, Fallback bleiben. --segment-mode depth = v6.
  - CSV (am Ende angehängt): scale_px_per_m, band_len_m (Griffabstand / s), stretch_abs_pct
    (absolute Dehnung gegen --band-rest-m, unabhängig von L0), angle_*_v6_raw (v6-Korrektur als Referenz).
  - Meta: depth_correction.mode / scale (s und Pixel/Soll je Segment), band_rest_m.
  - Abfrage und HUD: freie Bandlänge, Segmentmodus, s.

Änderungen v6 gegenüber v5:
  - Tiefenkorrektur immer an (DepthCorrector, Hysterese 5 % / 3 %): Segmente mit Abweichung zur
    Solllänge bekommen neues z (dx, dy bleiben), übrige Segmente werden richtungserhaltend skaliert.
    Winkel aus korrigierten Koordinaten ändern sich dadurch gegenüber den Rohwinkeln.
  - CSV: angle_*_raw (Rohkoordinaten), angle_*_cor_raw (korrigiert, ungeglättet), angle_*
    (korrigiert, EMA). Neue Spalten fresh, conf, grip_*, band_len_pca_px, band_red_frac.
  - <stem>_segdev.csv: Segmentabweichung pro Frame (Massstab- gegen Tiefenfehler) und Korrektur-Status.
  - Band: Länge = Abstand der Griffpunkte (Daumen, Zeigefinger, Kleinfinger je Hand), rote Pixel im
    Korridor nur als Validierung, kein PCA-Fallback. Gilt für die Reverse Butterfly (Hand zu Hand).
  - InstantHMR: --detector-stride Standard 1 (Stride 3 erzeugte Bbox-Sprünge, sichtbar als Zucken).

CSV-Spalte fresh: 1 = Detektor lief in diesem Frame (FrameResult.detector_ms > 0). Ein Detektor-Miss
mit Fallback auf die alte Box ist darüber nicht erkennbar. conf = Detektor-Konfidenz (keine Gelenk-Konfidenz).

Start ohne Argumente (Run-Button der IDE): interaktive Abfrage von Quelle, Pfad,
Übung, Band, Device und Detector-Stride. Letzte Eingaben werden gemerkt.

Beispiele (Kommandozeile):
  python run_instanthmr.py --video "/Users/fabrice/Desktop/PA Data/REVERSEBUTTERFLY.MOV" --device cpu --exercise reversebutterfly
  python run_instanthmr.py --camera 0 --device coreml --exercise reversebutterfly --detector-stride 1

VERIFIZIERT (gegen Repo-Quellcode gelesen):
  - PosePipeline-Konstruktor und alle Argumente, FrameResult (persons, detector_ms): instanthmr/pipeline.py
  - 3D: HMRPrediction.joints_3d_local (70, 3), m, Y-down, rig-lokal (joints_3d_cam = local + cam_trans,
    Achsen daher parallel zur Kamera); 2D: HMRPrediction.joints_2d (70, 2) in Vollbild-Pixeln;
    HMRPrediction.confidence = Detektor-Konfidenz: instanthmr/inference.py
  - Joint-Indizes MHR_IDX und GRIP_IDX: instanthmr/skeleton.py (JOINT_NAMES, MHR70)
"""
import argparse
import json
import platform
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# =============================================================================
# COMMON START (in beiden Dateien byte-identisch, nicht einzeln ändern)
# =============================================================================
NAN = float("nan")

# ---------------------------------------------------------------- Skelett
JOINTS = [
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
    "l_foot", "r_foot",
]
JI = {n: i for i, n in enumerate(JOINTS)}

# (Name, A, B, C): Winkel bei B zwischen B->A und B->C (3D)
ANGLES = [
    ("elbow_l", "l_shoulder", "l_elbow", "l_wrist"),
    ("elbow_r", "r_shoulder", "r_elbow", "r_wrist"),
    ("shoulder_l", "l_hip", "l_shoulder", "l_elbow"),
    ("shoulder_r", "r_hip", "r_shoulder", "r_elbow"),
    ("hip_l", "l_shoulder", "l_hip", "l_knee"),
    ("hip_r", "r_shoulder", "r_hip", "r_knee"),
    ("knee_l", "l_hip", "l_knee", "l_ankle"),
    ("knee_r", "r_hip", "r_knee", "r_ankle"),
    ("ankle_l", "l_knee", "l_ankle", "l_foot"),
    ("ankle_r", "r_knee", "r_ankle", "r_foot"),
]

BONES = [
    ("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"),
    ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
    ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
    ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("l_ankle", "l_foot"),
    ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("r_ankle", "r_foot"),
]

VIS_MIN = 0.5
SMOOTH_ALPHA = 0.4

# Tiefenkorrektur (Startwerte)
DEV_ON = 0.05    # Segment wird tiefenkorrigiert ab 5 % Abweichung zur Solllänge
DEV_OFF = 0.03   # und wieder richtungserhaltend skaliert unter 3 % (Hysterese)
DZ_EPS = 0.02    # m: unter |dz| < eps bleibt das dz-Vorzeichen vom Vorframe
S_WINDOW = 90    # Frames des gleitenden Medians der Bildskala s (px/m)
S_MIN_N = 10     # ab so vielen gültigen Frames wird s aus Rumpf/Beinen verwendet
S_ARM_MIN = 90   # Fallback Skala aus den Armen: ab so vielen gültigen Frames
S_ARM_PCT = 90   # Perzentil des Frame-Medians (Pixellänge / Solllänge der Armsegmente) über alle Frames
SCALE_SRC = {0: "keine", 2: "Rumpf/Beine", 3: "Arme"}


@dataclass
class Pose:
    detected: bool
    w: np.ndarray    # (14, 3) Weltkoordinaten in m
    img: np.ndarray  # (14, 2) Bild, normiert 0..1
    vis: np.ndarray  # (14,)  Sichtbarkeit 0..1
    grip: np.ndarray = field(default_factory=lambda: np.full((2, 2), NAN))   # (links, rechts) Griffpunkt, normiert 0..1
    grip_ok: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=bool))
    fresh: int = 0   # 1 = Modell/Detektor hat diesen Frame frisch ausgewertet
    conf: float = NAN  # MediaPipe: mittlere Visibility der 14 Gelenke; InstantHMR: Detektor-Konfidenz


def empty_pose():
    return Pose(False, np.full((len(JOINTS), 3), NAN),
                np.full((len(JOINTS), 2), NAN), np.zeros(len(JOINTS)))


# ---------------------------------------------------------------- Segmentlängen
# Reale Segmentlängen von Fabrice in Meter (gemittelt, aus PE_MediaPipe_3D_BAND.py, 2.2).
# Gelten nur für diesen Probanden. Reihenfolge ist funktional: proximal vor distal
# (Rumpf, Oberarm, Unterarm, Oberschenkel, Unterschenkel, Fuss). Umsortieren bricht die Kette.
SEGMENT_LENGTHS = {
    ("l_hip", "l_shoulder"): 0.480,    # Rumpf: Hüftgelenk bis Schultergelenk
    ("r_hip", "r_shoulder"): 0.480,
    ("l_shoulder", "l_elbow"): 0.315,  # Oberarm
    ("r_shoulder", "r_elbow"): 0.315,
    ("l_elbow", "l_wrist"): 0.270,     # Unterarm
    ("r_elbow", "r_wrist"): 0.270,
    ("l_hip", "l_knee"): 0.475,        # Oberschenkel
    ("r_hip", "r_knee"): 0.475,
    ("l_knee", "l_ankle"): 0.415,      # Unterschenkel
    ("r_knee", "r_ankle"): 0.415,
    ("l_ankle", "l_foot"): 0.200,      # Fuss: Knöchel bis Fussspitze
    ("r_ankle", "r_foot"): 0.200,
}
BODY_WIDTHS = {                        # nur Vergleichsreport, werden nicht erzwungen
    ("l_hip", "r_hip"): 0.310,         # Hüftbreite
    ("l_shoulder", "r_shoulder"): 0.400,  # Schulterbreite
}
CHECK_PAIRS = {**SEGMENT_LENGTHS, **BODY_WIDTHS}
CHECK_KEYS = list(CHECK_PAIRS)
SEG_KEYS = list(SEGMENT_LENGTHS)
S_SEGS = [k for k in SEG_KEYS if k[0].endswith(("hip", "knee"))]    # Skala aus Rumpf, Oberschenkel, Unterschenkel
R_SEGS = [k for k in SEG_KEYS if not k[1].endswith("_foot")]  # Diagnose Pixel/Soll (ohne Fuss)
ARM_SEGS = [k for k in SEG_KEYS if k[0].endswith(("shoulder", "elbow"))]   # Oberarm, Unterarm

# Kinematische Kette: Gelenk -> direkte Nachfolger (für die Korrektur)
CHILDREN = {
    "l_shoulder": ["l_elbow"], "r_shoulder": ["r_elbow"],
    "l_elbow": ["l_wrist"], "r_elbow": ["r_wrist"],
    "l_hip": ["l_knee"], "r_hip": ["r_knee"],
    "l_knee": ["l_ankle"], "r_knee": ["r_ankle"],
    "l_ankle": ["l_foot"], "r_ankle": ["r_foot"],
}


def descendants(name):
    out = []
    for ch in CHILDREN.get(name, []):
        out.append(ch)
        out += descendants(ch)
    return out


class DepthCorrector:
    """
    Setzt jedes Segment auf die reale Länge (proximal vor distal, Nachfolger werden
    starr mitverschoben). Pro Segment zwei Zustände, entschieden mit Hysterese:

      aus (Abweichung <= DEV_OFF): Skalierung entlang der Modellrichtung.
                                   Richtung bleibt, Gelenkwinkel ändern sich NICHT.
      an  (Abweichung >= DEV_ON):  Tiefenkorrektur nach Taylor (2000), Gl. 2:
                                   dz = sign * sqrt(L^2 - dx^2 - dy^2).
                                   Richtung ändert sich, Gelenkwinkel ändern sich.
                                   Ist dx^2 + dy^2 > L^2, ist z nicht lösbar: dz = 0
                                   und xy wird auf L skaliert (Fallback, wird gezählt).

    Modus (mode), nur für Zustand "an":
      "taylor" (Standard): dx, dy = Bildpixel-Differenz / s. Die Bildskala s (px/m) ist der
          Median von Pixellänge / Solllänge über Rumpf, Oberschenkel und Unterschenkel (S_SEGS,
          stehen in der Übung in der Bildebene, dort gilt Gleichheit, Taylor Gl. 3), gleitender
          Median über S_WINDOW Frames. Ein falscher Modellmassstab wird so nicht als Tiefe gelesen.
          Die Achsenvorzeichen Bild <-> Modell werden aus den Segmentrichtungen bestimmt,
          die Hüften werden aus Pixelbreite / s gesetzt. Vor S_MIN_N gültigen Frames gilt "depth".
      "depth" (v6): dx, dy aus den Modell-Weltkoordinaten.

    Tiefenkorrigiert werden nur die Segmente in depth_segs (Standard: Oberarm, Unterarm = ARM_SEGS).
    Alle anderen Segmente (Rumpf, Beine, Füsse) werden nur richtungserhaltend skaliert: Ihre
    Winkel bleiben die des Modells. Grund: Eine Tabellenlänge, die nicht zum Körper im Bild passt,
    würde dort als Tiefe gelesen (gemessen: Knie 148 Grad roh, 106 Grad nach Tiefenkorrektur).
    Segmente mit Sichtbarkeit < VIS_MIN (MediaPipe) werden nie tiefenkorrigiert
    (ihre Tiefe ist geraten), sondern richtungserhaltend skaliert.
    Das dz-Vorzeichen kommt vom Modell und wird nicht korrigiert. Bei |dz| < DZ_EPS
    bleibt das Vorzeichen des letzten Frames, damit es nicht um 0 flackert.
    Achsenannahme: z = Tiefe (MediaPipe-Welt und InstantHMR joints_3d_local, beide
    kameraparallel, Y-down). s wird bei Posenverlust nicht zurückgesetzt.
    """

    def __init__(self, mode="taylor", depth_segs=ARM_SEGS):
        self.mode = mode
        self.src, self.src_frames, self.arm_hist = 0, {k: 0 for k in SCALE_SRC}, []
        self.depth_segs = set(depth_segs)
        self.active = {k: False for k in SEG_KEYS}
        self.sign = {k: 0.0 for k in SEG_KEYS}
        self.last_on = {k: 0 for k in SEG_KEYS}
        self.stats = {k: dict(n=0, depth_on=0, fallback=0, gated=0) for k in SEG_KEYS}
        self.s, self.s_hist, self.s_trace = NAN, [], []
        self.m = None                              # Achsenvorzeichen Bild <-> Modell (nur taylor)
        self.ratio = {k: [] for k in R_SEGS}      # Pixellänge / Solllänge je Segment (Diagnose)

    def reset(self):
        """Pose verloren: Hysterese-Zustand und Vorzeichen-Gedächtnis zurücksetzen."""
        for k in SEG_KEYS:
            self.active[k] = False
            self.sign[k] = 0.0
            self.last_on[k] = 0

    def _scale(self, px, vis):
        """Bildskala s (px/m) und ihre Quelle self.src (SCALE_SRC): 2 Rumpf/Beine, 3 Arme, 0 keine.
        Rumpf/Beine: gleitender Median (S_WINDOW Frames) des Frame-Medians von Pixellänge / Solllänge (S_SEGS).
        Arme (Fallback, wenn Rumpf und Beine nicht reichen, z. B. Beine nicht im Bild): Perzentil S_ARM_PCT über
        alle Frames des Frame-Medians der Armsegmente. Gestreckte Arme in der Bildebene setzen die Untergrenze
        (Taylor Gl. 3). Ohne Skala wird nicht tiefenkorrigiert (nur Skalierung)."""
        r, ra = [], []
        for k in R_SEGS:
            i, j = JI[k[0]], JI[k[1]]
            if min(vis[i], vis[j]) >= VIS_MIN:
                v = float(np.linalg.norm(px[j] - px[i])) / SEGMENT_LENGTHS[k]
                if np.isfinite(v):
                    self.ratio[k].append(v)
                    if k in S_SEGS:
                        r.append(v)
                    elif k in ARM_SEGS:
                        ra.append(v)
        if len(r) >= 3:
            self.s_hist.append(float(np.median(r)))
            del self.s_hist[:-S_WINDOW]
        if len(ra) >= 3:
            self.arm_hist.append(float(np.median(ra)))
        if len(self.s_hist) >= S_MIN_N:
            self.s, src = float(np.median(self.s_hist)), 2
        elif len(self.arm_hist) >= S_ARM_MIN:
            self.s, src = float(np.percentile(self.arm_hist, S_ARM_PCT)), 3
        else:
            self.s, src = NAN, 0
        if src != self.src:
            print(f"Skala s: Quelle {SCALE_SRC[src]}" + (f", {self.s:.0f} px/m" if np.isfinite(self.s) else ""))
        self.src = src
        self.src_frames[src] += 1
        self.s_trace.append(self.s)

    @staticmethod
    def _axes(w, px, vis):
        """Vorzeichen (x, y) zwischen Modellachsen und Bildachsen aus den Segmentrichtungen."""
        acc = np.zeros(2)
        for a, b in SEG_KEYS:
            i, j = JI[a], JI[b]
            if min(vis[i], vis[j]) >= VIS_MIN:
                acc += (w[j, :2] - w[i, :2]) * (px[j] - px[i])
        return np.where(np.nan_to_num(acc) >= 0, 1.0, -1.0)

    def _roots(self, w, px, vis, m):
        """Hüftbreite aus Pixeln / s. Jede Körperseite wird starr verschoben (Segmentvektoren bleiben)."""
        li, ri = JI["l_hip"], JI["r_hip"]
        if min(vis[li], vis[ri]) < VIS_MIN or not np.all(np.isfinite(px[[li, ri]])):
            return
        mid_w, mid_p = (w[li, :2] + w[ri, :2]) / 2.0, (px[li] + px[ri]) / 2.0
        for side, i in (("l", li), ("r", ri)):
            delta = np.zeros(3)
            delta[:2] = mid_w + m * (px[i] - mid_p) / self.s - w[i, :2]
            for n in ("hip", "shoulder", "elbow", "wrist", "knee", "ankle", "foot"):
                w[JI[f"{side}_{n}"]] += delta

    def __call__(self, w, vis, px=None):
        """w: (14, 3) Modellwelt, vis: (14,), px: (14, 2) Bildpixel (nur Modus taylor)."""
        w = w.copy()
        m = None
        if self.mode == "taylor" and px is not None:
            self._scale(px, vis)
            if np.isfinite(self.s):
                m = self._axes(w, px, vis)
                self._roots(w, px, vis, m)
        self.m = m
        for key, length in SEGMENT_LENGTHS.items():
            parent, child = key
            p, c = JI[parent], JI[child]
            st = self.stats[key]
            d = w[c] - w[p]
            n = float(np.linalg.norm(d))
            if not np.isfinite(n) or n < 1e-9:
                self.last_on[key] = 0
                continue
            st["n"] += 1
            dev = abs(n - length) / length
            if dev >= DEV_ON:
                self.active[key] = True
            elif dev <= DEV_OFF:
                self.active[key] = False
            gated = min(vis[p], vis[c]) < VIS_MIN
            if gated:
                st["gated"] += 1
            use_depth = (self.active[key] and not gated and key in self.depth_segs
                         and (self.mode == "depth" or m is not None))   # taylor ohne Skala: nur Skalierung
            if use_depth:
                dx, dy, dz = d
                if m is not None and np.all(np.isfinite(px[[p, c]])):
                    dx, dy = m * (px[c] - px[p]) / self.s
                rxy2 = float(dx * dx + dy * dy)
                if rxy2 > length * length:
                    s = length / np.sqrt(rxy2)
                    nd = np.array([dx * s, dy * s, 0.0])
                    st["fallback"] += 1
                else:
                    if abs(dz) >= DZ_EPS:
                        self.sign[key] = 1.0 if dz > 0 else -1.0
                    elif self.sign[key] == 0.0:
                        self.sign[key] = 1.0 if dz >= 0 else -1.0
                    nd = np.array([dx, dy, self.sign[key] * np.sqrt(length * length - rxy2)])
                st["depth_on"] += 1
            else:
                nd = d / n * length
            self.last_on[key] = int(use_depth)
            delta = (w[p] + nd) - w[c]
            for name in [child] + descendants(child):
                w[JI[name]] += delta
        return w

    def report(self):
        out = {}
        for k, st in self.stats.items():
            n = max(st["n"], 1)
            out[f"{k[0]}-{k[1]}"] = dict(
                frames=st["n"], depth_on_pct=round(100.0 * st["depth_on"] / n, 1),
                fallback_pct=round(100.0 * st["fallback"] / n, 1),
                gated_pct=round(100.0 * st["gated"] / n, 1))
        return out

    def scale_report(self):
        tr = np.array([v for v in self.s_trace if np.isfinite(v)])
        out = dict(mode=self.mode, window_frames=S_WINDOW, min_frames=S_MIN_N, frames_with_scale=int(tr.size),
                   scale_source_frames={SCALE_SRC[k]: v for k, v in self.src_frames.items()})
        if tr.size:
            out.update(px_per_m_median=round(float(np.median(tr)), 1),
                       px_per_m_p5=round(float(np.percentile(tr, 5)), 1),
                       px_per_m_p95=round(float(np.percentile(tr, 95)), 1))
        out["segment_px_per_m_median"] = {f"{a}-{b}": round(float(np.median(v)), 1)
                                          for (a, b), v in self.ratio.items() if v}
        return out


def print_scale_report(r):
    print(f"\nSegmentmodus: {r['mode']} | Skalenquelle (Frames): "
          + ", ".join(f"{k} {v}" for k, v in r["scale_source_frames"].items() if v))
    if r["mode"] == "taylor" and r["scale_source_frames"]["Rumpf/Beine"] == 0:
        print("  ACHTUNG: Skala nicht aus Rumpf/Beinen (nicht sichtbar). Aus Armen oder fehlend: Ergebnis prüfen,"
              " ggf. --depth-segs none.")
    if "px_per_m_median" in r:
        print(f"  Bildskala s: Median {r['px_per_m_median']:.0f} px/m "
              f"(P5 {r['px_per_m_p5']:.0f}, P95 {r['px_per_m_p95']:.0f}) | Frames mit s: {r['frames_with_scale']}")
        print("  Pixellänge / Solllänge je Segment (Median, px/m). Segmente in der Bildebene liegen nahe s,")
        print("  deutlich darunter = Segment zur Kamera geneigt oder Solllänge zu gross:")
        for k, v in r["segment_px_per_m_median"].items():
            print(f"    {k:24s} {v:7.0f}")
    else:
        print("  Keine Skala geschätzt (Modus depth oder zu wenige gültige Frames).")


def print_depth_report(report):
    print("\nTiefenkorrektur pro Segment (Anteil Frames):")
    for name, r in report.items():
        print(f"  {name:24s} an {r['depth_on_pct']:5.1f} % | Fallback {r['fallback_pct']:5.1f} % "
              f"| gesperrt (vis) {r['gated_pct']:5.1f} % | n={r['frames']}")


# ---------------------------------------------------------------- Wiederholungszähler
class RepCounter:
    """Zählt Wiederholungen aus einem periodischen Signal (hier: Handgelenkabstand in m).
    Umkehrpunkt-Erkennung mit Hysterese: Zustand 'tief' -> 'hoch', sobald das Signal um min_amp über sein Minimum
    gestiegen ist; Zählung, sobald es danach um min_amp unter sein Maximum gefallen ist. Zwischen zwei
    Zählungen mindestens min_gap_s. Kleine Schwankungen unter min_amp werden ignoriert."""

    def __init__(self, min_amp=0.25, min_gap_s=0.5, alpha=0.3):
        self.min_amp, self.min_gap, self.alpha = min_amp, min_gap_s, alpha
        self.count, self.x, self.ext, self.high, self.t_last = 0, NAN, NAN, False, -1e9

    def update(self, d, t_s):
        if not np.isfinite(d):
            return self.count
        self.x = d if not np.isfinite(self.x) else self.alpha * d + (1 - self.alpha) * self.x
        if not np.isfinite(self.ext):
            self.ext = self.x
        if not self.high:
            self.ext = min(self.ext, self.x)
            if self.x - self.ext >= self.min_amp:
                self.high, self.ext = True, self.x
        else:
            self.ext = max(self.ext, self.x)
            if self.ext - self.x >= self.min_amp:
                if t_s - self.t_last >= self.min_gap:
                    self.count += 1
                    self.t_last = t_s
                self.high, self.ext = False, self.x
        return self.count


def wrist_distance(w):
    """Abstand linkes zu rechtes Handgelenk (m, 3D, korrigierte Koordinaten)."""
    return float(np.linalg.norm(w[JI["l_wrist"]] - w[JI["r_wrist"]]))


# ---------------------------------------------------------------- Bandkraft und Gelenkmomente
G = 9.81   # m/s^2
# Rotes Theraband, ein Strang: Dehnung (Anteil der freien Länge) -> Widerstand in kgf (Herstellertabelle).
# Zwischen 0 und 25 % linear ab 0, über 250 % keine Kraft (NaN).
BAND_STRAIN = (0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50)
BAND_KGF = (0.0, 0.7, 1.2, 1.5, 1.8, 2.0, 2.2, 2.5, 2.7, 2.9, 3.2)
LOAD_JOINTS = ("l_shoulder", "r_shoulder")
# Gewichtsanteile und Schwerpunkt der Armsegmente, Richard/Kullmer Bild 1-7 (S. 7):
ARM_MASS = (0.036, 0.022, 0.007)    # Oberarm, Unterarm, Hand: Anteil am Körpergewicht
ARM_COM = (0.43, 0.43, 0.30)        # Schwerpunktabstand vom proximalen Ende / Segmentlänge
HAND_LEN_M = 0.19                   # Handgelenk bis Fingerspitze (im Buch nicht angegeben)


def band_force_n(len_m, rest_m, strands):
    """Bandkraft in N aus Griffabstand (m) und freier Länge (m). Parallele Stränge addieren sich bei gleicher Dehnung."""
    if not (rest_m > 0 and np.isfinite(len_m)):
        return NAN
    e = len_m / rest_m - 1.0
    if e <= 0:
        return 0.0
    return strands * G * float(np.interp(e, BAND_STRAIN, BAND_KGF, right=NAN))


def grip_3d(w, pose, wh, s, m):
    """Griffpunkte (2, 3) in Modellkoordinaten: Handgelenk + Pixelversatz / s (xy), Tiefe wie das Handgelenk."""
    out = np.full((2, 3), NAN)
    for k, side in enumerate(("l", "r")):
        g = w[JI[f"{side}_wrist"]].copy()
        if pose.grip_ok[k] and m is not None and np.isfinite(s):
            g[:2] += m * (pose.grip[k] - pose.img[JI[f"{side}_wrist"]]) * wh / s
        out[k] = g
    return out


def band_loads(w, g, force_n):
    """Hebelarm = Abstand Gelenk zur Bandlinie (Griff links, Griff rechts), Moment = Kraft * Hebelarm.
    Rückgabe: 2 Hebelarme (m) und 2 Momente (Nm) in der Reihenfolge LOAD_JOINTS (Schulter links, rechts)."""
    u = g[1] - g[0]
    n = float(np.linalg.norm(u))
    if not np.isfinite(n) or n < 1e-6:
        return [NAN] * (2 * len(LOAD_JOINTS))
    u = u / n
    lev = [float(np.linalg.norm(np.cross(g[0] - w[JI[j]], u))) for j in LOAD_JOINTS]
    return lev + [force_n * v for v in lev]


def gravity_loads(w, g, force_n, weight_n, hand_len=HAND_LEN_M):
    """Gewichtsmoment der Arme um die Schulter und Gesamtmoment (Band + Gewicht), links und rechts.
    weight_n: Körpergewicht G = m * g in N. Schwerkraft entlang +y (Y-down). Schwerpunkte: Oberarm und Unterarm
    nach ARM_COM auf der Strecke Gelenk -> nächstes Gelenk, Hand auf der Strecke Handgelenk -> Griffpunkt
    (ARM_COM[2] * hand_len). M = Summe (Schwerpunkt_i - S) x G_i (Vektoren), Gesamt = |M_Band + M_Gewicht|.
    Rückgabe: [M_Gewicht l, r, M_gesamt l, r] in Nm in der Reihenfolge LOAD_JOINTS. NaN ohne Gewicht (bzw. ohne
    Bandkraft für das Gesamtmoment)."""
    out = [NAN] * (2 * len(LOAD_JOINTS))
    if not (np.isfinite(weight_n) and weight_n > 0):
        return out
    down = np.array([0.0, 1.0, 0.0])
    u = g[1] - g[0]
    n = float(np.linalg.norm(u))
    band_ok = bool(np.isfinite(force_n) and np.isfinite(n) and n > 1e-6)
    if band_ok:
        u = u / n
    for k, side in enumerate(("l", "r")):
        S, E, W = (w[JI[f"{side}_{n_}"]] for n_ in ("shoulder", "elbow", "wrist"))
        hv = g[k] - W
        hn = float(np.linalg.norm(hv))
        hand = W + ARM_COM[2] * hand_len * hv / hn if np.isfinite(hn) and hn > 1e-6 else W
        coms = (S + ARM_COM[0] * (E - S), E + ARM_COM[1] * (W - E), hand)
        m_g = sum((np.cross(c - S, m * weight_n * down) for c, m in zip(coms, ARM_MASS)), np.zeros(3))
        out[k] = float(np.linalg.norm(m_g))
        if band_ok:
            f = force_n * u * (1.0 if k == 0 else -1.0)      # Zug des Bandes zur anderen Hand
            out[2 + k] = float(np.linalg.norm(m_g + np.cross(g[k] - S, f)))
    return out


def segment_distances(w, vis):
    """Rohe Abstände aller CHECK_KEYS (NaN, wenn ein Gelenk nicht sichtbar ist)."""
    out = []
    for (a, b) in CHECK_KEYS:
        ia, ib = JI[a], JI[b]
        if vis[ia] >= VIS_MIN and vis[ib] >= VIS_MIN:
            out.append(float(np.linalg.norm(w[ia] - w[ib])))
        else:
            out.append(NAN)
    return out


def collect_segment_samples(samples, dists):
    for key, d in zip(CHECK_KEYS, dists):
        if np.isfinite(d):
            samples[key].append(d)


def segment_check_report(samples, measured):
    """Median der rohen Modell-Abstände gegen gemessene Längen. deviation_pct = (Modell - gemessen) / gemessen."""
    out = {}
    for key, length in measured.items():
        vals = samples.get(key, [])
        name = f"{key[0]}-{key[1]}"
        if vals:
            med = float(np.median(vals))
            out[name] = {"measured_m": length, "model_median_m": round(med, 4),
                         "deviation_pct": round((med - length) / length * 100.0, 1), "n": len(vals)}
        else:
            out[name] = {"measured_m": length, "model_median_m": None, "deviation_pct": None, "n": 0}
    return out


def print_segment_report(report):
    print("\nSegmentvergleich (gemessen vs. Modell-Median, roh):")
    for name, r in report.items():
        if r["n"] == 0:
            print(f"  {name:24s} keine gültigen Frames")
        else:
            print(f"  {name:24s} gemessen {r['measured_m']:.3f} m | Modell {r['model_median_m']:.3f} m "
                  f"| Abw. {r['deviation_pct']:+.1f} % | n={r['n']}")


# ---------------------------------------------------------------- Winkel
def joint_angle(a, b, c):
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if not np.isfinite(n) or n < 1e-9:
        return NAN
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))))


def compute_angles(pose, w=None):
    w = pose.w if w is None else w
    out = []
    for _, a, b, c in ANGLES:
        ia, ib, ic = JI[a], JI[b], JI[c]
        if pose.detected and min(pose.vis[ia], pose.vis[ib], pose.vis[ic]) >= VIS_MIN:
            out.append(joint_angle(w[ia], w[ib], w[ic]))
        else:
            out.append(NAN)
    return out


class Ema:
    """EMA pro Kanal. NaN setzt den Zustand zurück (keine Glättung über Lücken)."""

    def __init__(self, alpha, n):
        self.a = alpha
        self.s = [NAN] * n

    def __call__(self, vals):
        out = []
        for i, v in enumerate(vals):
            if not np.isfinite(v):
                self.s[i] = NAN
            elif not np.isfinite(self.s[i]):
                self.s[i] = v
            else:
                self.s[i] = self.a * v + (1 - self.a) * self.s[i]
            out.append(self.s[i])
        return out


# ---------------------------------------------------------------- Band (Griffpunkt zu Griffpunkt)
BAND_WORK_W = 640          # Band-Erkennung auf Bild dieser Breite (Tempo)
BAND_RED_MIN = 0.3         # Mindestanteil der Achse A->B, der im Korridor rote Pixel hat
BAND_MIN_L0_WORK = 20.0    # Mindest-L0 im Arbeitsbild (px), sonst keine Kalibrierung
CORR_MARGIN_WORK = 5.0     # Korridor reicht um diesen Rand über A und B hinaus (px, Arbeitsbild)
CORR_HW_MIN_WORK = 10.0    # Korridor-Halbbreite, untere Grenze (px, Arbeitsbild)
CORR_HW_MAX_WORK = 60.0    # Korridor-Halbbreite, obere Grenze (px, Arbeitsbild)
CORR_HW_DEFAULT = 30.0     # Halbbreite (Arbeitsbild), falls Schulterbreite fehlt
CORR_FRAC = 0.25           # Halbbreite = CORR_FRAC * Schulterbreite (Bildpixel)
# Nur für die Referenzspalte band_len_pca_px (alte Methode, ohne Landmarks)
BAND_MIN_FRAC = 0.0003
BAND_MERGE_FRAC = 0.15
LEN_PCT = (1.0, 99.0)


class BandTracker:
    """
    Rotes Band zwischen den Griffpunkten beider Hände (Reverse Butterfly).

    Länge L = Abstand der Griffpunkte A->B im Bild (2D, Pixel). Die Roterkennung
    validiert nur: Entlang der festen Achse A->B wird ein Korridor (Halbbreite
    CORR_FRAC * Schulterbreite) gelegt. Der Anteil der Achsenlänge mit roten Pixeln
    im Korridor ist band_red_frac. present = 1 nur bei band_red_frac >= BAND_RED_MIN.
    Kein PCA-Fallback: Fehlt das Band im Korridor, ist present = 0 und stretch leer.
    Die alte PCA-Länge (alle roten Pixel im Bild) steht nur als Referenz in
    band_len_pca_px.

    Dehnung % = (L / L0 - 1) * 100. L0 = Median von L in den ersten calib_frames
    Frames (Startposition: Band gerade und ungedehnt, L0 = freie Länge) oder per Taste c.
    L0 muss mindestens BAND_MIN_L0_WORK (Arbeitsbild) betragen.
    """

    def __init__(self, calib_frames=30, s_min=120, v_min=70):
        self.calib_frames = calib_frames
        self.s_min, self.v_min = s_min, v_min
        self.n = 0
        self.buf = []
        self.l0 = NAN
        self.l0_cv = NAN   # Variationskoeffizient der Startlänge im Kalibrierfenster
        self.scale = 1.0
        self.ema = Ema(SMOOTH_ALPHA, 1)
        self.k5 = np.ones((5, 5), np.uint8)
        self.k9 = np.ones((9, 9), np.uint8)

    @staticmethod
    def none():
        """Detektionsergebnis 'kein Band'."""
        return dict(present=0, cx=NAN, cy=NAN, area=NAN, len_px=NAN, width_px=NAN,
                    angle=NAN, p0=None, p1=None, box=None, pca_len_px=NAN, red_frac=NAN)

    def _mask(self, small):
        hsv = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2HSV)
        m = (cv2.inRange(hsv, (0, self.s_min, self.v_min), (10, 255, 255))
             | cv2.inRange(hsv, (170, self.s_min, self.v_min), (180, 255, 255)))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k5)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k9)

    @staticmethod
    def _pca_len(m, sw, sh):
        """Alte Methode (Referenz): Ausdehnung aller roten Regionen entlang der PCA-Hauptachse, Arbeitsbild-px."""
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return NAN
        areas = stats[1:, cv2.CC_STAT_AREA]
        amax = areas.max()
        if amax < BAND_MIN_FRAC * sw * sh:
            return NAN
        keep = 1 + np.where(areas >= BAND_MERGE_FRAC * amax)[0]
        ys, xs = np.nonzero(np.isin(labels, keep))
        pts = np.column_stack([xs, ys]).astype(np.float64)
        d = pts - pts.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov(d.T))
        t = d @ evecs[:, 1]
        t0, t1 = np.percentile(t, LEN_PCT)
        return float(t1 - t0)

    def detect(self, frame, pa, pb, half_w):
        """pa, pb: Griffpunkte in Bildpixeln (oder None). half_w: Korridor-Halbbreite in Bildpixeln."""
        res = self.none()
        h, w = frame.shape[:2]
        s = min(1.0, BAND_WORK_W / w)
        self.scale = s
        inv = 1.0 / s
        small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
        sh, sw = small.shape[:2]
        m = self._mask(small)
        pca = self._pca_len(m, sw, sh)
        if np.isfinite(pca):
            res["pca_len_px"] = pca * inv
        if pa is None or pb is None:
            return res
        a = np.asarray(pa, float) * s
        b = np.asarray(pb, float) * s
        ab = b - a
        L = float(np.linalg.norm(ab))
        res["p0"], res["p1"] = tuple(a * inv), tuple(b * inv)
        res["angle"] = float(np.degrees(np.arctan2(ab[1], ab[0])) % 180.0)
        if not np.isfinite(L) or L < 2.0:
            return res
        u = ab / L
        nrm = np.array([-u[1], u[0]])
        hw_in = half_w * s if np.isfinite(half_w) else CORR_HW_DEFAULT
        hw = float(np.clip(hw_in, CORR_HW_MIN_WORK, CORR_HW_MAX_WORK))
        mg = CORR_MARGIN_WORK
        corners = np.array([a - u * mg + nrm * hw, a - u * mg - nrm * hw,
                            b + u * mg - nrm * hw, b + u * mg + nrm * hw])
        res["box"] = (corners * inv).astype(np.int32)
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            res["red_frac"] = 0.0
            return res
        xy = np.column_stack([xs, ys]).astype(np.float64)
        rel = xy - a
        t, q = rel @ u, rel @ nrm
        sel = (t >= -mg) & (t <= L + mg) & (np.abs(q) <= hw)
        if not sel.any():
            res["red_frac"] = 0.0
            return res
        ts = np.clip(t[sel], 0.0, L - 1e-6)
        nb = max(int(np.ceil(L)), 1)
        frac = min(np.unique(ts.astype(int)).size / nb, 1.0)
        res["red_frac"] = float(frac)
        if frac < BAND_RED_MIN:
            return res
        mean = xy[sel].mean(axis=0)
        area = float(sel.sum())
        res.update(present=1, cx=mean[0] * inv, cy=mean[1] * inv, area=area * inv * inv,
                   len_px=L * inv, width_px=area / L * inv)
        return res

    def stretch(self, det, calibrate_now=False):
        """Rückgabe: (len_smooth_px, stretch_raw_pct, stretch_pct)"""
        self.n += 1
        min_l0 = BAND_MIN_L0_WORK / self.scale
        L = det["len_px"] if det["present"] else NAN
        Ls = self.ema([L])[0]
        if np.isfinite(Ls) and self.n <= self.calib_frames:
            self.buf.append(Ls)
        if self.calib_frames and self.n == self.calib_frames and len(self.buf) >= 5:
            med = float(np.median(self.buf))
            if med >= min_l0:
                self.l0 = med
                self.l0_cv = float(np.std(self.buf) / med)
        if calibrate_now and np.isfinite(Ls) and Ls >= min_l0:
            self.l0 = float(Ls)
            self.l0_cv = NAN
        ok = np.isfinite(self.l0) and self.l0 > 0
        raw = (L / self.l0 - 1.0) * 100.0 if ok and np.isfinite(L) else NAN
        sm = (Ls / self.l0 - 1.0) * 100.0 if ok and np.isfinite(Ls) else NAN
        return Ls, raw, sm


def corridor_half_width(pose, w, h, frac):
    """Halbbreite des Band-Korridors in Bildpixeln: frac * Schulterbreite (aus Pose.img)."""
    px = pose.img * np.array([w, h])
    sw = float(np.linalg.norm(px[JI["l_shoulder"]] - px[JI["r_shoulder"]]))
    return frac * sw if np.isfinite(sw) else NAN


# ---------------------------------------------------------------- Ausgabe
def csv_header():
    h = ["frame", "timestamp_ms", "pose_detected", "exercise", "subject_id",
         "rep_id", "model", "infer_ms", "fresh", "conf"]
    for j in JOINTS:
        h += [f"{j}_{s}" for s in ("wx", "wy", "wz", "wx_raw", "wy_raw", "wz_raw", "ix", "iy", "vis")]
    h += [f"angle_{a[0]}_raw" for a in ANGLES]       # aus Rohkoordinaten, ungeglättet
    h += [f"angle_{a[0]}_cor_raw" for a in ANGLES]   # aus korrigierten Koordinaten, ungeglättet
    h += [f"angle_{a[0]}" for a in ANGLES]           # aus korrigierten Koordinaten, EMA
    h += ["grip_l_ix", "grip_l_iy", "grip_r_ix", "grip_r_iy"]
    h += ["band_present", "band_cx", "band_cy", "band_area", "band_len_px",
          "band_len_smooth_px", "band_width_px", "band_angle_deg", "band_ref_len_px",
          "stretch_raw_pct", "stretch_pct", "band_len_pca_px", "band_red_frac"]
    h += ["scale_px_per_m", "band_len_m", "stretch_abs_pct"]   # Bildskala s, Bandlänge in m, absolute Dehnung
    h += [f"angle_{a[0]}_v6_raw" for a in ANGLES]   # Referenz: v6-Tiefenkorrektur (Modus depth), ungeglättet
    h += ["band_force_n"] + [f"lever_{j}_m" for j in LOAD_JOINTS] + [f"moment_{j}_nm" for j in LOAD_JOINTS]
    h += [f"moment_grav_{j}_nm" for j in LOAD_JOINTS] + [f"moment_tot_{j}_nm" for j in LOAD_JOINTS]
    h += ["scale_src"]   # Skalenquelle: 0 keine, 1 manuell, 2 Rumpf/Beine, 3 Arme
    return h


def seg_header():
    h = ["frame", "timestamp_ms"]
    h += [f"dev_pct_{a}-{b}" for a, b in CHECK_KEYS]   # (Modell roh / gemessen - 1) * 100
    h += [f"depth_on_{a}-{b}" for a, b in SEG_KEYS]    # 1 = Tiefenkorrektur in diesem Frame aktiv
    return h


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else f"{v:.5f}"
    return str(v)


class Recorder:
    def __init__(self, outdir, stem):
        outdir.mkdir(parents=True, exist_ok=True)
        self.csv_path = outdir / f"{stem}.csv"
        self.seg_path = outdir / f"{stem}_segdev.csv"
        self.meta_path = outdir / f"{stem}_meta.json"
        self.f = open(self.csv_path, "w", newline="")
        self.sf = open(self.seg_path, "w", newline="")
        self.header = csv_header()
        self.sheader = seg_header()
        self.f.write(",".join(self.header) + "\n")
        self.sf.write(",".join(self.sheader) + "\n")
        self.n = 0

    def write(self, row):
        assert len(row) == len(self.header), (len(row), len(self.header))
        self.f.write(",".join(_fmt(v) for v in row) + "\n")
        self.n += 1

    def write_seg(self, row):
        assert len(row) == len(self.sheader), (len(row), len(self.sheader))
        self.sf.write(",".join(_fmt(v) for v in row) + "\n")

    def close(self, meta):
        self.f.close()
        self.sf.close()
        meta["frames_written"] = self.n
        meta["csv_columns"] = len(self.header)
        meta["segdev_csv"] = self.seg_path.name
        with open(self.meta_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)


# ---------------------------------------------------------------- HUD
GREEN, GREY, YELLOW, CYAN, MAGENTA = (0, 220, 0), (140, 140, 140), (0, 255, 255), (255, 255, 0), (255, 0, 255)
RED = (0, 0, 255)


def _txt(img, s, org, scale=0.6, color=(255, 255, 255), th=1):
    th = max(1, int(round(th)))
    d = 1 if th < 3 else 2
    # Rand mit gleicher Strichstärke in 8 Richtungen (dickerer Rand hat in OpenCV 5 eine andere Zeichenbreite
    # und läge versetzt unter dem Text)
    for dx, dy in ((-d, -d), (-d, 0), (-d, d), (0, -d), (0, d), (d, -d), (d, 0), (d, d)):
        cv2.putText(img, s, (org[0] + dx, org[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def draw_hud(frame, model_name, pose, ang_sm, band, info):
    """Skelett, Gelenkwinkel, Bandlinie, Band-Korridor, Dehnung (nur bei erkanntem Band), Kraft, Schultermoment.
    info: pct, force_n, moments (Band, Schulter L/R in Nm), grav, total (Arm, gesamt, L/R in Nm), rep, status (Text, nur bei Problem),
    frame, infer_ms, fps (Fusszeile), u (Schrift- und Linienfaktor, gleicht die Verkleinerung der Anzeige aus)."""
    h, w = frame.shape[:2]
    u = info["u"]
    lw = max(2, int(round(2 * u)))
    if pose.detected:
        px = pose.img * np.array([w, h])
        ok = pose.vis >= VIS_MIN
        for a, b in BONES:
            ia, ib = JI[a], JI[b]
            if np.all(np.isfinite(px[[ia, ib]])):
                cv2.line(frame, tuple(px[ia].astype(int)), tuple(px[ib].astype(int)),
                         GREEN if ok[ia] and ok[ib] else GREY, lw, cv2.LINE_AA)
        for i in range(len(JOINTS)):
            if np.all(np.isfinite(px[i])):
                cv2.circle(frame, tuple(px[i].astype(int)), max(4, int(round(4 * u))), GREEN if ok[i] else GREY, -1)
        for (name, a, b, c), v in zip(ANGLES, ang_sm):
            ib = JI[b]
            if np.isfinite(v) and np.all(np.isfinite(px[ib])):
                _txt(frame, f"{v:.0f}", (int(px[ib][0]) + int(6 * u), int(px[ib][1]) - int(6 * u)), 0.5 * u, YELLOW, u)

    if band["box"] is not None:                              # Korridor A->B
        cv2.polylines(frame, [band["box"]], True, CYAN if band["present"] else GREY, lw, cv2.LINE_AA)
    if band["p0"] is not None:
        p0 = tuple(int(round(v)) for v in band["p0"])
        p1 = tuple(int(round(v)) for v in band["p1"])
        cv2.line(frame, p0, p1, MAGENTA if band["present"] else GREY, lw, cv2.LINE_AA)

    x = int(12 * u)
    if band["present"] and np.isfinite(info["pct"]):
        _txt(frame, f"Dehnung {info['pct']:+.1f} %", (x, int(44 * u)), 1.1 * u, YELLOW, 2 * u)
    if np.isfinite(info["force_n"]):
        _txt(frame, f"Kraft {info['force_n']:.0f} N", (x, int(84 * u)), 0.9 * u, YELLOW, 2 * u)
    sl, sr = info["moments"]
    if np.isfinite(sl) or np.isfinite(sr):
        _txt(frame, f"Moment Band    L {sl:.1f}  R {sr:.1f} Nm", (x, int(114 * u)), 0.6 * u, YELLOW, u)
    gl, gr = info["grav"]
    tl, tr = info["total"]
    if np.isfinite(gl) or np.isfinite(gr):
        _txt(frame, f"Moment Arm     L {gl:.1f}  R {gr:.1f} Nm", (x, int(138 * u)), 0.6 * u, YELLOW, u)
    if np.isfinite(tl) or np.isfinite(tr):
        _txt(frame, f"Moment gesamt  L {tl:.1f}  R {tr:.1f} Nm", (x, int(162 * u)), 0.6 * u, YELLOW, u)
    _txt(frame, f"Rep {info['rep']}", (x, int(200 * u)), 0.9 * u, YELLOW, 2 * u)
    if info["status"]:
        _txt(frame, info["status"], (x, h - int(44 * u)), 0.7 * u, RED, 2 * u)
    _txt(frame, f"{model_name}  frame {info['frame']}  rep {info['rep']}  "
                f"{info['infer_ms']:.0f} ms  {info['fps']:.0f} fps", (x, h - int(14 * u)), 0.55 * u, (255, 255, 255), u)



# ---------------------------------------------------------------- Mitlaufende Kraft- und Momentkurve (unter dem Video)
VIDEO_DISP_H = 700       # Anzeigehöhe des Videos (grösseres Video wird nur für die Anzeige verkleinert)
STRIP_H = 200            # Höhe der Kurve unter dem Video
MIN_DISP_W = 600         # Mindestbreite des Fensters (schmale Hochformatvideos werden seitlich aufgefüllt)
PLOT_SECONDS = 10.0      # Zeitfenster der Kurve
PC_FORCE, PC_BAND, PC_ARM, PC_TOTAL = (90, 90, 255), (0, 165, 255), (255, 200, 0), (90, 200, 90)   # BGR: rot, orange, blau, grün
PC_AXIS = (200, 200, 200)   # Momentachse (rechts)


def _mean2(a, b):
    v = [x for x in (a, b) if np.isfinite(x)]
    return float(np.mean(v)) if v else NAN


def _nice_max(v, step, floor):
    return floor if not np.isfinite(v) else max(floor, float(np.ceil(v / step) * step))


class LivePlot:
    """Rollende Kurve: Bandkraft (N, linke Achse) sowie drei Momente um die Schulter (Nm, rechte Achse, je Mittel aus
    links und rechts): Bandmoment, Armmoment (Gewichtskraft der Arme) und Gesamtmoment. Das Maximum jeder Kurve im
    Zeitfenster ist markiert: Liegen die Maxima an verschiedenen Stellen, ist das Moment nicht dort maximal, wo die
    Kraft maximal ist (Hebelarm)."""

    def __init__(self, frame_w, frame_h, n_win, seconds):
        self.k = min(1.0, VIDEO_DISP_H / frame_h)
        self.vw, self.vh = int(round(frame_w * self.k)), int(round(frame_h * self.k))
        self.w, self.h = max(self.vw, MIN_DISP_W), STRIP_H
        self.u = max(1.0, 0.75 / self.k)     # HUD-Faktor: Schrift im Anzeigebild etwa so gross wie bei Skalierung 1
        self.n, self.sec = max(int(n_win), 10), seconds
        self.f, self.b, self.a, self.t = [], [], [], []   # Kraft, Moment Band, Moment Arm, Moment gesamt
        self.fmax, self.mmax = 20.0, 4.0           # Achsenende, wächst nur (keine springenden Achsen)

    def push(self, force, m_band, m_arm=NAN, m_tot=NAN):
        for buf, v in ((self.f, force), (self.b, m_band), (self.a, m_arm), (self.t, m_tot)):
            buf.append(float(v) if np.isfinite(v) else NAN)
            del buf[:-self.n]
        if np.isfinite(self.f).any():
            self.fmax = max(self.fmax, _nice_max(np.nanmax(self.f), 10, 20))
        allm = self.b + self.a + self.t
        if np.isfinite(allm).any():
            self.mmax = max(self.mmax, _nice_max(np.nanmax(allm), 2, 4))

    def compose(self, frame):
        """Anzeigebild: Video (verkleinert, mittig) über der Kurve."""
        vid = cv2.resize(frame, (self.vw, self.vh), interpolation=cv2.INTER_AREA) if self.k < 1 else frame
        top = np.full((self.vh, self.w, 3), 28, np.uint8)
        x = (self.w - self.vw) // 2
        top[:, x:x + self.vw] = vid
        return np.vstack([top, self.render()])

    def _xy(self, k, v, vmax, n, x0, x1, y0, y1):
        dx = (x1 - x0) / max(self.n - 1, 1)
        return int(round(x1 - (n - 1 - k) * dx)), int(round(y1 - min(max(v, 0.0), vmax) / vmax * (y1 - y0)))

    def render(self):
        w, h = self.w, self.h
        fs = max(0.45, w / 1080 * 0.6)
        th = 1 if w < 1400 else 2
        img = np.full((h, w, 3), 28, np.uint8)
        x0, x1 = int(0.07 * w), int(w - 0.07 * w)
        y0, y1 = int(0.18 * h), int(h - 0.14 * h)
        for k in range(5):
            y = int(round(y1 - (y1 - y0) * k / 4))
            cv2.line(img, (x0, y), (x1, y), (70, 70, 70), 1)
            cv2.putText(img, f"{self.fmax * k / 4:.0f}", (4, y + 5), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, PC_FORCE, th, cv2.LINE_AA)
            cv2.putText(img, f"{self.mmax * k / 4:.0f}", (x1 + 6, y + 5), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, PC_AXIS, th, cv2.LINE_AA)
        # (Puffer, Name, Farbe, Achsenende, Format, Legende immer sichtbar)
        series = ((self.f, "Kraft N", PC_FORCE, self.fmax, ".0f", True),
                  (self.b, "Band Nm", PC_BAND, self.mmax, ".1f", True),
                  (self.a, "Arm Nm", PC_ARM, self.mmax, ".1f", False),
                  (self.t, "Gesamt Nm", PC_TOTAL, self.mmax, ".1f", False))
        fl = fs * 0.85
        x = x0
        for buf, name, col, _, fmt, always in series:
            has = bool(np.isfinite(buf).any())
            if not (has or always):
                continue
            label = name + (f" max {np.nanmax(buf):{fmt}}" if has else "")
            cv2.putText(img, label, (x, int(0.11 * h)), cv2.FONT_HERSHEY_SIMPLEX, fl, col, th + 1, cv2.LINE_AA)
            x += cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fl, th + 1)[0][0] + int(0.03 * w)
        cv2.putText(img, f"-{self.sec:.0f} s", (x0, h - 6), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (170, 170, 170), th, cv2.LINE_AA)
        cv2.putText(img, "jetzt", (x1 - int(0.05 * w), h - 6), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (170, 170, 170), th, cv2.LINE_AA)
        L = len(self.f)
        for buf, _, col, vmax, _, _ in reversed(series):      # Kraft zuletzt, liegt oben
            run = []
            for k, v in enumerate(buf + [NAN]):
                if np.isfinite(v):
                    run.append(self._xy(k, v, vmax, L, x0, x1, y0, y1))
                elif len(run) > 1:
                    cv2.polylines(img, [np.array(run, np.int32)], False, col, th + 1, cv2.LINE_AA)
                    run = []
                else:
                    run = []
        for buf, _, col, vmax, _, _ in series:
            arr = np.array(buf, float)
            if np.isfinite(arr).any():
                k = int(np.nanargmax(arr))
                px, py = self._xy(k, arr[k], vmax, L, x0, x1, y0, y1)
                cv2.line(img, (px, py), (px, y1), col, 1, cv2.LINE_AA)
                cv2.circle(img, (px, py), max(4, int(fs * 7)), col, -1, cv2.LINE_AA)
        return img


# ---------------------------------------------------------------- Interaktive Abfrage
CFG_PATH = Path.home() / ".pose_pipeline.json"   # merkt sich letzte Eingaben (ausserhalb des Repos)


def load_cfg():
    try:
        return json.loads(CFG_PATH.read_text())
    except Exception:
        return {}


def save_cfg(**kw):
    try:
        cfg = load_cfg()
        cfg.update(kw)
        CFG_PATH.write_text(json.dumps(cfg, indent=2))
    except Exception:
        pass


def find_repo_root():
    """Nächster übergeordneter Ordner mit .git oder data/ (sonst aktueller Ordner)."""
    for p in Path(__file__).resolve().parents:
        if (p / ".git").exists() or (p / "data").is_dir():
            return p
    return Path.cwd()


def default_out_dir():
    root = find_repo_root()
    return root / "data" / "output" if (root / "data").is_dir() else root / "output"


def clean_path(s):
    """Bereinigt Pfade aus Drag-and-Drop ('...' oder Backslash vor Leerzeichen)."""
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1]
    return str(Path(s.replace("\\ ", " ")).expanduser())


def ask(prompt, default=""):
    d = f" [{default}]" if default != "" else ""
    try:
        v = input(f"{prompt}{d}: ").strip()
    except EOFError:
        v = ""
    return v if v else str(default)


def ask_yes_no(prompt, default):
    hint = "J/n" if default else "j/N"
    while True:
        v = ask(f"{prompt} ({hint})", "").lower()
        if v == "":
            return default
        if v in ("j", "ja", "y", "yes"):
            return True
        if v in ("n", "nein", "no"):
            return False
        print("Bitte j oder n eingeben.")


def ask_int(prompt, default, minimum=0):
    while True:
        v = ask(prompt, default)
        if v.lstrip("-").isdigit() and int(v) >= minimum:
            return int(v)
        print("Bitte eine ganze Zahl eingeben.")


def ask_float(prompt, default):
    while True:
        v = ask(prompt, default).replace(",", ".")
        try:
            return float(v)
        except ValueError:
            print("Bitte eine Zahl eingeben.")


def interactive_common(args):
    cfg = load_cfg()
    print(f"=== Pose-Pipeline: {MODEL_NAME} ===")
    src = ask("Quelle: 1 = Video-Datei, 2 = Live-Kamera", cfg.get("source", "1"))
    while src not in ("1", "2"):
        src = ask("Bitte 1 oder 2 eingeben", "1")
    if src == "1":
        while True:
            p = clean_path(ask("Pfad zur Videodatei (Datei ins Terminal ziehen geht)",
                               cfg.get("video", "")))
            if Path(p).is_file():
                break
            print(f"Datei nicht gefunden: {p}")
        args.video, args.camera = p, None
        save_cfg(source="1", video=p)
    else:
        args.camera = ask_int("Kamera-Index (0 = Standard, 1 = oft iPhone/extern)",
                              cfg.get("camera", 0))
        args.video = None
        save_cfg(source="2", camera=args.camera)
    args.exercise = ask("Übung (Label für die CSV, z.B. reversebutterfly)", cfg.get("exercise", ""))
    args.subject = ask("Probanden-ID (Enter = leer)", cfg.get("subject", ""))
    args.body_kg = ask_float("Körpergewicht in kg (0 = keine Gewichtsmomente der Arme)", cfg.get("body_kg", 0))
    save_cfg(body_kg=args.body_kg)
    band = ask_yes_no("Theraband im Video", cfg.get("band", False))
    args.no_band = not band
    if band:
        args.band_strands = ask_int("Parallele Bandstränge (doppelt gelegt = 2)", cfg.get("band_strands", 2), 1)
        save_cfg(band_strands=args.band_strands)
    if args.camera is None:
        args.no_show = not ask_yes_no("Fenster mit HUD anzeigen (Beenden mit q)", True)
    else:
        args.no_show, args.max_frames = False, 0
        print("Live-Kamera: Beenden mit q im Fenster.")
    if band:
        print("Band: erste 30 Frames Startposition halten, Band gerade und ungedehnt "
              "(Startlänge L0 = freie Länge). Neu messen: Taste c im Fenster.")
    save_cfg(exercise=args.exercise, subject=args.subject, band=band)


# ---------------------------------------------------------------- Hauptschleife
def add_common_args(p):
    s = p.add_mutually_exclusive_group(required=False)
    s.add_argument("--video", help="Pfad zu .mov/.mp4")
    s.add_argument("--camera", type=int, help="Kamera-Index (0, 1, ...)")
    p.add_argument("--out", default=None, help="Ausgabeordner (Standard: <Repo>/data/output)")
    p.add_argument("--exercise", default="", help="Label für CSV-Spalte exercise")
    p.add_argument("--subject", default="", help="Label für CSV-Spalte subject_id")
    p.add_argument("--calib-frames", type=int, default=30,
                   help="Erste N Frames (Startposition) als Referenzlänge L0, 0 = nur Taste c")
    p.add_argument("--red-s-min", type=int, default=120, help="HSV Sättigung min für Rot")
    p.add_argument("--red-v-min", type=int, default=70, help="HSV Helligkeit min für Rot")
    p.add_argument("--band-anchor", default="hands", choices=["hands"],
                   help="Band-Endpunkte: hands = Griffpunkt links zu Griffpunkt rechts")
    p.add_argument("--corridor-frac", type=float, default=CORR_FRAC,
                   help="Korridor-Halbbreite als Anteil der Schulterbreite (Bildpixel)")
    p.add_argument("--depth-segs", default="arms", choices=["arms", "all", "none"],
                   help="Segmente mit Tiefenkorrektur: arms = Oberarm, Unterarm (Standard), all = alle (v6), none = aus")
    p.add_argument("--segment-mode", default="taylor", choices=["taylor", "depth"],
                   help="taylor = Tiefenkorrektur mit Bildpixeln/Skala s (Standard), depth = v6 (Modell-xy)")
    p.add_argument("--band-rest-m", type=float, default=0.0,
                   help="Freie Bandlänge in m (Override). 0 = automatisch: Startlänge L0 (Band gerade, ungedehnt) / Skala s")
    p.add_argument("--band-strands", type=int, default=2,
                   help="Parallele Bandstränge (doppelt gelegt = 2), skaliert die Kraft aus der Tabelle")
    p.add_argument("--body-kg", type=float, default=0.0,
                   help="Körpergewicht in kg für das Gewichtsmoment der Arme (0 = keine Gewichtsmomente)")
    p.add_argument("--hand-len-m", type=float, default=HAND_LEN_M,
                   help="Handlänge Handgelenk bis Fingerspitze in m (Schwerpunkt der Hand bei 30 %%)")
    p.add_argument("--rep-min-amp", type=float, default=0.25,
                   help="Wiederholungszähler: Mindesthub des Handgelenkabstands in m (Anstieg und Rückgang)")
    p.add_argument("--rep-min-gap-s", type=float, default=0.5,
                   help="Wiederholungszähler: Mindestabstand zweier Zählungen in s")
    p.add_argument("--no-band", action="store_true",
                   help="Band-Erkennung aus (Video ohne Band): Bandspalten bleiben leer")
    p.add_argument("--no-show", action="store_true", help="Kein Fenster (Batch)")
    p.add_argument("--max-frames", type=int, default=0)


def run_pipeline(model_name, infer, args, meta_extra=None):
    is_video = args.video is not None
    cap = cv2.VideoCapture(args.video if is_video else args.camera)
    if not cap.isOpened():
        sys.exit("Quelle nicht öffenbar.")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_name = Path(args.video).stem if is_video else f"cam{args.camera}"
    t_start = datetime.now()
    stem = f"{model_name}_{src_name}_{t_start:%Y%m%d_%H%M%S}".replace(" ", "_")
    outdir = Path(args.out) if args.out else default_out_dir()
    rec = Recorder(outdir, stem)
    band = BandTracker(args.calib_frames, args.red_s_min, args.red_v_min)
    ema = Ema(SMOOTH_ALPHA, len(ANGLES))
    corrector = DepthCorrector(args.segment_mode, {"arms": ARM_SEGS, "all": SEG_KEYS, "none": []}[args.depth_segs])
    ref_corrector = DepthCorrector("depth", SEG_KEYS)           # v6-Referenz, nur für die Spalten angle_*_v6_raw
    check_samples = {k: [] for k in CHECK_PAIRS}   # rohe Segmentabstände für den Vergleichsreport

    frame_idx, last_ts, calib = 0, -1, False
    reps = RepCounter(args.rep_min_amp, args.rep_min_gap_s)
    rep = 0
    rest_m = args.band_rest_m if args.band_rest_m > 0 else NAN       # freie Länge: Override oder Startlänge L0 / s
    rest_src = "manuell (--band-rest-m)" if args.band_rest_m > 0 else "Startlänge L0 / Skala s"
    last_l0 = NAN
    live = LivePlot(W, H, round(PLOT_SECONDS * src_fps), PLOT_SECONDS)
    if not args.no_show:
        print("Tasten im Fenster: q Ende, Leertaste Wiederholung +1, z Wiederholung -1, c Startlänge neu messen.")
    fps_s, infer_sum = 30.0, 0.0
    t0 = time.perf_counter()
    try:
        while True:
            t_loop = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            fh, fw = frame.shape[:2]
            ts = int(round(frame_idx * 1000 / src_fps)) if is_video else int((t_loop - t0) * 1000)
            ts = max(ts, last_ts + 1)
            last_ts = ts

            t1 = time.perf_counter()
            pose = infer(frame, ts)
            infer_ms = (time.perf_counter() - t1) * 1000
            infer_sum += infer_ms

            if pose.detected:
                w_raw = pose.w
                w_cor = corrector(w_raw, pose.vis, pose.img * np.array([fw, fh]))   # Kopie, Rohwerte bleiben erhalten
                w_v6 = ref_corrector(w_raw, pose.vis)
                reps.update(wrist_distance(w_cor), ts / 1000.0)
                dists = segment_distances(w_raw, pose.vis)
                collect_segment_samples(check_samples, dists)
                dev = [(d / CHECK_PAIRS[k] - 1.0) * 100.0 for k, d in zip(CHECK_KEYS, dists)]
                depth_on = [corrector.last_on[k] for k in SEG_KEYS]
            else:
                corrector.reset()
                ref_corrector.reset()
                w_raw = w_cor = w_v6 = pose.w
                dev = [NAN] * len(CHECK_KEYS)
                depth_on = [NAN] * len(SEG_KEYS)
            rep = reps.count
            raw = compute_angles(pose)                         # aus rohen Koordinaten, ungeglättet
            cor_raw = compute_angles(pose, w_cor)              # aus korrigierten Koordinaten, ungeglättet
            sm = ema(cor_raw)                                  # aus korrigierten Koordinaten, EMA
            v6_raw = compute_angles(pose, w_v6)                # Referenz: v6-Korrektur

            if args.no_band or not pose.detected or not pose.grip_ok.all():
                pa = pb = None
            else:
                pa, pb = pose.grip[0] * np.array([fw, fh]), pose.grip[1] * np.array([fw, fh])
            half_w = corridor_half_width(pose, fw, fh, args.corridor_frac) if pose.detected else NAN
            b = BandTracker.none() if args.no_band else band.detect(frame, pa, pb, half_w)
            len_s, pct_raw, pct = band.stretch(b, calib)
            calib = False
            s_px = corrector.s
            len_m = len_s / s_px if s_px > 0 else NAN          # NaN > 0 ist False
            if args.band_rest_m <= 0 and np.isfinite(band.l0) and band.l0 != last_l0 and s_px > 0:
                rest_m, last_l0 = band.l0 / s_px, band.l0         # freie Länge = Startlänge in m
                print(f"Freie Bandlänge = Startlänge: {rest_m * 100:.1f} cm (Frame {frame_idx}, s {s_px:.0f} px/m)")
                if np.isfinite(band.l0_cv) and band.l0_cv > 0.015:
                    print(f"  ACHTUNG: Startlänge schwankt {band.l0_cv * 100:.1f} % im Kalibrierfenster. "
                          "Band gerade und ungedehnt ruhig halten oder mit c neu messen.")
            abs_pct = (len_m / rest_m - 1.0) * 100.0 if rest_m > 0 else NAN
            force_n = band_force_n(len_m, rest_m, args.band_strands)
            g3 = grip_3d(w_cor, pose, np.array([fw, fh]), corrector.s, corrector.m)
            loads = band_loads(w_cor, g3, force_n) + gravity_loads(w_cor, g3, force_n, args.body_kg * G, args.hand_len_m)

            row = [frame_idx, ts, int(pose.detected), args.exercise, args.subject,
                   rep, model_name, infer_ms, pose.fresh, pose.conf]
            for i in range(len(JOINTS)):
                row += [*w_cor[i], *w_raw[i], *pose.img[i], pose.vis[i]]
            row += raw + cor_raw + sm
            row += [*pose.grip[0], *pose.grip[1]]
            row += [b["present"], b["cx"], b["cy"], b["area"], b["len_px"], len_s,
                    b["width_px"], b["angle"], band.l0, pct_raw, pct, b["pca_len_px"], b["red_frac"]]
            row += [s_px, len_m, abs_pct] + v6_raw
            row += [force_n] + loads + [corrector.src]
            rec.write(row)
            rec.write_seg([frame_idx, ts] + dev + depth_on)

            if not args.no_show:
                if args.no_band:
                    status = ""
                elif not b["present"]:
                    status = "Band nicht erkannt"
                elif not np.isfinite(band.l0):
                    status = "Startlänge messen: Band gerade, ungedehnt"
                elif not np.isfinite(s_px):
                    status = "Skala fehlt: keine Kraft/Momente"
                else:
                    status = ""
                draw_hud(frame, model_name, pose, sm, b,
                         dict(pct=abs_pct if np.isfinite(abs_pct) else pct, force_n=force_n,
                              moments=loads[2:4], grav=loads[4:6], total=loads[6:8], status=status, rep=rep, frame=frame_idx,
                              infer_ms=infer_ms, fps=fps_s, u=live.u))
                live.push(force_n, _mean2(loads[2], loads[3]), _mean2(loads[4], loads[5]), _mean2(loads[6], loads[7]))
                cv2.imshow(model_name, live.compose(frame))
                k = cv2.waitKey(1) & 0xFF
                if k in (27, ord("q")):
                    break
                if k == ord(" "):
                    reps.count += 1
                if k == ord("z"):
                    reps.count = max(reps.count - 1, 0)
                if k == ord("c"):
                    calib = True
            frame_idx += 1
            fps_s = 0.9 * fps_s + 0.1 / max(time.perf_counter() - t_loop, 1e-6)
            if args.max_frames and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        report = segment_check_report(check_samples, CHECK_PAIRS)
        depth_report = corrector.report()
        scale_report = corrector.scale_report()
        meta = dict(
            model=model_name, source=args.video or f"camera {args.camera}",
            source_fps=src_fps, width=W, height=H, started=t_start.isoformat(),
            finished=datetime.now().isoformat(), mean_infer_ms=infer_sum / max(frame_idx, 1),
            vis_min=VIS_MIN, smooth_alpha=SMOOTH_ALPHA, calib_frames=args.calib_frames,
            no_band=args.no_band, band_ref_len_px=band.l0, red_s_min=args.red_s_min, red_v_min=args.red_v_min,
            band_anchor=args.band_anchor, corridor_frac=args.corridor_frac,
            band_red_min=BAND_RED_MIN, band_min_l0_work=BAND_MIN_L0_WORK,
            corridor_hw_work_limits=[CORR_HW_MIN_WORK, CORR_HW_MAX_WORK],
            corridor_margin_work=CORR_MARGIN_WORK, band_work_width=BAND_WORK_W,
            band_len_percentiles_ref_pca=LEN_PCT,
            depth_correction=dict(mode=args.segment_mode, dev_on=DEV_ON, dev_off=DEV_OFF, dz_eps=DZ_EPS,
                                  per_segment=depth_report, scale=scale_report),
            depth_segs=args.depth_segs,
            band_rest_m=float(rest_m) if np.isfinite(rest_m) else None, band_rest_source=rest_src,
            band_l0_cv=float(band.l0_cv) if np.isfinite(band.l0_cv) else None,
            band_force=dict(strands=args.band_strands, strain=BAND_STRAIN, kgf_per_strand=BAND_KGF, g=G,
                            source="Herstellertabelle rotes Theraband, ein Strang, Dehnung auf freie Länge"),
            joints=JOINTS, angles=[a[0] for a in ANGLES],
            segment_lengths_m={f"{p}-{c}": v for (p, c), v in SEGMENT_LENGTHS.items()},
            body_widths_m={f"{p}-{c}": v for (p, c), v in BODY_WIDTHS.items()},
            segment_check=report,
            body_kg=args.body_kg if args.body_kg > 0 else None, hand_len_m=args.hand_len_m,
            arm_mass_frac=dict(zip(("upper", "fore", "hand"), ARM_MASS)),
            arm_com_frac=dict(zip(("upper", "fore", "hand"), ARM_COM)),
            reps=reps.count, rep_min_amp_m=args.rep_min_amp, rep_min_gap_s=args.rep_min_gap_s,
            python=platform.python_version(), opencv=cv2.__version__,
        )
        meta.update(meta_extra or {})
        rec.close(meta)
        print_segment_report(report)
        print_depth_report(depth_report)
        print_scale_report(scale_report)
        print(f"CSV   : {rec.csv_path}\nSegDev: {rec.seg_path}\nMeta  : {rec.meta_path}")
# =============================================================================
# COMMON END
# =============================================================================

# =============================================================================
# MODEL START (nur dieser Block unterscheidet sich zwischen den Dateien)
# =============================================================================
import importlib
import inspect
import os

MODEL_NAME = "instanthmr"

# Gemeinsames Gelenk -> Index im 70-Joint-Array.
# Verifiziert gegen instanthmr/skeleton.py, JOINT_NAMES (MHR70).
MHR_IDX = {
    "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
    "l_hip": 9, "r_hip": 10, "l_knee": 11, "r_knee": 12,
    "l_ankle": 13, "r_ankle": 14,
    "l_foot": 15, "r_foot": 18,     # grosse Zehe links / rechts
    "l_wrist": 62, "r_wrist": 41,
}
IDX = [MHR_IDX[j] for j in JOINTS]

# Griffpunkt pro Hand = Mittelwert aus Daumenspitze, Zeigefingerspitze, Kleinfingerspitze.
# Verifiziert gegen instanthmr/skeleton.py: 42/46/58 = left thumb/index/pinky tip,
# 21/25/37 = right thumb/index/pinky tip.
GRIP_IDX = {"l": [42, 46, 58], "r": [21, 25, 37]}


def add_model_args(ap):
    ap.add_argument("--model", default="models/instanthmr.onnx")
    ap.add_argument("--device", default="cpu", help="cpu | coreml")
    ap.add_argument("--detector-variant", default="nano")
    ap.add_argument("--detector-stride", type=int, default=1,
                    help="Detektor alle N Frames (1 = jeden Frame; 3 erzeugte Bbox-Sprünge)")
    ap.add_argument("--focal", type=float, default=None, help="Brennweite in px")


def _valid_repo(p):
    return (p / "instanthmr" / "__init__.py").is_file()


def locate_instanthmr():
    """Findet den InstantHMR-Repo-Ordner (enthält instanthmr/__init__.py) und setzt sys.path."""
    cands = []
    if os.environ.get("INSTANTHMR_DIR"):
        cands.append(Path(os.environ["INSTANTHMR_DIR"]).expanduser())
    if load_cfg().get("instanthmr_dir"):
        cands.append(Path(load_cfg()["instanthmr_dir"]))
    here = Path(__file__).resolve()
    cands += [Path.cwd(), here.parent, find_repo_root(),
              Path.home() / "Desktop" / "instanthmr", Path.home() / "instanthmr",
              Path.home() / "Documents" / "instanthmr"]
    found = next((c for c in cands if _valid_repo(c)), None)
    while found is None:
        if not sys.stdin.isatty():
            raise SystemExit("InstantHMR-Ordner nicht gefunden. Umgebungsvariable "
                             "INSTANTHMR_DIR setzen oder Skript interaktiv starten.")
        c = Path(clean_path(ask("Ordner des InstantHMR-Repos (enthält demo.py)", "")))
        if _valid_repo(c):
            found = c
        else:
            print(f"Kein instanthmr/__init__.py in: {c}")
    sys.path.insert(0, str(found))
    save_cfg(instanthmr_dir=str(found))
    return found


def interactive_model(args):
    dev = ask("InstantHMR-Device: cpu oder coreml", load_cfg().get("device", "cpu")).lower()
    args.device = dev if dev in ("cpu", "coreml") else "cpu"
    args.detector_stride = ask_int("Detector-Stride (1 = jeden Frame, 3 = jeden 3.)",
                                   load_cfg().get("detector_stride", 1), minimum=1)
    save_cfg(device=args.device, detector_stride=args.detector_stride)


def _get(o, key):
    return o.get(key) if isinstance(o, dict) else getattr(o, key, None)


def load_model(args):
    """Rückgabe: (infer(frame_bgr, ts_ms) -> Pose, meta_dict, close())"""
    repo = locate_instanthmr()
    model_path = Path(args.model).expanduser()
    if not model_path.is_absolute() and not model_path.exists():
        model_path = repo / model_path
    cls = None
    for mod in ("instanthmr", "instanthmr.pipeline", "instanthmr.inference",
                "instanthmr.pose_pipeline"):
        try:
            cls = getattr(importlib.import_module(mod), "PosePipeline", None)
        except ImportError:
            continue
        if cls:
            break
    if cls is None:
        raise SystemExit("PosePipeline nicht gefunden. grep -n PosePipeline demo.py")
    wanted = dict(onnx_path=str(model_path), device=args.device,
                  detector_variant=args.detector_variant,
                  detector_stride=args.detector_stride, max_persons=1, focal=args.focal)
    params = inspect.signature(cls.__init__).parameters
    has_kw = any(p.kind == p.VAR_KEYWORD for p in params.values())
    used = {k: v for k, v in wanted.items() if v is not None and (has_kw or k in params)}
    dropped = [k for k, v in wanted.items() if v is not None and k not in used]
    print("PosePipeline Argumente:", used, "| nicht unterstützt:", dropped)
    pipe = cls(**used)
    state = {"shape_logged": False}

    def infer(frame_bgr, ts_ms):
        h, w = frame_bgr.shape[:2]
        res = pipe.predict(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        det_ms = None
        if not isinstance(res, (list, tuple)):
            det_ms = _get(res, "detector_ms")          # 0 = Detektor in diesem Frame übersprungen
            persons = _get(res, "persons")
            res = persons if persons is not None else [res]
        if len(res) == 0:
            return empty_pose()
        p = res[0]                        # HMRPrediction
        j3, j2 = _get(p, "joints_3d_local"), _get(p, "joints_2d")
        if j3 is None or j2 is None:
            raise RuntimeError("joints_3d_local/joints_2d fehlen in HMRPrediction.")
        j3, j2 = np.asarray(j3, float), np.asarray(j2, float)
        if not state["shape_logged"]:
            print("joints_3d_local", j3.shape, "joints_2d", j2.shape,
                  "| joints_2d max", float(np.nanmax(j2)))
            state["shape_logged"] = True
        wh = np.array([w, h])
        img = j2[IDX] / wh                # Vollbild-Pixel -> normiert 0..1
        grip = np.stack([j2[GRIP_IDX["l"]].mean(axis=0) / wh,
                         j2[GRIP_IDX["r"]].mean(axis=0) / wh])
        conf = _get(p, "confidence")
        return Pose(True, j3[IDX].copy(), img, np.ones(len(JOINTS)),  # keine Sichtbarkeit vom Modell
                    grip=grip, grip_ok=np.ones(2, dtype=bool),
                    fresh=int(det_ms is not None and det_ms > 0),
                    conf=float(conf) if conf is not None else NAN)

    meta = dict(device=args.device, detector_variant=args.detector_variant,
                detector_stride=args.detector_stride, focal=args.focal,
                pipeline_kwargs_used=used, pipeline_kwargs_dropped=dropped,
                mhr_idx=MHR_IDX, grip_idx=GRIP_IDX, onnx=model_path.name, instanthmr_dir=str(repo),
                joints_3d_source="joints_3d_local", joints_2d_source="joints_2d (Vollbild-Pixel)",
                vis_note="InstantHMR liefert keine Sichtbarkeit, vis = 1.0 fix",
                fresh_note="fresh = FrameResult.detector_ms > 0; conf = Detektor-Konfidenz")
    return infer, meta, (lambda: None)
# =============================================================================
# MODEL END
# =============================================================================


# =============================================================================
# ENTRY START (in beiden Dateien byte-identisch)
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    add_model_args(ap)
    if len(sys.argv) == 1:                 # Start ohne Argumente (Run-Button): Abfrage
        args = ap.parse_args([])
        interactive_common(args)
        interactive_model(args)
        print(f"Ausgabe nach: {Path(args.out) if args.out else default_out_dir()}")
    else:
        args = ap.parse_args()
        if args.video is None and args.camera is None:
            ap.error("--video oder --camera angeben (oder ohne Argumente starten für die Abfrage)")
    infer, meta, close = load_model(args)
    try:
        run_pipeline(MODEL_NAME, infer, args, meta)
    finally:
        close()


if __name__ == "__main__":
    main()
# =============================================================================
# ENTRY END
# =============================================================================
