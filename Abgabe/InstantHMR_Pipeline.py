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


class Stretch3D:
    """
    Banddehnung aus den 3D-Koordinaten, parallel zur 2D-Berechnung (nur CSV und Meta).

    Länge d = Abstand der 3D-Griffpunkte (grip_3d: korrigiertes Handgelenk + Griffversatz, Tiefe wie das
    Handgelenk) in m. Gültig nur bei erkanntem Band (wie 2D) und vorhandener Bildskala s, sonst NaN.
    Eigene Startlänge d0: Median im selben Kalibrierfenster wie L0 (erste calib_frames Frames) oder Taste c.
    Die 2D-Startlänge wird nicht verwendet. Glättung wie 2D (EMA, SMOOTH_ALPHA).
    """

    def __init__(self, calib_frames=30):
        self.calib_frames = calib_frames
        self.n = 0
        self.buf = []
        self.l0 = NAN      # Startlänge d0 in m
        self.l0_cv = NAN
        self.ema = Ema(SMOOTH_ALPHA, 1)

    def update(self, g, valid, calibrate_now=False):
        """g: (2, 3) Griffpunkte in m. Rückgabe: geglättete 3D-Länge in m."""
        self.n += 1
        d = float(np.linalg.norm(g[1] - g[0])) if valid else NAN
        ds = self.ema([d])[0]
        if np.isfinite(ds) and self.n <= self.calib_frames:
            self.buf.append(ds)
        if self.calib_frames and self.n == self.calib_frames:
            if len(self.buf) >= 5 and np.median(self.buf) > 0:
                self.l0 = float(np.median(self.buf))
                self.l0_cv = float(np.std(self.buf) / self.l0)
            else:
                print("3D-Startlänge nicht bestimmt (zu wenige Frames mit Band und Skala). Neu messen: Taste c.")
        if calibrate_now and np.isfinite(ds) and ds > 0:
            self.l0, self.l0_cv = float(ds), NAN
        return ds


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
    h += ["band_len_3d_m", "band_ref_len_3d_m", "stretch_3d_pct", "band_force_3d_n"]   # aus 3D-Koordinaten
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
WHITE, BLACK, LINE = (255, 255, 255), (0, 0, 0), (210, 210, 210)


def _txt(img, s, org, scale=0.6, color=(255, 255, 255), th=1):
    th = max(1, int(round(th)))
    d = 1 if th < 3 else 2
    # Rand mit gleicher Strichstärke in 8 Richtungen (dickerer Rand hat in OpenCV 5 eine andere Zeichenbreite
    # und läge versetzt unter dem Text)
    for dx, dy in ((-d, -d), (-d, 0), (-d, d), (0, -d), (0, d), (d, -d), (d, 0), (d, d)):
        cv2.putText(img, s, (org[0] + dx, org[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def draw_overlay(frame, pose, ang_sm, band, u):
    """Im Videobild: Skelett, Gelenkwinkel, Bandlinie und Band-Korridor. u: Schrift- und Linienfaktor."""
    h, w = frame.shape[:2]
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


# ---------------------------------------------------------------- HUD-Fenster: Video links, Werte und Kurve rechts
VIDEO_MAX_W, VIDEO_MAX_H = 640, 760   # Anzeigegrösse des Videos
VIDEO_MIN_W = 420                     # Mindestbreite der linken Spalte
FOOT_H = 40                           # Fusszeile unter dem Video
INFO_W, VAL_W = 430, 450              # Breite Eingabeparameter und Messwerte
TOP_H = 300                           # Höhe der oberen Felder rechts
PLOT_SECONDS = 10.0                   # Zeitfenster der Kurve
FORCE_STEPS_N, MOMENT_STEPS_NM = (10, 20, 50, 100), (5, 10, 20, 50)   # mögliche Teilungen der Achsen
AXIS_DIV_MIN, AXIS_DIV_MAX = 8, 10    # Anzahl Intervalle, für beide Achsen gleich (gemeinsame Hilfslinien)
PC_FORCE, PC_BAND, PC_ARM, PC_TOTAL = (40, 40, 220), (0, 140, 240), (200, 120, 0), (50, 150, 50)   # BGR
MODEL_LABELS = {"mediapipe": "MediaPipe", "instanthmr": "InstantHMR"}
LEGEND = ((CYAN, "Blau: Banderkennung"), (MAGENTA, "Magenta: Bandlänge"),
          (GREEN, "Grün: Segmente"), (YELLOW, "Gelb: Winkel"))


def _mean2(a, b):
    v = [x for x in (a, b) if np.isfinite(x)]
    return float(np.mean(v)) if v else NAN


def _put(img, s, org, scale=0.55, th=1, color=BLACK, right=False):
    if right:
        org = (org[0] - cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, th)[0][0], org[1])
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def _fit(s, width, scale, th=1):
    """Kürzt Text mit '...' auf die verfügbare Breite."""
    if cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, th)[0][0] <= width:
        return s
    while s and cv2.getTextSize(s + "...", cv2.FONT_HERSHEY_SIMPLEX, scale, th)[0][0] > width:
        s = s[:-1]
    return s + "..."


def _val(v, fmt, unit=""):
    return f"{v:{fmt}}{unit}" if np.isfinite(v) else "-"


class Hud:
    """Festes Layout auf weissem Grund. Alle Felder sind ab dem ersten Frame sichtbar; fehlende Werte stehen als '-',
    die Kurve bleibt leer. params: Liste (Name, Wert) der Eingabeparameter."""

    def __init__(self, frame_w, frame_h, n_win, seconds, params):
        self.k = min(1.0, VIDEO_MAX_W / frame_w, VIDEO_MAX_H / frame_h)
        self.vw, self.vh = int(round(frame_w * self.k)), int(round(frame_h * self.k))
        self.left = max(self.vw, VIDEO_MIN_W)
        self.h = max(self.vh + FOOT_H, 640)
        self.w = self.left + INFO_W + VAL_W
        self.w += self.w % 2                   # gerade Kantenlängen für den Videocodec
        self.h += self.h % 2
        self.u = max(1.0, 0.75 / self.k)       # Schrift- und Linienfaktor im Videobild
        self.params = params
        self.n, self.sec = max(int(n_win), 10), seconds
        self.f, self.b, self.a, self.t = [], [], [], []   # Kraft, Moment Band, Moment Arm, Moment gesamt
        self.fpeak, self.mpeak = 0.0, 0.0      # grösste Werte seit Start, die Achsen werden nie wieder kleiner

    def push(self, force, m_band, m_arm, m_tot):
        for buf, v in ((self.f, force), (self.b, m_band), (self.a, m_arm), (self.t, m_tot)):
            buf.append(float(v) if np.isfinite(v) else NAN)
            del buf[:-self.n]
        if np.isfinite(self.f).any():
            self.fpeak = max(self.fpeak, float(np.nanmax(self.f)))
        allm = self.b + self.a + self.t
        if np.isfinite(allm).any():
            self.mpeak = max(self.mpeak, float(np.nanmax(allm)))

    def _axes(self):
        """Gibt (Anzahl Intervalle, Schritt Kraft, Schritt Moment) zurück. Beginn: 0 bis 80 N und 0 bis 40 Nm."""
        step = lambda peak, steps: next((v for v in steps if v * AXIS_DIV_MAX >= peak), steps[-1])
        sf, sm = step(self.fpeak, FORCE_STEPS_N), step(self.mpeak, MOMENT_STEPS_NM)
        n = max(AXIS_DIV_MIN, int(np.ceil(self.fpeak / sf)), int(np.ceil(self.mpeak / sm)))
        return n, sf, sm

    def compose(self, frame, info):
        img = np.full((self.h, self.w, 3), 255, np.uint8)
        vid = cv2.resize(frame, (self.vw, self.vh), interpolation=cv2.INTER_AREA) if self.k < 1 else frame
        x = (self.left - self.vw) // 2
        img[:self.vh, x:x + self.vw] = vid
        self._legend(img)
        _put(img, f"frame {info['frame']}    {info['infer_ms']:.0f} ms    {info['fps']:.0f} fps", (12, self.h - 14), 0.55)
        self._params(img, self.left, info["status"])
        self._values(img, self.left + INFO_W, info)
        self._plot(img, self.left, TOP_H, self.w - self.left, self.h - TOP_H)
        return img

    def _legend(self, img):
        cv2.rectangle(img, (0, 0), (225, 100), WHITE, -1)
        for i, (col, text) in enumerate(LEGEND):
            y = 22 + 23 * i
            cv2.rectangle(img, (8, y - 11), (20, y + 1), col, -1)
            cv2.rectangle(img, (8, y - 11), (20, y + 1), BLACK, 1)
            _put(img, text, (28, y), 0.5)

    def _params(self, img, x, status):
        y = 44
        for name, value in self.params:
            _put(img, f"{name}:", (x + 20, y), 0.55)
            scale = 0.6                      # lange Dateinamen zuerst verkleinern, erst dann kürzen
            while scale > 0.46 and cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] > INFO_W - 175:
                scale -= 0.02
            _put(img, _fit(value, INFO_W - 175, scale, 2), (x + 165, y), scale, 2)
            y += 38
        cv2.line(img, (x + 20, y - 10), (x + INFO_W - 20, y - 10), LINE, 1)
        _put(img, "Status:", (x + 20, y + 22), 0.55)
        _put(img, _fit(status, INFO_W - 110, 0.55), (x + 95, y + 22), 0.55)

    def _values(self, img, x, info):
        _put(img, "Dehnung", (x + 10, 44), 0.8, 2)
        _put(img, _val(info["pct"], "+.1f", " %"), (x + VAL_W - 20, 44), 0.95, 2, right=True)
        _put(img, "Kraft", (x + 10, 86), 0.8, 2)
        _put(img, _val(info["force_n"], ".0f", " N"), (x + VAL_W - 20, 86), 0.95, 2, right=True)
        cl, cr = x + VAL_W - 120, x + VAL_W - 20     # rechte Kanten der Spalten L und R
        cv2.line(img, (x + 10, 104), (x + VAL_W - 20, 104), LINE, 1)
        _put(img, "Moment [Nm]", (x + 10, 130), 0.55)
        _put(img, "L", (cl, 130), 0.6, 2, right=True)
        _put(img, "R", (cr, 130), 0.6, 2, right=True)
        for i, (name, key) in enumerate((("Band", "moments"), ("Arm", "grav"), ("Gesamt", "total"))):
            y = 162 + 30 * i
            _put(img, name, (x + 10, y), 0.65)
            for col, v in zip((cl, cr), info[key]):
                _put(img, _val(v, ".1f"), (col, y), 0.65, 1, right=True)
        cv2.line(img, (x + 10, 238), (x + VAL_W - 20, 238), LINE, 1)
        _put(img, "Rep", (x + 10, 272), 0.8, 2)
        _put(img, str(info["rep"]), (x + VAL_W - 20, 272), 0.95, 2, right=True)

    def _xy(self, k, v, vmax, n, x0, x1, y0, y1):
        dx = (x1 - x0) / max(self.n - 1, 1)
        return int(round(x1 - (n - 1 - k) * dx)), int(round(y1 - min(max(v, 0.0), vmax) / vmax * (y1 - y0)))

    def _plot(self, img, px, py, pw, ph):
        x0, x1 = px + 60, px + pw - 55
        y0, y1 = py + 80, py + ph - 62
        ndiv, sf, sm = self._axes()
        fmax, mmax = ndiv * sf, ndiv * sm
        series = ((self.f, "Kraft [N]", PC_FORCE, fmax), (self.b, "Band [Nm]", PC_BAND, mmax),
                  (self.a, "Arm [Nm]", PC_ARM, mmax), (self.t, "Gesamt [Nm]", PC_TOTAL, mmax))
        cv2.line(img, (px + 20, py + 4), (px + pw - 20, py + 4), LINE, 1)
        x = x0
        for _, name, col, _ in series:
            cv2.line(img, (x, py + 30), (x + 24, py + 30), col, 2, cv2.LINE_AA)
            _put(img, name, (x + 32, py + 35), 0.55)
            x += 60 + cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
        _put(img, "N", (x0 - 10, y0 - 16), 0.55, right=True)
        _put(img, "Nm", (x1 + 10, y0 - 16), 0.55)
        for k in range(ndiv + 1):                       # waagrechte Hilfslinien, gelten für beide Achsen
            y = int(round(y1 - (y1 - y0) * k / ndiv))
            cv2.line(img, (x0, y), (x1, y), BLACK if k == 0 else LINE, 1)
            _put(img, f"{k * sf:.0f}", (x0 - 10, y + 5), 0.5, right=True)
            _put(img, f"{k * sm:.0f}", (x1 + 10, y + 5), 0.5)
        ticks = int(round(self.sec / 5))                # senkrechte Hilfslinien alle 5 s
        for k in range(ticks + 1):
            x = int(round(x1 - (x1 - x0) * k / max(ticks, 1)))
            cv2.line(img, (x, y0), (x, y1), LINE, 1)
            label = "jetzt" if k == 0 else f"-{5 * k} s"
            shift = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
            shift = shift if k == 0 else 0 if k == ticks else shift // 2
            _put(img, label, (x - shift, y1 + 22), 0.5)
        note = "Momente: Mittelwert L+R"
        _put(img, note, ((x0 + x1) // 2 - cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] // 2, y1 + 48), 0.5)
        L = len(self.f)
        for buf, _, col, vmax in reversed(series):      # Kraft zuletzt, liegt oben
            run = []
            for k, v in enumerate(buf + [NAN]):
                if np.isfinite(v):
                    run.append(self._xy(k, v, vmax, L, x0, x1, y0, y1))
                    continue
                if len(run) > 1:
                    cv2.polylines(img, [np.array(run, np.int32)], False, col, 1, cv2.LINE_AA)
                run = []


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
    """Ausgabeordner neben dem Skript: output_MediaPipe bzw. output_InstantHMR."""
    return Path(__file__).resolve().parent / f"output_{MODEL_LABELS.get(MODEL_NAME, MODEL_NAME)}"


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
    args.record_hud = ask_yes_no("HUD als Video aufzeichnen und speichern", cfg.get("record_hud", False))
    save_cfg(record_hud=args.record_hud)
    if band:
        print("Band: erste 30 Frames Startposition halten, Band gerade und ungedehnt "
              "(Startlänge L0 = freie Länge). Neu messen: Taste c im Fenster.")
    save_cfg(exercise=args.exercise, subject=args.subject, band=band)


# ---------------------------------------------------------------- Hauptschleife
def add_common_args(p):
    s = p.add_mutually_exclusive_group(required=False)
    s.add_argument("--video", help="Pfad zu .mov/.mp4")
    s.add_argument("--camera", type=int, help="Kamera-Index (0, 1, ...)")
    p.add_argument("--out", default=None, help="Ausgabeordner (Standard: output_<Pipeline> neben dem Skript)")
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
    p.add_argument("--record-hud", action="store_true", help="HUD als Video im Ausgabeordner speichern")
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
    band3d = Stretch3D(args.calib_frames)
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
    params = [("Pipeline", MODEL_LABELS.get(model_name, model_name)),
              ("Eingabevideo", Path(args.video).name if is_video else f"Live-Kamera {args.camera}"),
              ("Anzahl Stränge", "ohne Band" if args.no_band else str(args.band_strands)),
              ("Körpergewicht", f"{args.body_kg:g} kg" if args.body_kg > 0 else "nicht angegeben")]
    hud = Hud(W, H, round(PLOT_SECONDS * src_fps), PLOT_SECONDS, params)
    started = False                          # Messwerte erst ab der ersten gültigen Bandkraft anzeigen
    writer, written, video_path = None, 0, outdir / f"{stem}_hud.mp4"
    if args.record_hud:
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (hud.w, hud.h))
        if not writer.isOpened():
            print("ACHTUNG: HUD-Video kann nicht geschrieben werden (Codec mp4v). Aufzeichnung aus.")
            writer = None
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
            calib_now, calib = calib, False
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

            # 3D-Dehnung (nur CSV): ohne Skala hätte grip_3d keinen Griffversatz, daher dann ungültig
            valid_3d = bool(b["present"]) and corrector.m is not None and np.isfinite(corrector.s)
            len_3d = band3d.update(g3, valid_3d, calib_now)
            rest_3d = args.band_rest_m if args.band_rest_m > 0 else band3d.l0
            pct_3d = (len_3d / rest_3d - 1.0) * 100.0 if rest_3d > 0 else NAN
            force_3d = band_force_n(len_3d, rest_3d, args.band_strands)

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
            row += [len_3d, rest_3d, pct_3d, force_3d]
            rec.write(row)
            rec.write_seg([frame_idx, ts] + dev + depth_on)

            if not args.no_show or writer is not None:
                if args.no_band:
                    status = "ohne Band"
                elif not b["present"]:
                    status = "Band nicht erkannt"
                elif not np.isfinite(band.l0):
                    status = "Band gerade, ungedehnt halten"
                elif not np.isfinite(s_px):
                    status = "Skala fehlt"
                else:
                    status = "Messung läuft"
                started = started or args.no_band or bool(np.isfinite(force_n))
                shown = loads if started else [NAN] * len(loads)
                pct_hud = (abs_pct if np.isfinite(abs_pct) else pct) if started and b["present"] else NAN
                draw_overlay(frame, pose, sm, b, hud.u)
                hud.push(force_n, _mean2(shown[2], shown[3]), _mean2(shown[4], shown[5]), _mean2(shown[6], shown[7]))
                view = hud.compose(frame, dict(pct=pct_hud, force_n=force_n, moments=shown[2:4], grav=shown[4:6],
                                               total=shown[6:8], status=status, rep=rep, frame=frame_idx,
                                               infer_ms=infer_ms, fps=fps_s))
                if writer is not None:
                    # Video-Datei: ein HUD-Bild je Frame. Live-Kamera: Bilder wiederholen, damit die Zeit stimmt.
                    target = written + 1 if is_video else int(ts / 1000.0 * src_fps) + 1
                    while written < target:
                        writer.write(view)
                        written += 1
            if not args.no_show:
                cv2.imshow(model_name, view)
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
        if writer is not None:
            writer.release()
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
            band_ref_len_3d_m=float(band3d.l0) if np.isfinite(band3d.l0) else None,
            band_l0_3d_cv=float(band3d.l0_cv) if np.isfinite(band3d.l0_cv) else None,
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
        meta["hud_video"] = video_path.name if writer is not None else None
        meta.update(meta_extra or {})
        rec.close(meta)
        print_segment_report(report)
        print_depth_report(depth_report)
        print_scale_report(scale_report)
        print(f"CSV   : {rec.csv_path}\nSegDev: {rec.seg_path}\nMeta  : {rec.meta_path}")
        if writer is not None:
            print(f"Video : {video_path}")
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
