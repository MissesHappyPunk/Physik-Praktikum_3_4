import numpy as np
import matplotlib.pyplot as plt


# - * - coding: utf - 8 - * -

# ----------------------------


def load_spe_counts(filename):
    counts = []
    in_data_block = False
    skip_next_line = False

    with open(filename, "r", encoding="latin1") as f:
        for line in f:
            line = line.strip()

            if line.startswith("$DATA:"):
                in_data_block = True
                skip_next_line = True
                continue

            if in_data_block:
                # Die Zeile direkt nach $DATA: ist meistens z.B. "0 16383"
                if skip_next_line:
                    skip_next_line = False
                    continue

                if line.startswith("$"):
                    break

                if line != "":
                    counts.append(float(line))

    return np.array(counts, dtype=float)


new_data = load_spe_counts('Eichung1 Natrium.Spe')


def gaussian(x, a, mean0, sigma):
    return a * np.exp(-((x - mean0) ** 2 / (2 * sigma ** 2)))


FWHM = 2.355


# ============================================================
# Gesamtplot der Rohdaten, kein Binning
# ============================================================

array = [x for x in range(0, len(new_data))]

n, bins, patches = plt.hist(array, len(new_data), weights=new_data, color='plum')
plt.xlabel('Raw channel')
plt.ylabel('Number of hits [counts]')
plt.xlim(0, len(new_data) - 1)
plt.ylim(0, np.max(new_data) * 1.1)
plt.savefig('detector_calibration_raw.png')
plt.show()
plt.clf()


# ============================================================
# 1. Peak: 511 keV
# ============================================================

# Zentrum des ersten Peaks:
# Der 511-keV-Peak ist im Na-22-Spektrum der höchste Peak.
center_1 = np.argmax(new_data)

# Peakhöhe direkt aus den Rohdaten
height_1 = new_data[center_1]

# Halbmaximum
half_height_1 = height_1 / 2

# Linke Grenze bei halber Höhe suchen
left_1 = center_1
while left_1 > 0 and new_data[left_1] > half_height_1:
    left_1 = left_1 - 1

# Rechte Grenze bei halber Höhe suchen
right_1 = center_1
while right_1 < len(new_data) - 1 and new_data[right_1] > half_height_1:
    right_1 = right_1 + 1

# FWHM und sigma aus den Rohdaten
fwhm_1 = right_1 - left_1
sigma_1 = fwhm_1 / FWHM

# Plotbereich: ±3 sigma um das Peakzentrum
p_min1 = int(center_1 - 3 * sigma_1)
p_max1 = int(center_1 + 3 * sigma_1)

p_min1 = max(p_min1, 0)
p_max1 = min(p_max1, len(new_data))

diff1 = p_max1 - p_min1
peak_1 = new_data[p_min1:p_max1]
array = [x for x in range(p_min1, p_max1)]
weights_bin = peak_1

x_1 = np.linspace(p_min1, p_max1, diff1)

n, bins, patches = plt.hist(array, diff1 - 1, weights=peak_1, color='plum')
plt.plot(x_1, gaussian(x_1, height_1, center_1, sigma_1), color='purple')
plt.axvline(x=center_1, color='indigo', linestyle='--')
plt.xlim(p_min1, p_max1)
plt.ylim(0, np.max(peak_1) * 1.1)
plt.xlabel('Raw channel')
plt.ylabel('Number of hits [counts]')
plt.text(center_1 + 5, np.max(peak_1) * 0.95, r"b$_1$ = " + str(center_1))
plt.text(center_1 + 5, np.max(peak_1) * 0.88, r"E$_1$ = 511 keV")
plt.savefig('Na_first_peak_raw.png')
plt.show()
plt.clf()


# ============================================================
# 2. Peak: 1275 keV
# ============================================================

# Der zweite Kalibrationspeak muss rechts vom 511-keV-Peak liegen.
# Wir starten die Suche erst deutlich rechts vom ersten Peak.
search_start_2 = right_1 + 2 * fwhm_1

# Zentrum des zweiten Peaks:
# höchster Wert nach search_start_2
center_2 = search_start_2 + np.argmax(new_data[search_start_2:])

# Peakhöhe direkt aus den Rohdaten
height_2 = new_data[center_2]

# Halbmaximum
half_height_2 = height_2 / 2

# Linke Grenze bei halber Höhe suchen
left_2 = center_2
while left_2 > 0 and new_data[left_2] > half_height_2:
    left_2 = left_2 - 1

# Rechte Grenze bei halber Höhe suchen
right_2 = center_2
while right_2 < len(new_data) - 1 and new_data[right_2] > half_height_2:
    right_2 = right_2 + 1

# FWHM und sigma aus den Rohdaten
fwhm_2 = right_2 - left_2
sigma_2 = fwhm_2 / FWHM

# Plotbereich: ±3 sigma um das Peakzentrum
p_min1 = int(center_2 - 3 * sigma_2)
p_max1 = int(center_2 + 3 * sigma_2)

p_min1 = max(p_min1, 0)
p_max1 = min(p_max1, len(new_data))

diff1 = p_max1 - p_min1
peak_1 = new_data[p_min1:p_max1]
array = [x for x in range(p_min1, p_max1)]
weights_bin = peak_1

x_1 = np.linspace(p_min1, p_max1, diff1)

n, bins, patches = plt.hist(array, diff1 - 1, weights=peak_1, color='plum')
plt.plot(x_1, gaussian(x_1, height_2, center_2, sigma_2), color='purple')
plt.axvline(x=center_2, color='indigo', linestyle='--')
plt.xlim(p_min1, p_max1)
plt.ylim(0, np.max(peak_1) * 1.1)
plt.xlabel('Raw channel')
plt.ylabel('Number of hits [counts]')
plt.text(center_2 + 5, np.max(peak_1) * 0.90, r"b$_2$ = " + str(center_2))
plt.text(center_2 + 5, np.max(peak_1) * 0.82, r"E$_2$ = 1275 keV")
plt.savefig('Na_second_peak_raw.png')
plt.show()
plt.clf()


# ============================================================
# Energie-Kalibration
# ============================================================

"""
OHNE BINNING:

b1 und b2 sind jetzt Rohkanäle.
Sie werden oben aus den Rohdaten berechnet.

511 keV  -> b1
1275 keV -> b2
"""

b1 = center_1
b2 = center_2

E1 = 511
E2 = 1275

m = (E2 - E1) / (b2 - b1)
q = E1 - m * b1

print("b1 =", b1)
print("b2 =", b2)
print("m =", m)
print("q =", q)
print("E = m * channel + q")
print("CAL_CHANNEL_511 =", b1)
print("CAL_CHANNEL_1275 =", b2)