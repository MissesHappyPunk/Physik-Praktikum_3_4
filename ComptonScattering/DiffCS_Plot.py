import numpy as np
import matplotlib.pyplot as plt


"""
511 keV  -> 824.47 +/- 0.28
1275 keV -> 1993.33 +/- 0.67
(1275 - 511) / (1993.33 - 824.47) = 0.653285 keV / Kanal
"""

""" helper functions """

def gaussian(x, a, mean0, sigma):
    return a * np.exp(-((x - mean0) ** 2 / (2 * sigma ** 2)))


def load_spe_counts(filename):
    counts = []
    in_data_block = False
    channel_start = None
    channel_end = None

    with open(filename, "r", encoding="latin1") as f:
        for line in f:
            line = line.strip()

            if line.startswith("$DATA:"):
                in_data_block = True
                continue

            if in_data_block and channel_start is None:
                parts = line.split()
                channel_start = int(parts[0])
                channel_end = int(parts[1])
                continue

            if in_data_block:
                if line.startswith("$"):
                    break

                if line != "":
                    counts.append(float(line))

    if channel_start is None:
        raise ValueError(f"Kein $DATA:-Block gefunden in {filename}")

    counts = np.array(counts, dtype=float)
    channels = np.arange(channel_start, channel_start + len(counts))

    expected_length = channel_end - channel_start + 1
    if len(counts) != expected_length:
        print(f"Warnung bei {filename}:")
        print(f"  Erwartete Kanalzahl: {expected_length}")
        print(f"  Gelesene Kanalzahl:  {len(counts)}")

    return channels, counts


def subtract_background(signal_file, background_file, signal_time, background_time):
    channels_signal, counts_signal = load_spe_counts(signal_file)
    channels_bg, counts_bg = load_spe_counts(background_file)

    if not np.array_equal(channels_signal, channels_bg):
        raise ValueError(
            f"Kanäle stimmen nicht überein:\n"
            f"Signal-Datei:     {signal_file}\n"
            f"Background-Datei: {background_file}"
        )

    scale = signal_time / background_time
    counts_corrected = counts_signal - counts_bg * scale

    return channels_signal, counts_signal, counts_bg, counts_corrected


def rebin_counts(counts, binned):
    binned = int(binned)

    if binned < 1:
        raise ValueError("binned muss mindestens 1 sein")

    n_full = len(counts) // binned
    counts_trimmed = counts[:n_full * binned]

    return counts_trimmed.reshape(n_full, binned).sum(axis=1)


def rebin_channels(channels, binned):
    binned = int(binned)

    if binned < 1:
        raise ValueError("binned muss mindestens 1 sein")

    n_full = len(channels) // binned
    channels_trimmed = channels[:n_full * binned]

    return channels_trimmed.reshape(n_full, binned).mean(axis=1)


def peak_area_in_fwhm(x_axis, counts, center, sigma):
    half_width = sigma * FWHM / 2

    mask = (x_axis >= center - half_width) & (x_axis <= center + half_width)

    return np.sum(counts[mask])


def plot_corrected_spectrum(
    x_axis,
    counts,
    angle,
    min_x,
    max_x,
    center,
    height,
    sigma,
    energy_kev,
    ylim,
    savefile=None,
    show_half_height=False
):
    x_fit = np.linspace(min_x, max_x, 300)

    plt.bar(x_axis, counts, width=0.95 * binned, color="plum")
    plt.plot(x_fit, gaussian(x_fit, height, center, sigma), color="purple")

    plt.xlim(min_x + 5, max_x - 5)
    plt.ylim(0, ylim)

    plt.text(center + 1, ((height + ylim) / 2) + 2, rf"bin = {center}")
    plt.text(center + 1, ((height + ylim) / 2), rf"E'$_\gamma$ = {energy_kev} keV")

    plt.axvline(x=center, color="indigo", linestyle="--")

    if show_half_height:
        plt.axhline(y=height / 2, color="indigo", linestyle="--")

    plt.xlabel("Energy bin")
    plt.ylabel("Number of hits [counts]")
    plt.title(f"{angle}° ohne Background")

    area = peak_area_in_fwhm(x_axis, counts, center, sigma)
    print(f"{angle}°: Peakfläche im FWHM-Bereich = {area}")

    if savefile is not None:
        plt.savefig(savefile, dpi=300, bbox_inches="tight")

    plt.show()
    plt.clf()


def plot_total_spectrum(
    x_axis,
    counts_tot,
    angle,
    min_x,
    max_x,
    ylim,
    savefile=None
):
    plt.bar(x_axis, counts_tot, width=0.95 * binned, color="plum")

    plt.xlim(min_x + 5, max_x - 5)
    plt.ylim(0, ylim)

    plt.xlabel("Energy bin")
    plt.ylabel("Number of hits [counts]")
    plt.title(f"{angle}° mit Background")

    if savefile is not None:
        plt.savefig(savefile, dpi=300, bbox_inches="tight")

    plt.show()
    plt.clf()


""" Daten laden und Background abziehen """

binned = 1

ch_20, Cs_20_tot, Cs_20_BG_raw, Cs_20 = subtract_background(
    "DW20Grad_T 15minuten.Spe",
    "DW20Grad_B 10minutenBackground.Spe",
    signal_time=15,
    background_time=10
)

ch_30, Cs_30_tot, Cs_30_BG_raw, Cs_30 = subtract_background(
    "DW30Grad_T 15minuten.Spe",
    "DW30Grad_B 10minutenBackground.Spe",
    signal_time=15,
    background_time=10
)

ch_40, Cs_40_tot, Cs_40_BG_raw, Cs_40 = subtract_background(
    "DW40Grad_T 15minuten.Spe",
    "DW40Grad_B 10minutenBackground.Spe",
    signal_time=15,
    background_time=10
)

ch_60, Cs_60_tot, Cs_60_BG_raw, Cs_60 = subtract_background(
    "DW60Grad_T 15minuten.Spe",
    "DW60Grad_B 10minutenBackground.Spe",
    signal_time=15,
    background_time=10
)

ch_80, Cs_80_tot, Cs_80_BG_raw, Cs_80 = subtract_background(
    "DW80Grad_T 15minuten.Spe",
    "DW80Grad_B 10minutenBackground.Spe",
    signal_time=15,
    background_time=10
)

ch_110, Cs_110_tot, Cs_110_BG_raw, Cs_110 = subtract_background(
    "DW110Grad_T 40minuten.Spe",
    "DW110Grad_B 15minutenBackground.Spe",
    signal_time=40,
    background_time=15
)

ch_140, Cs_140_tot, Cs_140_BG_raw, Cs_140 = subtract_background(
    "DW140Grad_T 954minuten.Spe",
    "DW140Grad_B 20minutenBackground.Spe",
    signal_time=954,
    background_time=20
)


""" Rebinning """

x_20 = rebin_channels(ch_20, binned)
x_30 = rebin_channels(ch_30, binned)
x_40 = rebin_channels(ch_40, binned)
x_60 = rebin_channels(ch_60, binned)
x_80 = rebin_channels(ch_80, binned)
x_110 = rebin_channels(ch_110, binned)
x_140 = rebin_channels(ch_140, binned)

reduced_20_tot = rebin_counts(Cs_20_tot, binned)
reduced_30_tot = rebin_counts(Cs_30_tot, binned)
reduced_40_tot = rebin_counts(Cs_40_tot, binned)
reduced_60_tot = rebin_counts(Cs_60_tot, binned)
reduced_80_tot = rebin_counts(Cs_80_tot, binned)
reduced_110_tot = rebin_counts(Cs_110_tot, binned)
reduced_140_tot = rebin_counts(Cs_140_tot, binned)

reduced_20 = rebin_counts(Cs_20, binned)
reduced_30 = rebin_counts(Cs_30, binned)
reduced_40 = rebin_counts(Cs_40, binned)
reduced_60 = rebin_counts(Cs_60, binned)
reduced_80 = rebin_counts(Cs_80, binned)
reduced_110 = rebin_counts(Cs_110, binned)
reduced_140 = rebin_counts(Cs_140, binned)


""" Plotparameter """

FWHM = 2.355


# -------------20 degrees---------------

max_20 = 190
min_20 = 80
sigma_20 = 10
center_20 = 134
height_20 = 11
ylim_20 = 15

plot_corrected_spectrum(
    x_axis=x_20,
    counts=reduced_20,
    angle=20,
    min_x=min_20,
    max_x=max_20,
    center=center_20,
    height=height_20,
    sigma=sigma_20,
    energy_kev=595,
    ylim=ylim_20,
    savefile=None,
    show_half_height=True
)

plot_total_spectrum(
    x_axis=x_20,
    counts_tot=reduced_20_tot,
    angle=20,
    min_x=min_20,
    max_x=max_20,
    ylim=300,
    savefile=None
)


# -------------30 degrees---------------

max_30 = 160
min_30 = 95
sigma_30 = 11
height_30 = 25
center_30 = 127
ylim_30 = 40

plot_corrected_spectrum(
    x_axis=x_30,
    counts=reduced_30,
    angle=30,
    min_x=min_30,
    max_x=max_30,
    center=center_30,
    height=height_30,
    sigma=sigma_30,
    energy_kev=563,
    ylim=ylim_30,
    savefile=None
)

plot_total_spectrum(
    x_axis=x_30,
    counts_tot=reduced_30_tot,
    angle=30,
    min_x=min_30,
    max_x=max_30,
    ylim=150,
    savefile=None
)


# -------------40 degrees---------------

max_40 = 155
min_40 = 75
center_40 = 114
height_40 = 17
sigma_40 = 12
ylim_40 = 30

plot_corrected_spectrum(
    x_axis=x_40,
    counts=reduced_40,
    angle=40,
    min_x=min_40,
    max_x=max_40,
    center=center_40,
    height=height_40,
    sigma=sigma_40,
    energy_kev=502,
    ylim=ylim_40,
    savefile=None
)

plot_total_spectrum(
    x_axis=x_40,
    counts_tot=reduced_40_tot,
    angle=40,
    min_x=min_40,
    max_x=max_40,
    ylim=300,
    savefile=None
)


# -------------60 degrees---------------

max_60 = 145
min_60 = 35
center_60 = 91
height_60 = 23
sigma_60 = 18
ylim_60 = 30

plot_corrected_spectrum(
    x_axis=x_60,
    counts=reduced_60,
    angle=60,
    min_x=min_60,
    max_x=max_60,
    center=center_60,
    height=height_60,
    sigma=sigma_60,
    energy_kev=394,
    ylim=ylim_60,
    savefile=None
)

plot_total_spectrum(
    x_axis=x_60,
    counts_tot=reduced_60_tot,
    angle=60,
    min_x=min_60,
    max_x=max_60,
    ylim=300,
    savefile=None
)


# -------------80 degrees---------------

max_80 = 125
min_80 = 15
center_80 = 70
height_80 = 33
sigma_80 = 18
ylim_80 = 45

plot_corrected_spectrum(
    x_axis=x_80,
    counts=reduced_80,
    angle=80,
    min_x=min_80,
    max_x=max_80,
    center=center_80,
    height=height_80,
    sigma=sigma_80,
    energy_kev=295,
    ylim=ylim_80,
    savefile=None
)

plot_total_spectrum(
    x_axis=x_80,
    counts_tot=reduced_80_tot,
    angle=80,
    min_x=min_80,
    max_x=max_80,
    ylim=300,
    savefile=None
)


# -------------110 degrees---------------

max_110 = 110
min_110 = 5
center_110 = 56
height_110 = 15
sigma_110 = 20
ylim_110 = 30

plot_corrected_spectrum(
    x_axis=x_110,
    counts=reduced_110,
    angle=110,
    min_x=min_110,
    max_x=max_110,
    center=center_110,
    height=height_110,
    sigma=sigma_110,
    energy_kev=230,
    ylim=ylim_110,
    savefile=None
)

plot_total_spectrum(
    x_axis=x_110,
    counts_tot=reduced_110_tot,
    angle=110,
    min_x=min_110,
    max_x=max_110,
    ylim=300,
    savefile=None
)


# -------------140 degrees---------------

max_140 = 50
min_140 = -5
center_140 = 19
height_140 = 20
sigma_140 = 7
ylim_140 = 35

plot_corrected_spectrum(
    x_axis=x_140,
    counts=reduced_140,
    angle=140,
    min_x=min_140,
    max_x=max_140,
    center=center_140,
    height=height_140,
    sigma=sigma_140,
    energy_kev=56,
    ylim=ylim_140,
    savefile=None
)

plot_total_spectrum(
    x_axis=x_140,
    counts_tot=reduced_140_tot,
    angle=140,
    min_x=min_140,
    max_x=max_140,
    ylim=300,
    savefile=None
)