import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


FILENAME = "Eichung1 Natrium.Spe"
OUTDIR = Path("calibration_plots")


E_511 = 511.0       # keV, 22Na Annihilationslinie
E_1275 = 1274.6     # keV, 22Na Gammalinie

# Laut Versuchsanleitung: 22Na emittiert 1275 keV und 511 keV im Verhältnis 1 : 1.81
# also N_511 / N_1275 = 1.81
NA22_RATIO_511_TO_1275 = 1.81

REBIN_FACTOR_OVERVIEW = 25   # nur für den Übersichtsplot, nicht für die Eichung
SHOW_PLOTS = True
SAVE_PLOTS = True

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
                if skip_next_line:
                    skip_next_line = False
                    continue

                if line.startswith("$"):
                    break

                if line != "":
                    counts.append(float(line))

    if len(counts) == 0:
        raise ValueError("Keine Counts gefunden. Prüfe, ob die Datei wirklich eine .Spe-Datei ist.")

    return np.array(counts, dtype=float)


def load_spe_times(filename):
    """Liest optional live_time und real_time aus $MEAS_TIM: aus."""
    with open(filename, "r", encoding="latin1") as f:
        lines = [line.strip() for line in f]

    for i, line in enumerate(lines):
        if line.startswith("$MEAS_TIM:") and i + 1 < len(lines):
            values = lines[i + 1].split()
            if len(values) >= 2:
                return float(values[0]), float(values[1])

    return None, None


""" helper functions """

def gaussian(x, height, mean, sigma):
    return height * np.exp(-0.5 * ((x - mean) / sigma) ** 2)


def moving_average(y, window):
    window = int(window)
    if window % 2 == 0:
        window += 1
    return np.convolve(y, np.ones(window) / window, mode="same")


def rebin_counts(counts, factor):
    """Fasst Rohkanäle nur für die Darstellung zusammen."""
    starts = np.arange(0, len(counts), factor)
    rebinned = np.add.reduceat(counts, starts)
    ends = np.minimum(starts + factor, len(counts))
    centers = 0.5 * (starts + ends - 1)
    return centers, rebinned


def finish_plot(filename):
    plt.tight_layout()
    if SAVE_PLOTS:
        OUTDIR.mkdir(exist_ok=True)
        plt.savefig(OUTDIR / filename, dpi=200)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


# ============================================================
# Automatische Peaksuche
# ============================================================
def find_na22_peak_guesses(counts):
    """
    Liefert nur grobe Startwerte für die Fits.

    Der 511-keV-Peak ist beim 22Na-Spektrum normalerweise der stärkste Photopeak.
    Der 1275-keV-Peak wird danach in einem breiten Fenster um ca. E_1275/E_511
    grössere Kanäle gesucht. Die endgültigen Werte kommen aus dem Fit, nicht aus
    diesen Startwerten.
    """
    smooth = moving_average(counts, window=31)
    n = len(counts)

    # tiefe Kanäle können Rauschen/Schwellenartefakte enthalten
    start = max(20, int(0.005 * n))
    stop = int(0.30 * n)
    p511 = start + int(np.argmax(smooth[start:stop]))

    ratio = E_1275 / E_511
    lo = max(p511 + 50, int(p511 * ratio * 0.75))
    hi = min(n - 1, int(p511 * ratio * 1.25))
    p1275 = lo + int(np.argmax(smooth[lo:hi]))

    return p511, p1275


# ============================================================
# Gaussian + linearer Untergrund, nur mit numpy gefittet
# ============================================================
def model_and_jacobian(x, x0, theta):
    """
    Modell:
        y = H * exp(-(x-mu)^2/(2*sigma^2)) + b0 + b1*(x-x0)

    Fitparameter theta = [log(H), mu, log(sigma), b0, b1].
    log(H) und log(sigma) sorgen dafür, dass H und sigma positiv bleiben.
    """
    log_h, mu, log_sigma, b0, b1 = theta
    height = np.exp(log_h)
    sigma = np.exp(log_sigma)
    z = x - x0

    g = np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    y_model = height * g + b0 + b1 * z

    # analytische Ableitungen für Gauss-Newton-Least-Squares
    jac = np.empty((len(x), 5))
    jac[:, 0] = height * g
    jac[:, 1] = height * g * (x - mu) / sigma**2
    jac[:, 2] = height * g * (x - mu) ** 2 / sigma**2
    jac[:, 3] = 1.0
    jac[:, 4] = z

    return y_model, jac


def initial_peak_parameters(x, y, peak_guess, side_fraction=0.25):
    """
    Startwerte aus untergrundkorrigierten Momenten.

    Untergrund: linear aus den Randbereichen des ROI.
    Signal_i  = max(Counts_i - Untergrund_i, 0)
    mean      = Summe(x_i * Signal_i) / Summe(Signal_i)
    sigma     = sqrt(Summe((x_i - mean)^2 * Signal_i) / Summe(Signal_i))
    height    = max(Signal_i)
    """
    z = x - peak_guess
    side_n = max(4, int(side_fraction * len(x)))

    side_z = np.concatenate([z[:side_n], z[-side_n:]])
    side_y = np.concatenate([y[:side_n], y[-side_n:]])

    b1, b0 = np.polyfit(side_z, side_y, deg=1)
    bg = b0 + b1 * z
    signal = y - bg
    signal = np.where(signal > 0, signal, 0)

    area = np.sum(signal)
    if area <= 0:
        mean = float(peak_guess)
        sigma = max(3.0, len(x) / 10.0)
        height = max(np.max(y) - np.median(side_y), 1.0)
    else:
        mean = np.sum(x * signal) / area
        sigma = np.sqrt(np.sum((x - mean) ** 2 * signal) / area)
        height = max(np.max(signal), 1.0)

    sigma = max(sigma, 3.0)
    return np.array([np.log(height), mean, np.log(sigma), b0, b1], dtype=float)


def fit_peak(counts, peak_guess, half_width=None, max_iter=100):
    """
    Fit eines Photopeaks mit Gauss + linearem Untergrund.

    Die Unsicherheit der einzelnen Kanäle wird als sqrt(N) angenommen,
    also Poisson-Statistik. Minimiert wird näherungsweise:
        chi^2 = Summe_i ((N_i - Modell_i)^2 / N_i)

    Keine Fitparameter werden von Hand gesetzt: mean, sigma, height und Fläche
    kommen aus dem Fit. Das ROI wird automatisch aus dem Peak-Startwert gewählt.
    """
    peak_guess = int(round(peak_guess))
    n = len(counts)

    if half_width is None:
        # automatische ROI-Breite: breit genug für NaI-Peaks, aber nicht das ganze Spektrum
        half_width = int(max(60, min(350, 0.10 * peak_guess)))

    lo = max(0, peak_guess - half_width)
    hi = min(n, peak_guess + half_width + 1)
    x = np.arange(lo, hi, dtype=float)
    y = counts[lo:hi].astype(float)
    x0 = float(peak_guess)

    theta = initial_peak_parameters(x, y, peak_guess)
    y_err = np.sqrt(np.maximum(y, 1.0))

    chi2_old = np.inf
    damping = 1e-3

    for _ in range(max_iter):
        y_model, jac = model_and_jacobian(x, x0, theta)
        residual = (y - y_model) / y_err
        chi2 = np.sum(residual**2)

        # gewichtete Normalgleichung: (J^T W J) delta = J^T W (y - model)
        a = jac / y_err[:, None]
        b = (y - y_model) / y_err
        lhs = a.T @ a
        rhs = a.T @ b

        try:
            delta = np.linalg.solve(lhs + damping * np.diag(np.diag(lhs) + 1e-12), rhs)
        except np.linalg.LinAlgError:
            break

        # verhindert zu grosse Schritte bei schwierigen Spektren
        delta[0] = np.clip(delta[0], -1.0, 1.0)     # log(height)
        delta[2] = np.clip(delta[2], -0.5, 0.5)     # log(sigma)

        trial = theta + delta
        trial_sigma = np.exp(trial[2])
        if trial_sigma < 1.0 or trial_sigma > half_width:
            trial[2] = theta[2]

        y_trial, _ = model_and_jacobian(x, x0, trial)
        chi2_trial = np.sum(((y - y_trial) / y_err) ** 2)

        if chi2_trial < chi2:
            theta = trial
            damping = max(damping / 3.0, 1e-9)
            if abs(chi2_old - chi2_trial) < 1e-8:
                break
            chi2_old = chi2_trial
        else:
            damping *= 10.0

    y_fit, jac = model_and_jacobian(x, x0, theta)
    log_h, mean, log_sigma, b0, b1 = theta
    height = np.exp(log_h)
    sigma = np.exp(log_sigma)

    # Fläche unter der Gausskurve: A = H * sigma * sqrt(2*pi)
    area = height * sigma * np.sqrt(2.0 * np.pi)

    dof = max(1, len(x) - len(theta))
    chi2_red = np.sum(((y - y_fit) / y_err) ** 2) / dof

    # Parameterunsicherheiten aus Kovarianzmatrix, näherungsweise
    try:
        weighted_jac = jac / y_err[:, None]
        cov = np.linalg.inv(weighted_jac.T @ weighted_jac) * chi2_red
        parameter_unc = np.sqrt(np.diag(cov))
        mean_unc = parameter_unc[1]
        sigma_unc = sigma * parameter_unc[2]    # weil log(sigma) gefittet wurde
    except np.linalg.LinAlgError:
        mean_unc = np.nan
        sigma_unc = np.nan

    return {
        "lo": lo,
        "hi": hi,
        "x": x,
        "y": y,
        "x0": x0,
        "height": height,
        "mean": mean,
        "mean_unc": mean_unc,
        "sigma": sigma,
        "sigma_unc": sigma_unc,
        "area": area,
        "area_unc": np.sqrt(max(area, 1.0)),  # Poisson-Näherung für die Peakfläche
        "b0": b0,
        "b1": b1,
        "background": b0 + b1 * (x - x0),
        "fit": y_fit,
        "chi2_red": chi2_red,
    }


# ============================================================
# Eichung und Detektoransprechen
# ============================================================
def energy_calibration(peak_511, peak_1275):
    """
    Lineare Eichung E = m * Kanal + c mit den zwei 22Na-Peaks.
    """
    ch1 = peak_511["mean"]
    ch2 = peak_1275["mean"]

    m = (E_1275 - E_511) / (ch2 - ch1)
    c = E_511 - m * ch1
    return m, c


def detector_response_exponent(peak_511, peak_1275):
    """
    epsilon(E) proportional E^(-a)

    A_511/A_1275 = (N_511/N_1275) * (epsilon_511/epsilon_1275)
                 = 1.81 * (E_1275/E_511)^a

    daher:
        a = ln((A_511/A_1275)/1.81) / ln(E_1275/E_511)
    """
    area_ratio = peak_511["area"] / peak_1275["area"]
    a = np.log(area_ratio / NA22_RATIO_511_TO_1275) / np.log(E_1275 / E_511)

    rel_ratio_unc = np.sqrt(
        (peak_511["area_unc"] / peak_511["area"]) ** 2
        + (peak_1275["area_unc"] / peak_1275["area"]) ** 2
    )
    a_unc = rel_ratio_unc / abs(np.log(E_1275 / E_511))

    return a, a_unc, area_ratio


# ============================================================
# Plots
# ============================================================
def plot_overview(counts, m=None, c=None):
    x, y = rebin_counts(counts, REBIN_FACTOR_OVERVIEW)

    plt.figure(figsize=(10, 5))
    plt.step(x, y, where="mid", color="plum")
    plt.xlabel("Rohkanal")
    plt.ylabel(f"Hits pro {REBIN_FACTOR_OVERVIEW} Kanäle")
    plt.title("22Na-Eichspektrum aus .Spe-Datei")

    nonzero = np.where(y > 0)[0]
    if len(nonzero) > 0:
        plt.xlim(0, min(x[nonzero[-1]] * 1.05, x[-1]))
    finish_plot("overview_channels.png")

    if m is not None and c is not None:
        energy = m * x + c
        plt.figure(figsize=(10, 5))
        plt.step(energy, y, where="mid", color="plum")
        plt.xlabel("Energie [keV]")
        plt.ylabel(f"Hits pro {REBIN_FACTOR_OVERVIEW} Kanäle")
        plt.title("22Na-Eichspektrum mit berechneter Energieachse")
        if len(nonzero) > 0:
            plt.xlim(max(0, energy[0]), energy[nonzero[-1]] * 1.05)
        finish_plot("overview_energy.png")


def plot_peak(peak, energy_kev, filename):
    x = peak["x"]
    y = peak["y"]

    plt.figure(figsize=(8, 5))
    plt.bar(x, y, width=1.0, color="plum", label="Rohdaten")
    plt.plot(x, peak["background"], color="grey", linestyle="--", label="linearer Untergrund")
    plt.plot(x, peak["fit"], color="purple", label="Gauss + Untergrund")
    plt.axvline(peak["mean"], color="indigo", linestyle="--",
                label=f"mean = {peak['mean']:.2f} Kanal")

    plt.xlabel("Rohkanal")
    plt.ylabel("Hits pro Kanal")
    plt.title(f"{energy_kev:.1f} keV-Photopeak")
    plt.legend()

    text = (
        f"A = {peak['area']:.0f} Hits\n"
        f"H = {peak['height']:.1f} Hits/Kanal\n"
        f"mean = {peak['mean']:.2f} ± {peak['mean_unc']:.2f}\n"
        f"sigma = {peak['sigma']:.2f} ± {peak['sigma_unc']:.2f}\n"
        f"chi²_red = {peak['chi2_red']:.2f}"
    )
    plt.text(0.03, 0.95, text, transform=plt.gca().transAxes,
             va="top", bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))

    finish_plot(filename)


def plot_energy_calibration(peak_511, peak_1275, m, c):
    channels = np.array([peak_511["mean"], peak_1275["mean"]])
    energies = np.array([E_511, E_1275])

    x_line = np.linspace(min(channels) * 0.9, max(channels) * 1.1, 200)
    y_line = m * x_line + c

    plt.figure(figsize=(7, 5))
    plt.plot(channels, energies, "o", color="purple", label="Peak-Mittelwerte")
    plt.plot(x_line, y_line, color="indigo", label=f"E = {m:.6f} K {c:+.2f}")
    plt.xlabel("Rohkanal K")
    plt.ylabel("Energie [keV]")
    plt.title("Lineare Energie-Eichung")
    plt.legend()
    finish_plot("energy_calibration.png")


# ============================================================
# Hauptprogramm
# ============================================================
def main(filename=FILENAME):
    counts = load_spe_counts(filename)
    live_time, real_time = load_spe_times(filename)

    print(f"Datei: {filename}")
    print(f"Rohkanäle: {len(counts)}")
    print(f"Gesamthits: {np.sum(counts):.0f}")
    if live_time is not None and real_time is not None:
        print(f"Messzeit: live_time = {live_time:.1f} s, real_time = {real_time:.1f} s")

    guess_511, guess_1275 = find_na22_peak_guesses(counts)
    print("\nAutomatisch gefundene Startwerte:")
    print(f"511 keV:  Kanal ca. {guess_511}")
    print(f"1275 keV: Kanal ca. {guess_1275}")

    peak_511 = fit_peak(counts, guess_511)
    peak_1275 = fit_peak(counts, guess_1275)

    print("\nGefittete Peaks:")
    for name, peak in [("511 keV", peak_511), ("1275 keV", peak_1275)]:
        print(
            f"{name}: ROI=[{peak['lo']}, {peak['hi']}), "
            f"A={peak['area']:.0f} Hits, "
            f"H={peak['height']:.1f}, "
            f"mean={peak['mean']:.2f}±{peak['mean_unc']:.2f}, "
            f"sigma={peak['sigma']:.2f}±{peak['sigma_unc']:.2f}, "
            f"chi²_red={peak['chi2_red']:.2f}"
        )

    m, c = energy_calibration(peak_511, peak_1275)
    print("\nEnergie-Eichung:")
    print(f"E(K) = m*K + c")
    print(f"m = {m:.6f} keV/Kanal")
    print(f"c = {c:.3f} keV")
    print(f"Kontrolle: E(511-Peak)  = {m * peak_511['mean'] + c:.2f} keV")
    print(f"Kontrolle: E(1275-Peak) = {m * peak_1275['mean'] + c:.2f} keV")

    a, a_unc, area_ratio = detector_response_exponent(peak_511, peak_1275)
    print("\nDetektor-Ansprechwahrscheinlichkeit:")
    print(f"A_511/A_1275 = {area_ratio:.3f}")
    print(f"a aus epsilon(E) proportional E^(-a): a = {a:.3f} ± {a_unc:.3f}")

    plot_overview(counts, m=m, c=c)
    plot_peak(peak_511, E_511, "peak_511keV.png")
    plot_peak(peak_1275, E_1275, "peak_1275keV.png")
    plot_energy_calibration(peak_511, peak_1275, m, c)


if __name__ == "__main__":
    main()
