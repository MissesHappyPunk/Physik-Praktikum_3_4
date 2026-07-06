import numpy as np
from uncertainties import ufloat
from uncertainties.umath import *
from uncertainties import unumpy

""" helper functions """
def mean_uarray(arr):
    return sum(arr) / len(arr)

def print_formatted(arr, scale=1.0):
    for value in arr:
        print(f" {value.nominal_value*scale:.3f} +/- {value.std_dev*scale:.3f}")

""" Daten """
N = 127  #[] Windungszahl
durchmesser_spule = ufloat(0.02004, 0.0001)  #[m] Durchmesser D von Spule + Durchmesser d von Draht
U = ufloat(2.06, 0.01)  #[V] Spannung U
lambda_y = 585.249e-9  #[m] Wellenlänge gelb
lambda_bg = 540.056e-9  #[m] Wellenlänge blau-grün
n_y = 1.5146  #[] Brechungsindex gelb
n_bg = 1.5171  #[] Brechungsindex blau-grün
dn_dlambda_y = -48947  #[1/m]
dn_dlambda_bg = -61863  #[1/m]
S = ufloat(0.240,0.001)  #[m] Distanz S von Teleskop zu Mikrometerschraube ## 231 und 0.5
dicke_lummerplatte = ufloat(0.003213,0.000001)  #[m] Dicke Lummerplatte
c = 299800000  #[m/s]
h = 6.62607015e-34  #[Js]  ## 4.135E-15
mub = 9.2740100783e-24  #[J/T] Bohrsches Magneton mü_B

y_B = (U * 2) / (N * durchmesser_spule**2 * np.pi**2 * 50)
bg_B = (U * 2) / (N * durchmesser_spule**2 * np.pi**2 * 50)

y_theta = unumpy.uarray([1.026526e-02, 1.721705e-02, 2.216824e-02, 2.625959e-02],
                      [0.962e-04,   1.003e-04,   1.045e-04,   1.085e-04])


bg_theta = unumpy.uarray([1.028089e-02, 1.674843e-02, 2.146025e-02, 2.529669e-02],
                      [0.962e-04,   1.000e-04,   1.038e-04,   1.075e-04])

y_max = unumpy.uarray([12489.620, 12490.542, 12491.484, 12492.440],
                      [29, 29, 29, 29])

bg_max = unumpy.uarray([13574.432, 13575.344, 13576.283, 13577.219],
                      [32, 32, 32, 32])


y_theta_B_minus = unumpy.uarray([0.972365e-02, 1.687861e-02, 2.175698e-02, 2.579636e-02],
                                [0.959e-04,   1.001e-04,   1.041e-04,   1.080e-04])


bg_theta_B_minus = unumpy.uarray([0.934348e-02, 1.626940e-02, 2.098130e-02, 2.483344e-02],
                                [0.957e-04,   0.997e-04,   1.034e-04,   1.070e-04])


y_theta_B_plus = unumpy.uarray([1.098393e-02, 1.772210e-02, 2.256388e-02, 2.648339e-02],
                               [0.965e-04,   1.007e-04,   1.048e-04,   1.087e-04])


bg_theta_B_plus = unumpy.uarray([1.090582e-02, 1.725870e-02, 2.177260e-02, 2.556734e-02],
                               [0.965e-04,   1.004e-04,   1.041e-04,   1.078e-04])


y_n_strich = -48947   #lamda_y / unumpy.sqrt((y_Max*lamda_y/(2*d))**2 + 1 * unumpy.sin(y_theta)**2 )

bg_n_strich = -61863   #lamda_b / unumpy.sqrt((b_Max*lamda_b/(2*d))**2 + 1 * unumpy.sin(b_theta)**2 )


y_freq_c_lambda = c / lambda_y ** 2
y_freq_nenner1 = (y_max **2) * (lambda_y / (dicke_lummerplatte**2))
y_freq_nenner2 = 4*n_y * y_n_strich
y_freq_sin = (unumpy.sin(y_theta_B_plus)**2) - (unumpy.sin(y_theta_B_minus)**2)


bg_freq_c_lambda = c / lambda_bg**2
bg_freq_nenner1 = (bg_max **2) * (lambda_bg / (dicke_lummerplatte**2))
bg_freq_nenner2 = 4*n_bg * bg_n_strich
bg_freq_sin = (unumpy.sin(bg_theta_B_plus)**2) - (unumpy.sin(bg_theta_B_minus)**2)


y_freq = y_freq_c_lambda * y_freq_sin / (y_freq_nenner1 - y_freq_nenner2)

bg_freq = bg_freq_c_lambda * bg_freq_sin / (bg_freq_nenner1 - bg_freq_nenner2)

print("\nFreq for yellow [GHz]\n" )
print_formatted(y_freq, scale=1e-9)

y_gj = h * y_freq / (y_B*mub)

print("\ngj for yellow\n" )
print_formatted(y_gj)

print(f"\nmean gj for yellow: {mean_uarray(y_gj).nominal_value:.3f} +/- {mean_uarray(y_gj).std_dev:.3f}")


print("\nFreq for blue-green [GHz]\n" )
print_formatted(bg_freq, scale=1e-9)

bg_gj = h * bg_freq / (bg_B*mub)

print("\ngj for blue-green\n" )
print_formatted(bg_gj)

print(f"\nmean gj for blue-green: {mean_uarray(bg_gj).nominal_value:.3f} +/- {mean_uarray(bg_gj).std_dev:.3f}")
