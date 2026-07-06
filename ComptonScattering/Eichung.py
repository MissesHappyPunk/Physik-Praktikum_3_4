import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


angles = [-8, -6, -4, -2, 0, 2, 4, 6, 8]
counts_neg8 = np.loadtxt('CS_Eichung_-8_Grad.Spe')
counts_neg6 = np.loadtxt('CS_Eichung_-6_Grad.Spe')
counts_neg4 = np.loadtxt('CS_Eichung_-4_Grad.Spe')
counts_neg2 = np.loadtxt('CS_Eichung_-2_Grad.Spe')
counts_0 = np.loadtxt('CS_Eichung_0_Grad.Spe')
counts_pos2 = np.loadtxt('CS_Eichung_2_Grad.Spe')
counts_pos4 = np.loadtxt('CS_Eichung_4_Grad.Spe')
counts_pos6 = np.loadtxt('CS_Eichung_6_Grad.Spe')
counts_pos8 = np.loadtxt('CS_Eichung_8_Grad.Spe')

sum_neg8 = np.sum(counts_neg8)
sum_neg6 = np.sum(counts_neg6)
sum_neg4 = np.sum(counts_neg4)
sum_neg2 = np.sum(counts_neg2)
sum_0 = np.sum(counts_0)
sum_pos2 = np.sum(counts_pos2)
sum_pos4 = np.sum(counts_pos4)
sum_pos6 = np.sum(counts_pos6)
sum_pos8 = np.sum(counts_pos8)

sums = [sum_neg8, sum_neg6, sum_neg4, sum_neg2, sum_0, sum_pos2, sum_pos4, sum_pos6, sum_pos8]

def func(x, a, b, c):
    return a*(x**2)+b*x+c

z = np.polyfit(angles, sums, 2)
print(z)

plt.plot(angles, sums, '.', color='purple', label='measured data')
x_vals = np.linspace(-10, 10, 200)
#plt.plot(x_vals, func(x_vals, -1200, -2200, 60000), color='indigo', linestyle='dashed', label='Polynomial fit')
plt.plot(x_vals, func(x_vals, -892, -1359, 56386), color='plum', linestyle='dashed', label='Polynomial fit')
plt.legend()
plt.xlabel('Detector Angle [°]')
plt.ylabel('Hits at certain angle [counts]')
plt.text(0, 15000, r"θ$_0$ = -0.76°")
plt.axvline(x=-0.76177, color='indigo', linestyle='--')
plt.errorbar(angles, sums, yerr=None, xerr=1, ecolor='purple', ls='none')
plt.xlim(-10, 10)
plt.ylim(0, 70000)
plt.grid(True)
#plt.savefig('zero_angle2.png')
#plt.show()
plt.clf()
print(sums)
print(np.sqrt(sums))
print(z)