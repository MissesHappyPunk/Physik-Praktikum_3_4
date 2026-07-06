import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress


platte_0 = np.loadtxt('CS_Wirkungsquerschnitt_0_Platte.Spe')
platte_1 = np.loadtxt('CS_Wirkungsquerschnitt_1_Platte.Spe')
platte_2 = np.loadtxt('CS_Wirkungsquerschnitt_2_Platte.Spe')
platte_3 = np.loadtxt('CS_Wirkungsquerschnitt_3_Platte.Spe')
platte_4 = np.loadtxt('CS_Wirkungsquerschnitt_4_Platte.Spe')
platte_5 = np.loadtxt('CS_Wirkungsquerschnitt_5_Platte.Spe')
platte_6 = np.loadtxt('CS_Wirkungsquerschnitt_6_Platte.Spe')
platte_7 = np.loadtxt('CS_Wirkungsquerschnitt_7_Platte.Spe')
platte_8 = np.loadtxt('CS_Wirkungsquerschnitt_8_Platte.Spe')


sum0 = np.sum(platte_0)
sum1 = np.sum(platte_1)
sum2 = np.sum(platte_2)
sum3 = np.sum(platte_3)
sum4 = np.sum(platte_4)
sum5 = np.sum(platte_5)
sum6 = np.sum(platte_6)
sum7 = np.sum(platte_7)
sum8 = np.sum(platte_8)

sums = [sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7, sum8]
thickness_Al = [0, 0.002, 0.006, 0.011, 0.021, 0.031, 0.041, 0.051, 0.061]

plt.plot(thickness_Al, sums, '.', color='purple', label='measured data')
slope, intercept, r_value, p_value, std_err = linregress(thickness_Al, np.log(sums))
x_vals = np.linspace(0, 0.065, 20)
plt.plot(x_vals, sum0*np.exp(slope*x_vals), color='plum', linestyle='dashed', label='Exponential fit N = N$_0$·exp(-$\mu$·x)')
plt.legend()
plt.xlabel('Thickness of Aluminium plates x [m]')
plt.ylabel('Total counts N [counts]')
plt.text(0.041, 46000, r"$\mu = (-18.7 ± 0.1)m^{-1}$")
plt.text(0.041, 44000, r'N$_0$= (58429 ± 242)')
plt.grid(True)
print("Accentuation factor: µ =", np.round(slope, 1), "±", np.round(std_err, 1),  "m^(-1)")
print("Total counts:", sums)
print("sqrt(total counts) <-> error :", np.round(np.sqrt(sums), 0))
#plt.savefig('Total_cross_section.png')
plt.show()
plt.clf()


