import numpy as np
import matplotlib.pyplot as plt
import uncertainties
from uncertainties import ufloat
from uncertainties.umath import *
from uncertainties import unumpy


angles = [20, 30, 40, 60, 80, 110, 140]
energy = [614, 564, 508, 402, 320, 242, 201]
energy_err = [47, 52, 56, 70, 80, 84, 66, 94, 66, 33]



E_gamma = 662 #keV
m_ec = 511 #keV/c^2
c = 3*10**9
gamma = (E_gamma)/(m_ec)
pi = np.pi

"""
def func(x):
    return E_gamma/(1+(gamma*(1-np.cos((x*pi)/180))))


plt.plot(angles, energy, '.', color='purple', label='measured data')
x_vals = np.linspace(0, 150, 100)
plt.plot(x_vals, func(x_vals), color='plum', linestyle='dashed', label='theoretical prediction')
plt.legend()
plt.xlabel('Detector Angle [°]')
plt.ylabel("Energy E'$_γ$ [keV]")
plt.errorbar(angles, energy, yerr=energy_err, xerr=1, ecolor='purple', ls='none')
plt.grid(True)
plt.savefig('energy_scattered.png')
plt.show()
plt.clf()

"""


#-------error----------

#Solid angle

counts_0 = ufloat(58429, np.sqrt(58429))
time_30s = ufloat(30, 0.5)

time_15min = 15*60

counts = ufloat


R_theta = unumpy.uarray([-139, 224, 123, 361, 512, 613, 244, 248, -21, 72], [12, 15, 11, 19, 23, 25, 16, 16, 5, 8])
R_scattered = R_theta/time_15min
M = 26.98 #u
R_gamma = counts_0/time_30s
Z = 13
d = ufloat(0.003, 0.001)
N_A = 6.022*10**23
rho = 2700
D = ufloat(0.023, 0.001)
L = ufloat(0.285, 0.005)
r_e = 2.82*10**-15

in_cos = unumpy.arctan(D/(2*L))
Omega_D = 2*np.pi*(1-unumpy.cos(in_cos))

print(Omega_D)
#print(R_gamma)
diff_cross_section = R_scattered*M/(R_gamma*Z*d*N_A*rho*Omega_D)


#print(diff_cross_section*10**26)
nominal_values = unumpy.nominal_values(diff_cross_section)
error = unumpy.std_devs(diff_cross_section)

"""
def K(angle):
    return 1/(1+gamma*(1-np.cos((angle*pi)/180)))

def diff_cross_section(angle):
    return ((r_e**2)/2)*(K(angle)-((K(angle))**2)*((np.sin((angle*pi)/180))**2)+((K(angle))**3))

plt.plot(angles, nominal_values, '.', color='purple', label='measured data')
x_vals = np.linspace(0, 150, 100)
plt.errorbar(angles, nominal_values, yerr=error, xerr=1, ecolor='purple', ls='none')
plt.plot(x_vals, diff_cross_section(x_vals), color='plum', linestyle='dashed', label='theoretical prediction')
plt.legend()
plt.xlabel('Detector Angle [°]')
plt.ylabel('$\\frac{d\sigma}{d\Omega}$ [m$^2$]')
plt.grid(True)
plt.savefig('measured_diff.png')
plt.show()
plt.clf()
"""