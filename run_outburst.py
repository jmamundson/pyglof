#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 18 09:19:15 2026

@author: jason
"""

from pyglof import jokulhlaup
import numpy as np
from matplotlib import pyplot as plt

s = np.linspace(0,3000,500) # coordinate along length of channel [m]
bed = np.linspace(300,0,500) # bed elevation [m]
surface = np.linspace(600,0,500) # surface elevation [m]

    
model = jokulhlaup(s, bed, surface)
model.initialize()
Q0 = []
QL = []
hL = []
VL = []

for j in range(1,10000):
    print('Time elapsed: ' + '{:03.1f}'.format(j*model.param.dt*model.param.t0/3600) + ' hrs')
    #model.explicit()
    model.fullyImplicit()
    Q0 = np.append(Q0, model.Q[0])
    QL = np.append(QL, model.Q[-1])
    hL = np.append(hL, model.hL)
    VL = np.append(VL, model.VL)
    #print(model.Q[0]*model.param.Q0)
    #print(model.hL)
    #print(model.N[-1])
    
# print(model.param.epsilon*(model.param.r-1)*np.abs(model.Q)**3/model.S**(8/3))
# print(model.param.epsilon*model.S*model.N**3)
# print(model.M)
        
        
# model.redimensionalize()
# plt.subplot(311)
# plt.plot(model.s, model.Q)
# plt.title('discharge')

# plt.subplot(312)
# plt.plot(model.s, model.S)
# plt.title('area')

# plt.subplot(313)
# plt.plot(model.s, model.N)
# plt.title('effective pressure')

#%%  
model.redimensionalize()

t = np.linspace(0,model.param.dt*model.param.t0*len(Q0), num=len(Q0))
Q0 = Q0*model.param.Q0
VL = VL*model.param.VL0

#volumeLost = np.trapezoid(Q0,t) # volume doesn't match amount lost!!!
#print(volumeLost)
#print(VL[-1]-VL[0])
plt.plot(t/model.constants.secsDay, Q0, label='implicit, $s_0=10000$ m')
plt.xlabel('Time [d]')
#plt.ylabel('Discharge [cfs]')
plt.ylabel('Discharge [m$^3$/s]')

