#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 18 09:19:15 2026

@author: jason
"""

from outburst_objects import jokulhlaup
import numpy as np
from matplotlib import pyplot as plt

s = np.linspace(0,10000,500) # coordinate along length of channel [m]
bed = np.linspace(500,0,500) # bed elevation [m]
surface = np.linspace(1000,0,500) # surface elevation [m]

L = 5000 # conduit length 

    
model = jokulhlaup(s, bed, surface)

Q0 = []
QL = []

for j in range(1,1000):
    #print('j: ' + str(j))
    #model.Newton()
    model.implicit()
    #model.explicit()
    Q0 = np.append(Q0, model.Q[0])
    QL = np.append(QL, model.Q[-1])
    #print(model.Q[0]*model.param.Q0)
    #print(model.hL)
    #print(model.N[-1])
    
model.redimensionalize()

t = np.linspace(0,model.param.dt*model.param.t0*len(Q0), num=len(Q0))

plt.plot(t/model.constants.secsDay, Q0*model.param.Q0)
