#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 10:54:41 2026

@author: barak
"""

import numpy as np
import sys
from scipy.optimize import root
from scipy.sparse import diags


class constants:
    def __init__(self):
        self.g       = 10        # acceleration due to gravity
        self.rho_i   = 900       # density of water [kg m^-3]
        self.rho_w   = 1000      # density of ice [kg m^-3]
        self.L       = 3.3e+5    # latent heat of fusion of water [J kg^-1]
        self.K       = 10**(-24) # ice flow constant
        self.secsDay = 86400.
        
#constant = constants()

class parameters:
    def __init__(self):
        
        self.constants = constants()
        
        self.a = 8             # this is the basic hydraulic gradient (psi) parameter, when a>1, psi < 0 at the lake, larger a --> more -ve at lake and region of -ve psi extends downglacier see 
        self.b = 20
        self.InitialSGuess = 0.01
        self.InitialLakeDepthDim = 300
        
        '''friction'''
        self.ni                  = 0.0600 # roughness of ice wall   [m^-1/3 s]
        self.nb                  = 0.1629 # roughness of bed material   [m^-1/3 s]
        self.n_full = self.ni * 0.611 + (1 - 0.611) * self.nb # roughness of channel when full  [m^-1/3 s]
        self.f = 6.6 * self.n_full**2     # friction factor from Fowler(1999) when channel is full See page 80 of book 6 of notes
 
        self.Slope = 0.01 # not actual slope, just using for scaling...
        self.n                   = 3      # glens flow law exponent
        
        '''lake geometry'''
        self.hLi                 = 500    # lake reference depth.   see eqn. 2.34, Kingslake(2013)
        self.VLi                 = 5e+08  # lake reference volume 
        self.pL                  = 1      # lake shape parameter
        self.IceDamHeight        = 500

        '''dimension scales'''
        self.s0   = 10000  # length scale [m]
        self.Q0  = 1500   # discharge scale
        self.h0   = 100    # glacier height change scale derived from ML data in the regression in 'SurfaceProfileRegression.m'
        self.hL0  = self.IceDamHeight * self.constants.rho_i / self.constants.rho_w 
        self.VL0  = (self.hL0 / self.hLi)**self.pL * self.VLi
        self.psi0 = self.constants.rho_w * self.constants.g * self.h0 / self.s0
        self.S0  = (self.f * self.constants.rho_w * self.constants.g * self.Q0**2 / self.psi0)**(3/8) # area of channel scale [m^2]
        self.m0   = self.psi0 * self.Q0 / self.constants.L   
        self.t0   = self.constants.rho_i * self.S0 / self.m0     # time scale [s]
        self.N0   = (self.constants.K * self.t0)**(-1/3)                          # effective pressure scale [NR m^-2]
        self.h0  = (2 * self.S0 / np.pi)**0.5                                                 # channel roof height scale [m]
        self.hw0  = (2 * self.S0 / np.pi)**0.5                                                 # water in channel depth scale [m]
        self.A0   = (np.pi / 2) * self.h0**2                                                   # Area of flow scale [m^2]
        self.P0   = self.h0 * (np.pi + 2)                                                      # wetted perimiter scale [m]
        self.m0   = self.psi0 * self.Q0 / self.constants.L                                         # melting of walls scale
        self.n0   = (2+4/np.pi)**(-2/3) * self.h0**(1/6) * (self.Slope/(2*self.constants.g))**0.5  # roughness scale [m^-1/3 s]
        self.Qin0 = self.Q0 # lake input scale the same as discharge scale.

        '''dimensionless parameters'''
        self.epsilonR = self.s0 * self.psi0 / self.constants.rho_i / self.constants.L
        self.lambd    = self.t0 * self.hLi**self.pL * self.Q0 / (self.pL * self.VLi * self.hL0**self.pL)
        self.delta    = self.N0 / (self.s0 * self.psi0)
        self.beta     = self.constants.rho_w * self.constants.g * self.hL0 / self.N0
        self.r        = self.constants.rho_i / self.constants.rho_w

        '''time'''
        self.dt = 0.01    # time step default 0.01
        self.T = 500    # dimensionless simulation time default 500
        
        '''set up dimensionless space grid'''
        # self.S_end = 1
        # self.ds = 0.01                                       # space step    usually 0.01


# param = parameters()

class jokulhlaup:
    def __init__(self, s, bed, surface):
        
        '''
       s = distance along channel, starting at 0 [m]
       bed = elevation of channel [m]
       surface = glacier surface elevation [m]
       
       L stands for lake
       
       '''
        
        self.constants = constants()
        self.param = parameters()
        self.dimensional = 'yes' # variables have dimension
        
        nGridPts = 101
        
        ''' channel geometry, interpolated onto grid '''
        self.L = s[-1]   # channel length [m]
        self.s = np.linspace(0, self.L, nGridPts)
        self.bed = np.interp(self.s, s, bed)            # bed elevation [m]
        self.surface = np.interp(self.s, s, surface)    # surface elevation [m]
        self.H = self.surface - self.bed                # glacier thickness [m]
        
        self.slope = np.arctan(-np.gradient(self.bed, self.s))
        
        # dimensionless area
        self.S = np.ones(nGridPts)*self.param.InitialSGuess # channel area [m^2]; but is initial S guess dimensionless???
        
        ''' initial discharge '''
        self.Q = self.param.Q0*self.S**(4/3) # missing some parameters?
        
        # dimensional area
        self.S = self.S*self.param.S0
        self.h = (2*self.S/np.pi)**0.5
        
        '''define hydraulic potential'''
        # psi = rho_w*g*sin(phi) - dP_i/ds (2-21 in Kingslake PhD)
        self.psi = self.constants.rho_w*self.constants.g*np.sin(self.slope) - self.constants.rho_i*self.constants.g*np.gradient(self.H, self.s)
        
        '''lake depth and volume'''
        self.hL = self.param.InitialLakeDepthDim                   # BW- some nondimensionalization here
        self.VL = self.param.VLi * (self.hL / self.param.hLi)**self.param.pL
        
        ''' initial effective pressure in the channel '''
        # effective pressure at the lake, N = rho_i*g*H - rho_w*g*hL
        self.NL = self.constants.rho_i*self.constants.g*self.param.IceDamHeight - self.constants.rho_w*self.constants.g*self.hL
        self.Nterm = 0 # effective pressure at the terminus
        self.N = np.linspace(self.NL, self.Nterm, nGridPts)
        
        ''' flux into the channel from the sides '''
        self.M = 0.0005
        
        ''' flux into the lake '''
        self.Qin = 0
        
        # temporary basin data
        self.hbasin = np.linspace(0, self.hL, num=100, endpoint=True)
        self.Vbasin = np.linspace(0, self.VL, num=100, endpoint=True)
        
        
        '''space grid'''
        #self.s = np.arange(0,self.param.S_end, self.param.ds)                       # space vector
        #self.s = np.linspace(0, 1, 100) # dimensionless space
        
        #self.Ls = len(self.s)                                     # number of space steps
        
        '''array preallocation'''
        # self.hLSamp     = np.zeros(len(self.TSamp))            # array for sampling values of lake depth [m]
        # self.VLSamp     = np.zeros(len(self.TSamp))
        # self.hrLakeSamp = np.zeros(len(self.TSamp))            # array for sampling values of channel roof height [m]
        # self.xTposSamp  = np.zeros(len(self.TSamp))            # array for sampling values of transition position [x0] [m]
        # self.QRLakeSamp = np.zeros(len(self.TSamp))            # array for sampling values of the discharge at the lake [Q0]
        # self.QRendSamp  = np.zeros(len(self.TSamp))            # array for sampling values of the discharge at the end of the tunnel [Q0]
        # self.meanNRSamp = np.zeros(len(self.TSamp))            # array for sampling mean values of NR
        # self.ubSamp = np.full(len(self.TSamp),self.Ls, np.nan) # array for sampling values of the sliding velocity profile
        # self.QRSamp = np.full(len(self.TSamp),self.Ls, np.nan) # array for sampling values of the channel discharge profile
        # self.SRSamp = np.full(len(self.TSamp),self.Ls, np.nan) # array for sampling values of the channel area profile

        #'''Lake variables'''
        #self.hL = 0                                 # lake level [m] # BW - possibly redundant
        #self.VL = 0                                 # lake volume

        '''R Channel variables'''
        #self.hr = np.zeros(self.Ls)                           # channel roof height [m]
        #self.SR = np.zeros(self.Ls)                           # channel cross-section
        #self.NR = np.zeros(self.Ls)                           # channel effective pressure
        #self.QR = np.zeros(self.Ls)                           # discharge in channel  [m^3 s^-1]

        #self.hb = np.zeros(self.Ls)                           # glacier bed profile [m]
        #self.hs = np.zeros(self.Ls)                           # glacier surface profile [m]
        #self.H = np.zeros(self.Ls)
        
        '''Boundary condition on N at termius (top boundary condition is supplied by the lake level.'''
        # self.NbottomVariable = np.zeros(len(self.t))
        
        '''define hydraulic potential'''
        # psi = rho_w*g*sin(phi) - dP_i/ds (2-21 in Kingslake PhD)
        
        #self.constant.rho_w*self.constant.g*np.sin() - self.constant.rho_i*self.constant.g*np.gradient(self.H, self.s)
        
        #self.psi = 1 - self.param.a * np.exp(-self.param.b * self.s)                    # idealised hydraulic gradient

        '''initial conditions'''
        #self.SR_temp = np.ones(self.Ls) * self.param.InitialSGuess
        #self.hL = self.param.InitialLakeDepthDim / self.param.hL0                   # BW- some nondimensionalization here
        #self.VL = self.param.VLi * (self.hL / self.hLi)**self.param.pL
        
        #self.NL = self.param.beta * (1-self.hL)
        #self.Nbottom = 0 # BW - should this be defined elsewhere? how static is it?
        
        #'''define N at top end'''
        # self.NR[0] = self.NL                # define N at top end
        # self.NR[-1] = self.Nbottom          # define the end boundary condition on NR which will not change  # BW - that index is already 0 unless Nbottom is defined as something else sometimes
        
        #'''Use a made up function to define a smooth NR profile which matchs these'''
        #'''two end conditions'''
        # self.NR_temp = -self.s * self.NR[0] # BW - NR[0] is the same as NL

        # self.QR_temp = self.SR_temp**(4/3)
        
#        if method=='finite':
            
#        self.QR = self.QR_temp # BW - should these be defined here or in the finite function
#        self.NR = self.NR_temp
#        self.SR = self.SR_temp

    def nondimensionalize(self):
        
        self.dimensional = 'no'
        
        self.S /= self.param.S0
        self.N /= self.param.N0
        self.Q /= self.param.Q0
        self.M /= self.param.s0 / self.param.Q0
        self.psi /= self.param.psi0
        self.h /= self.param.h0
        
        self.s /= self.L
        self.Qin /= self.param.Q0
        
        self.hL /= self.param.hL0
        self.VL /= self.param.VL0
        self.NL /= self.param.N0

        self.hbasin /= self.param.hL0
        self.Vbasin /= self.param.VL0

    def redimensionalize(self):

        self.dimensional = 'yes' # flag to keep track of whether or not the variables have been non-dimensionalized
        
        self.S *= self.param.S0
        self.N *= self.param.N0
        self.Q *= self.param.Q0
        self.M *= self.param.s0 / self.param.Q0
        self.psi *= self.param.psi0
        self.h *= self.param.h0
        
        self.s *= self.L
        self.Qin *= self.param.Q0
        
    
        self.hL *= self.param.hL0
        self.VL *= self.param.VL0
        self.NL *= self.param.N0
    
    # MAYBE NOT NEEDED?
    # def finite(self):
        
    #     ''' put into main loop or init'''
    #     '''S at far end of channel fixes Q there'''
    #     self.QR_temp[-1] = ((self.SR_temp[-1]**(8/3)) * self.psi[-1])**0.5
        
    #     '''fixes Q for the whole channel'''
    #     self.QR_temp = self.QR_temp[-1] - self.MR[0] * (1 - self.s / self.param.S_end)

    #     for k in range(self.Ls-1):
    #         self.NR_temp[k+1] = self.NR_temp[k] + self.param.ds * (self.QR_temp[k] * abs(self.QR_temp[k]) / (self.SR_temp[k]**(8/3)) - self.psi[k])

    #     self.QR = self.QR_temp
    #     self.NR = self.NR_temp
    #     self.SR = self.SR_temp
        
   
    #     QR_temp = SR**(4/3)

    #     QR_temp[-1] = ((SR_temp[-1]**(8/3)) * self.psi[-1])**0.5 # BW-double check indexing, 252
        
    #     '''fixes Q for the whole channel'''
    #     QR_temp = QR_temp[-1] - M * (1 - s / S_end)

    #             for k in range(Ls-1):
    #                 NR_temp[k+1] = NR_temp[k] + ds * (QR_temp[k] * abs(QR_temp[k]) / (SR_temp[0,k]**(8/3)) - psi[k]) # BW-correct the indexing, 257
                
        
        
    def Newton(self):
        
        if self.dimensional=='yes':
            self.nondimensionalize()
        
        '''update the R channel cross-sectional area'''
        rhs = abs(self.Q**3) / (self.S**(8/3)) - self.S * self.N**3 # no need to store this
        self.S = self.S + self.param.dt * rhs
        
        if any(self.S<=0):
            print('Cross-sectional area has gone to zero - reducing the time step or increasing the lake input Qin can help to prevent this.')
            
#            self.ChannelClosed = 1 # BW - needs integration

        '''calculate channel height from this'''
        self.h = self.S**0.5
        
        self.hL = max(0,self.hL + self.param.dt * self.param.lambd / self.hL**(self.param.pL - 1) * (self.Qin - self.Q[0] )) # BW - need i properly defined
        self.VL = self.param.VLi / self.param.VL0 * (self.param.hL0 * self.hL / self.param.hLi)**self.param.pL
        
        if any(self.hL <= self.h):            
            print('Lake level dropped below the height of the channel roof! - This version of the model cannot deal with this. A later version described in Ch. 6 of Kingslake (2013) [thesis] implements an open-channel model to simulate what happens when the lake level drops below the level of the channel roof. ')
            sys.exit(1)

#            self.LakeEmptied = 1 # BW - needs integration
        '''effective pressure at the lake'''
        self.NL = self.param.beta * (1 - self.hL)
        
        
        
        '''discharge at next time step'''
        self.Q = (self.psi[-1] * (self.S[-1]**(8/3)))**0.5 - self.M * (1 - self.s)
        
        '''starting from boundary condition N_L, find N profile'''
        self.N[0] = self.NL
        ds = self.s[1] # dimensionless grid
        vec1 = np.cumsum(ds * ( self.Q[:-1] * abs(self.Q[:-1]) / (self.S[:-1]**(8/3)) - self.psi[:-1] ))
        self.N[1:] = self.N[0] + vec1


    def fullyImplicit(self, method='hybr'):
        if self.dimensional=='yes':
            self.nondimensionalize()
        
        
        '''calculate channel height from this'''
        self.h = self.S**0.5
        
        #self.hL = max(0,self.hL + self.param.dt * self.param.lambd / self.hL**(self.param.pL - 1) * (self.Qin - self.Q[0] )) # BW - need i properly defined
        #self.VL = self.param.VLi / self.param.VL0 * (self.param.hL0 * self.hL / self.param.hLi)**self.param.pL
        
        if any(self.hL <= self.h):            
            print('Lake level dropped below the height of the channel roof! - This version of the model cannot deal with this. A later version described in Ch. 6 of Kingslake (2013) [thesis] implements an open-channel model to simulate what happens when the lake level drops below the level of the channel roof. ')
            sys.exit(1)

        # need to temporarily store previous value of the channel area and basin volume for time step equation
        S_prev = self.S
        VL_prev = self.VL
        
        # use previous values of discharge, effective pressure, and channel area as guesses for
        # new values
        QNSV = np.concatenate((self.Q, self.N, self.S, [self.VL]))
        
        if method == 'hybr':
            result = root(self.__solve_fullyImplicit, QNSV, (S_prev, VL_prev), method=method, options={'maxfev':int(1e6), 'xtol':1e-12})
        
        elif method == 'lm':
            result = root(self.__solve_fullyImplicit, QNSV, (S_prev, VL_prev), method=method, options={'maxiter':int(1e6)})#, 'xtol':1e-12})
    
        self.Q = result.x[:len(self.s)]
        self.N = result.x[len(self.s):2*len(self.s)]
        self.S = result.x[2*len(self.s):3*len(self.s)]
        self.VL = result.x[-1]
        
    def __solve_fullyImplicit(self, QNSV, S_prev, VL_prev):

        self.Q = QNSV[:len(self.s)]
        self.N = QNSV[len(self.s):2*len(self.s)]
        self.S = QNSV[2*len(self.s):3*len(self.s)]
        self.VL = QNSV[-1]
        
        self.hL = np.interp(self.VL, self.Vbasin, self.hbasin)
        
        resQ = self.__calcQ()
        resN = self.__calcN()
        resS = self.__calcS(S_prev)
        resVL = (self.VL-VL_prev)/self.param.dt - self.Qin + self.Q[0]
                
        res = np.concatenate((resQ, resN, resS, [resVL]))
        #print(res)
        return(res)        


    def implicit(self, method='hybr'):
        
        if self.dimensional=='yes':
            self.nondimensionalize()
        
        '''update the R channel cross-sectional area'''
        #rhs = abs(self.Q**3) / (self.S**(8/3)) - self.S * self.N**3 # no need to store this
        #self.S = self.S + self.param.dt * rhs
        
        if any(self.S<=0):
            print('Cross-sectional area has gone to zero - reducing the time step or increasing the lake input Qin can help to prevent this.')
            
#            self.ChannelClosed = 1 # BW - needs integration

        '''calculate channel height from this'''
        self.h = self.S**0.5
        
        self.hL = max(0,self.hL + self.param.dt * self.param.lambd / self.hL**(self.param.pL - 1) * (self.Qin - self.Q[0] )) # BW - need i properly defined
        self.VL = self.param.VLi / self.param.VL0 * (self.param.hL0 * self.hL / self.param.hLi)**self.param.pL
        
        if any(self.hL <= self.h):            
            print('Lake level dropped below the height of the channel roof! - This version of the model cannot deal with this. A later version described in Ch. 6 of Kingslake (2013) [thesis] implements an open-channel model to simulate what happens when the lake level drops below the level of the channel roof. ')
            sys.exit(1)

        # need to temporarily store previous value of the channel area for time step equation
        S_prev = self.S
        
        # use previous values of discharge, effective pressure, and channel area as guesses for
        # new values
        QNS = np.concatenate((self.Q, self.N, self.S))
        
        if method == 'hybr':
            result = root(self.__solve_implicit, QNS, (S_prev), method=method, options={'maxfev':int(1e6), 'xtol':1e-12})
        
        elif method == 'lm':
            result = root(self.__solve_implicit, QNS, (S_prev), method=method, options={'maxiter':int(1e6)})#, 'xtol':1e-12})
    
        self.Q = result.x[:len(self.s)]
        self.N = result.x[len(self.s):2*len(self.s)]
        self.S = result.x[2*len(self.s):]    
        
       
    def __solve_implicit(self, QNS, S_prev):    
        
        self.Q = QNS[:len(self.s)]
        self.N = QNS[len(self.s):2*len(self.s)]
        self.S = QNS[2*len(self.s):]
        
        resQ = self.__calcQ()
        resN = self.__calcN()
        resS = self.__calcS(S_prev)
        
        res = np.concatenate((resQ, resN, resS))
        #print(res)
        return(res)
        
        
    def __calcS(self, S_prev):
        
        ''' calculates the residual of the dS/dt equation '''
        resS = (self.S - S_prev)/self.param.dt - (np.abs(self.Q)**3/self.S**(8/3) - self.S*self.N**3)
        
        #rhs = abs(self.Q**3) / (self.S**(8/3)) - self.S * self.N**3 # no need to store this
        #self.S = self.S + self.param.dt * rhs
        
        return(resS)
        
        
    def __calcQ(self):
        
        # centered differences
        a_left = -np.ones(len(self.Q)-1)/(2*self.s[1])
        a = np.zeros(len(self.Q))
        a_right = np.ones(len(self.Q)-1)/(2*self.s[1])
        
        # use one-sided difference at the boundaries
        a[0] = -1/self.s[1]
        a[-1] = 1/self.s[1]
        
        a_right[0] = 1/self.s[1]
        a_left[-1] = -1/self.s[1]
        
        diagonals = [a_left,a,a_right]
        D = diags(diagonals,[-1,0,1]).toarray() 
        
        rhs = self.param.epsilonR*(self.param.r-1)*np.abs(self.Q)**3/self.S**(8/3) + self.param.epsilonR*self.S*self.N**3 + self.M
        
        resQ = np.matmul(D,self.Q) - rhs
        
        return(resQ)
        
        
        
    def __calcN(self):
        
        # centered differences
        a_left = -np.ones(len(self.Q)-1)/(2*self.s[1])
        a = np.zeros(len(self.Q))
        a_right = np.ones(len(self.Q)-1)/(2*self.s[1])
        
        # prescribe effective pressure at boundaries (Dirichlet condition)
        a[0] = 1
        a[-1] = 1
        
        a_right[0] = 0
        a_left[-1] = 0
        
        diagonals = [a_left,a,a_right]
        D = diags(diagonals,[-1,0,1]).toarray() * self.param.delta
        
        rhs = np.abs(self.Q)*self.Q/self.S**(8/3) - self.psi
        rhs[0] = self.param.beta*(1-self.hL)
        rhs[-1] = 0
        
        resN = np.matmul(D, self.N) - rhs
        
        
        
        return(resN)
    
    
    
    #new approach
    def explicit(self, method='hybr'):
        
        if self.dimensional=='yes':
            self.nondimensionalize()
        
        #update the R channel cross-sectional area
        rhs = abs(self.Q**3) / (self.S**(8/3)) - self.S * self.N**3 # no need to store this
        self.S = self.S + self.param.dt * rhs
        
        if any(self.S<=0):
            print('Cross-sectional area has gone to zero - reducing the time step or increasing the lake input Qin can help to prevent this.')
            
#            self.ChannelClosed = 1 # BW - needs integration

        #calculate channel height from this
        self.h = self.S**0.5
        
        self.hL = max(0,self.hL + self.param.dt * self.param.lambd / self.hL**(self.param.pL - 1) * (self.Qin - self.Q[0] )) # BW - need i properly defined
        self.VL = self.param.VLi / self.param.VL0 * (self.param.hL0 * self.hL / self.param.hLi)**self.param.pL
        
        if any(self.hL <= self.h):            
            print('Lake level dropped below the height of the channel roof! - This version of the model cannot deal with this. A later version described in Ch. 6 of Kingslake (2013) [thesis] implements an open-channel model to simulate what happens when the lake level drops below the level of the channel roof. ')
            sys.exit(1)

        
        
        QN = np.concatenate((self.Q, self.N))
        
        if method == 'hybr':
            result = root(self.__solve_explicit, QN, method=method, options={'maxfev':int(1e6)})#, 'xtol':1e-12})
        
        elif method == 'lm':
            result = root(self.__solve_explicit, QN, method=method, options={'maxiter':int(1e6)})#, 'xtol':1e-12})
    
        self.Q = result.x[:len(self.s)]
        self.N = result.x[len(self.s):]
    
        
    def __solve_explicit(self, QN):    
        
        self.Q = QN[:len(self.s)]
        self.N = QN[len(self.s):]
        
        resQ = self.__calcQ()
        resN = self.__calcN()
        
        res = np.concatenate((resQ, resN))
        #print(res)
        return(res)
        
        
    # def __calcQ(self):
        
    #     # centered differences
    #     a_left = -np.ones(len(self.Q)-1)/(2*self.s[1])
    #     a = np.zeros(len(self.Q))
    #     a_right = np.ones(len(self.Q)-1)/(2*self.s[1])
        
    #     # use one-sided difference at the boundaries
    #     a[0] = -1/self.s[1]
    #     a[-1] = 1/self.s[1]
        
    #     a_right[0] = 1/self.s[1]
    #     a_left[-1] = -1/self.s[1]
        
    #     diagonals = [a_left,a,a_right]
    #     D = diags(diagonals,[-1,0,1]).toarray() 
        
    #     rhs = self.param.epsilonR*(self.param.r-1)*self.Q**3/self.S**(8/3) + self.param.epsilonR*self.S*self.N**3 + self.M
        
    #     resQ = np.matmul(D,self.Q) - rhs
        
    #     return(resQ)
        
        
        
    # def __calcN(self):
        
    #     # centered differences
    #     a_left = -np.ones(len(self.Q)-1)/(2*self.s[1])
    #     a = np.zeros(len(self.Q))
    #     a_right = np.ones(len(self.Q)-1)/(2*self.s[1])
        
    #     # use one-sided difference at the boundaries
    #     a[0] = -1/self.s[1]
    #     a[-1] = 1/self.s[1]
        
    #     a_right[0] = 1/self.s[1]
    #     a_left[-1] = -1/self.s[1]
        
    #     diagonals = [a_left,a,a_right]
    #     D = diags(diagonals,[-1,0,1]).toarray() * self.param.delta
        
    #     rhs = self.Q**2/self.S**(8/3) - self.psi
    #     rhs[0] = self.param.beta*(1-self.hL)
    #     rhs[-1] = 0
        
    #     resN = np.matmul(D, self.N) - rhs
        
        
        
    #     return(resN)
    
    
    # def sampling(self):
    #     # BW - dont unsure on the if statement check
    #     self.SampNumber = 1 # needs proper integration
        
    #     self.hrLakeSamp[self.SampNumber] = self.hr[0]
    #     self.QRLakeSamp[self.SampNumber] = self.QR[0]
    #     self.QRendSamp[self.SampNumber]  = self.QR[-1]
    #     self.hLSamp[self.SampNumber]     = self.hL[0]
    #     self.VLSamp[self.SampNumber]     = self.VL[0]
    #     self.meanNRSamp[self.SampNumber] = np.mean(self.NR)
    #     self.QRSamp[self.SampNumber]     = self.QR
    #     self.SRSamp[self.SampNumber]     = self.SR
        
    #     self.Sampnumber += 1
        

        













