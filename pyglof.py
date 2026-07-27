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

#%%

class constants:
    '''
    Global constants that should never need to be changed.
    '''
    
    def __init__(self):
        self.g       = 9.81      # acceleration due to gravity [m s^-2]
        self.rho_i   = 900       # density of water [kg m^-3]
        self.rho_w   = 1000      # density of ice [kg m^-3]
        self.L       = 3.3e+5    # latent heat of fusion of water [J kg^-1]
        
        self.secsDay = 86400.
        self.m3_to_ft3 = 35.3147 # cubic ft per m^3 
        self.m3_to_acrefeet = 0.000810714 # acre-feet per m^3

class parameters:
    '''
    Model parameters for and scaling parameters for non-dimensionalizing the equations.
    '''
    
    def __init__(self):
        
        self.constants = constants()
        
        self.InitialSGuess = 0.001      # initial cross-sectional area [m^2]; best place for this?
        self.InitialLakeDepth = 180     # initial basin depth [m]; best place for this?
        self.InitialLakeVolume = 6e7    # initial basin volume [m^3]; best place for this?
        
        # friction parameters
        self.ni                  = 0.0600       # roughness of ice wall   [m^-1/3 s]
        self.nb                  = 0.1629       # roughness of bed material   [m^-1/3 s]
        self.n_full = self.ni * 0.611 + (1 - 0.611) * self.nb # roughness of channel when full  [m^-1/3 s]
        self.f = 6.6 * self.n_full**2           # friction factor from Fowler(1999) when channel is full See page 80 of book 6 of notes
 
        self.Slope = 0.01 # not actual slope, just using for scaling...
        self.n = 3      # glens flow law exponent
        self.A = 2.4e-24   # ice flow parameter [s^-1 Pa^-3]
        self.K = 2/(self.n*self.A)**self.n # see equation (2-2) in Kingslake thesis
        
        # SCALING PARAMETERS
        self.s0   = 10000  # length scale [m]
        self.Q0  = 1500   # discharge scale
        self.h0   = 100    # glacier height change scale derived from ML data in the regression in 'SurfaceProfileRegression.m'
        self.hL0  = self.InitialLakeDepth 
        self.VL0  = self.InitialLakeVolume 
        
        # basic hydraulic gradient scale (based on definition of psi) ***
        self.psi0 = self.constants.rho_w * self.constants.g * self.h0 / self.s0 # ***
        
        # cross-sectional area scale ***
        self.S0  = (self.f * self.constants.rho_w * self.constants.g * self.Q0**2 / self.psi0)**(3/8) # area of channel scale [m^2]
        
        # supply term scale ***
        self.M0 = self.Q0/self.s0
        
        # melting of walls scale ***
        self.m0   = self.psi0 * self.Q0 / self.constants.L            
        
        # time scale ***
        self.t0   = self.constants.rho_i * self.S0 / self.m0
        
        # effective pressure scale !!! should this be self.K instead of self.A???
        self.N0   = (self.A * self.t0)**(-1/3)                         # effective pressure scale [NR m^-2]
        
        # channel roof height scale ***
        self.h0  = (2 * self.S0 / np.pi)**0.5                           # channel roof height scale [m]
       
        #self.hw0  = (2 * self.S0 / np.pi)**0.5                                                 # water in channel depth scale [m]
        #self.A0   = (np.pi / 2) * self.h0**2                                                   # Area of flow scale [m^2]
        #self.P0   = self.h0 * (np.pi + 2)                                                      # wetted perimiter scale [m]
        #self.n0   = (2+4/np.pi)**(-2/3) * self.h0**(1/6) * (self.Slope/(2*self.constants.g))**0.5  # roughness scale [m^-1/3 s]
        
        # dimensionless parameters
        self.epsilonR = self.m0 * self.s0 / (self.constants.rho_i * self.Q0) # ***
        self.delta    = self.N0 / (self.s0 * self.psi0) # ***
        self.beta     = self.constants.rho_w * self.constants.g * self.hL0 / self.N0 # ***
        self.r        = self.constants.rho_i / self.constants.rho_w  # * density ratio

        # time
        #self.dt = 0.01    # time step default 0.01 [dimensionless time]; to do: hard-code to 15 minutes
        
        self.dt = 3600/self.t0   # dimensionless time step, equivalent to 1 hour
        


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
        self.hL = self.param.InitialLakeDepth                  # BW- some nondimensionalization here
        self.VL = self.param.InitialLakeVolume
        
        ''' initial effective pressure in the channel '''
        # effective pressure at the lake, N = rho_i*g*H - rho_w*g*hL
        self.NL = self.constants.rho_i*self.constants.g*self.H[0] - self.constants.rho_w*self.constants.g*self.hL
        self.Nterm = 0 # effective pressure at the terminus
        self.N = np.linspace(self.NL, self.Nterm, nGridPts)
        
        ''' flux into the channel from the sides '''
        self.M = 0.0005 # currently dimensionless
        
        ''' flux into the lake '''
        self.Qin = 0
        
        # temporary basin data
        self.hbasin = np.linspace(0, self.hL, num=100, endpoint=True)
        self.Vbasin = np.linspace(0, self.VL, num=100, endpoint=True)
        
        
        
        
        
        #self.hL = 100
        #self.VL = np.interp(self.hL, self.hbasin, self.Vbasin)
        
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
    
        self.hbasin *= self.param.hL0
        self.Vbasin *= self.param.VL0
    
        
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
        
        self.VL += (self.param.Q0*self.param.t0/self.param.VL0)*(self.Qin-self.Q[0])*self.param.dt
        self.hL = np.interp(self.VL, self.Vbasin, self.hbasin)
        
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
        
        h = (2*(self.S*self.param.S0)/np.pi)**0.5
        
        
        #if any(self.hL <= self.h): # check whether this is correct!!!
        if any(self.hL*self.param.hL0 <= h):            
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
        resVL = (self.VL-VL_prev)/self.param.dt - (self.param.Q0*self.param.t0/self.param.VL0)*(self.Qin - self.Q[0])
                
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
        
        self.VL += (self.param.Q0*self.param.t0/self.param.VL0)*(self.Qin-self.Q[0])*self.param.dt
        self.hL = np.interp(self.VL, self.Vbasin, self.hbasin)
        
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
        
        self.VL += (self.param.Q0*self.param.t0/self.param.VL0)*(self.Qin-self.Q[0])*self.param.dt
        
        self.hL = np.interp(self.VL, self.Vbasin, self.hbasin)
        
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
        

        













