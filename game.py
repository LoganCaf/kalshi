import numpy as np
import os

class Game:
    def __init__(self):
        data_path = os.getenv("MARKETS_NPZ_PATH", "markets_by_event.npz")
        data = np.load(data_path)
        self.data = [data[k] for k in data.files]   # list of np arrays
        self.market = -1
        self.lastMarket = len(self.data) - 1
        self.logSize = 50

        self.reset()
    
    def reset(self):
        self.money = 1
        self.positions = np.zeros(6) # positive is holding a yes negative is holding a no
        self.pos = self.logSize
        self.market += 1
        if self.market > self.lastMarket:
            self.market = 0
        return self.getState(),{}
    
    def getState(self):
        return self.data[self.market][self.pos-self.logSize:self.pos]

    def getWorth(self):
        worth = self.money
        for i,position in enumerate(self.positions):
            if position < 0:
                worth -= position * ((1-self.data[self.market][self.pos,(1+(5*i))]))
            elif position > 0:
                worth += position * (self.data[self.market][self.pos,(1+(5*i))])
        return worth

    
    def step(self,action): # action is 12 to pick a market yes first, no first, yes second... and 1 to pick sell instead (13 total actions)
        sworth = self.getWorth()
        self.positions = np.zeros(6)
        if action == 12: # sell
            self.money = sworth
        else:
            posChoice = action//2
            if self.data[self.market][self.pos,(1+(5*posChoice))] >= 0.01 and self.data[self.market][self.pos,(1+(5*posChoice))] <= 0.99:
                self.money = 0
                if action%2 == 0: # yes
                    self.positions[posChoice] = sworth / self.data[self.market][self.pos,(1+(5*posChoice))]
                else:
                    self.positions[posChoice] = -sworth / (1-self.data[self.market][self.pos,(1+(5*posChoice))])
            else:
                self.money = sworth
            
        self.pos += 1
        fworth = self.getWorth()
        done = self.pos+1 == self.data[self.market].shape[0] or fworth < 0.01
        eps = 1e-8
        x = max(fworth, eps) / max(sworth, eps)
        # if x < 1:
        #     #reward = -np.exp(-1.6137056389*x+3)+4
        #     #reward = 2*np.log(x)
        #     reward = 2* (x-1)
        # else:
        #     # reward = np.log(x)
        #     # if reward > 4.6:
        #     #     print("HUGE!!!!!")
        #     reward = (x-1)
        # if fworth < 0.01:
        #     reward -= 1
        #reward /= 20
        reward = np.log(x)
        return self.getState(),reward,done,False,{}
