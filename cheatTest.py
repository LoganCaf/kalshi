import numpy as np

data1 = np.load("markets_by_event.npz")
#print(data1.files)
data = [data1[k] for k in data1.files]
data = [data1["KXHIGHDEN-26JAN04"]]

point = []
for i in range(len(data)):
    for j in range(len(data[i])):
        point.append([data[i][j][1], data[i][j][6], data[i][j][11], data[i][j][16], data[i][j][21], data[i][j][26]])

print(len(point))
print(sum([sum(p)<.98 for p in point]))
print(sum([(.98-sum(p) if sum(p)<.98 else 0) for p in point]))