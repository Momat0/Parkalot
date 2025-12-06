import numpy as np
data=np.load('saved_spots.npz')
load_spots=data['spots'].tolist()
print(load_spots)