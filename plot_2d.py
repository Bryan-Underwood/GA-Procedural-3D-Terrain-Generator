
#https://matplotlib.org/stable/index.html

import matplotlib.pyplot as plt
from generator import genHeightMap
from geneticAlgo import NOISE_SEED, run_ga

best_genome, best_score, _ = run_ga()                   #run GA with default settings to get winning genome
heights = genHeightMap(best_genome, seed=NOISE_SEED)    #build 2D heightmap from winning genome

plt.imshow(heights, cmap="terrain", origin="lower")     #render 2D heightmap with terrain colormap
plt.colorbar(label="Elevation")                         #add elevation color scale bar
plt.title(f"2D Heightmap (Error: {best_score:.4f})")    #show winning error score in title
plt.show()                                              #display plot window