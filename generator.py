#http://numpy.org/doc/stable/user/index.html#user
#https://docs.scipy.org/doc/scipy-1.18.0/tutorial/index.html#user-guide
import numpy as np
from scipy.ndimage import zoom

#create a 128X128 sized grid
GRID_SIZE = 128 


#Genome Section

GENE_RANGES = {
    "scale":        (20, 200),
    "octaves":      (1, 8),
    "persistence":  (0.2, 0.8),
    "lacunarity":   (1.5, 3.0),
    "height_exp":   (0.5, 3.0),
    "sea_level":    (0.2, 1.05)
}

#Noise Map
#Proper Noise is blurry not static so take a small sample and stretch it over the final grid
def genNoise(size, scale, seed):


    rng = np.random.default_rng(seed)               #generate a random number object with a set seed
    smallGrid = int(np.ceil(size / scale)) + 2      #create smaller grid dimensions to cover the larger 128x128 grid
    coarse = rng.random((smallGrid, smallGrid))     #generate small grid using rng values
    factor = size / smallGrid                       
    noise = zoom(coarse, factor, order=3)           #spread small grid over real grid using interpolation

    return noise[:size, :size]                      #slice final grid to make sure it is proper size.


#Octaves
#To get a detailed terrain stack octaves, or layers, of detail starting with mountains and ending with finer detail
def layers(size, genome, seed):

    total = np.zeros((size, size))             #generate grid with each value intialized to 0
    amplitude = 1.0                            #starting strength
    current_scale = genome["scale"]            #starting scale of the loop determining feature size

    #as each loop runs accumulate detail in the height map
    for layer in range(int(round(genome["octaves"]))):
        total += amplitude * genNoise(size, max(current_scale, 2), seed + layer)    #generate noise and add to the map (seed + layer, offsets each layers seed)
        amplitude *= genome["persistence"]          #reduce the height influence on following octaves  
        current_scale /= genome["lacunarity"]       #each loop should add finer details

    return total



def normalize(height):

    #Normalize the heights for consistant generation and evaluation
    return (height - height.min()) / (height.max() - height.min())

#Main
#Generate the main heightmap
def genHeightMap(genome, seed=0, size=GRID_SIZE):

    height = layers(size, genome, seed)
    height = normalize(height)
    height = height ** genome["height_exp"]         #manipulates mountains to allow for flat vs sharp differences in height

    return height



