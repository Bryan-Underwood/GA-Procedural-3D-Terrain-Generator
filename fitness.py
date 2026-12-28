import numpy as np
from scipy.ndimage import label



#Set initial target and scale values

#Goal values eventually set/changed by user
TARGETS = {
    "water":    0.30,
    "slope":    0.015,
    "variance": 0.05,
    "landmass": 0.80
}

#Scale ensures certain values dont overwhelm the fitness score
SCALES = {
    "water":    1.0,
    "slope":    0.03,
    "variance": 0.07,
    "landmass": 1.0
}

#find how much water makes up the map
def water_fraction(height, sea_level):

    booleanMap = height < sea_level             #any value below the water level a 1, else 0
    waterFraction = booleanMap.mean()           #take the boolean map and take the mean to find the fraction

    return waterFraction

#calculate the average steepness across the entire terrain
def average_slope(height):

    dy, dx = np.gradient(height)    #dy: change along y-axis, dx: change along x-axis

    #np.gradient makes two new maps containing slopes
    #using pythagorian theoreom, combine the slopes into one new map
    slopeMap = np.sqrt((dy**2 + dx**2))    

    averageSlope = slopeMap.mean()  #get the average slope using the mean of the map

    return averageSlope

#measure how spread out the elevations are across the map
def elevation_variance(height):

    variance = np.var(height)       #numpy function to get variance across the map

    return variance

#measure how large the largest landmass is in relation to the total land
def largest_landmass(height, sea_level):

    booleanMap = height >= sea_level        #mark every cell that is above sea level
    labeled, count = label(booleanMap)      #group touching land cells (u,d,l,r) into distinct islands 

    count = np.bincount(labeled.ravel())    #flatten the new labeled array into a 1d array, each index holds how many times that label has appeared

    islandSizes = count[1:]                 #drop the first value because this is the water

    if islandSizes.size == 0:               #check for no landmass
        return 0.0

    largest = islandSizes.max()             #find the largest landmass

    largestLandPercent = (largest / islandSizes.sum())      #largest island's share of the total land

    return largestLandPercent
     
#get the scores from each of the fitness functions
def getScore(height, sea_level):

    return {
        "water":    water_fraction(height, sea_level),
        "slope":    average_slope(height),
        "variance": elevation_variance(height),
        "landmass": largest_landmass(height, sea_level)
    }

#compare the measured values to the target values
def fitness(height, genome, targets=TARGETS, scales=SCALES):

    total = 0.0         #initial fitness

    measured = getScore(height, genome["sea_level"])      #get measured scores

    #find the difference between the measured values and the target values, accounting for the scale
    for aspect in measured:
        total += (abs(measured[aspect] - targets[aspect]) / scales[aspect])

    return total #final fitness score, lower = better   
