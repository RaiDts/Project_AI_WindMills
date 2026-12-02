import cv2 
import sys
import numpy as np
from matplotlib import pyplot as plt
from numpy.polynomial import Polynomial

"USE FOR YOLO"
"""Camera(Useless) → Greyscale pipeline(Useless) → Edge detection → Contour segmentation → ML
feature analysis → Machine learning classification"""




def detect_layers(brightnessLayers, contours, chunkSize = 10, sampleSize = 8, pad = 1, diffMinMax = [1,4], logDiffHistogram = False, returnDiffHistogram = False):

    width = brightnessLayers.shape[1]
    height = brightnessLayers.shape[0]
    vis = brightnessLayers.copy()
    vecArray = create_vectors_from_contours(contours,chunkSize= chunkSize)
    # now that we have the vectors for each contour, we can start by going over them one by one and making pixel groups to compare
    meanArray = []
    diffArray = []
    centroids = []

    diffCounts = np.zeros(17, dtype=np.int64)
    brightnessBandCounts = np.zeros(4, dtype=np.int64)
    brightnessBandDiff5Counts = np.zeros(4, dtype=np.int64)
    brightnessBandAccepted = np.zeros(4, dtype=np.int64)
    brightnessBandWeightedSums = np.zeros(4, dtype=np.float64)

    for i, vecInfo in enumerate(vecArray):
        normalized = vecInfo[0]
        centroid = vecInfo[1]
        minProj = vecInfo[2][0]
        maxProj = vecInfo[2][1]
        globalVectorStart = centroid + minProj * normalized
        globalVectorEnd = centroid + maxProj * normalized

        orthoVec = np.array([-normalized[1], normalized[0]], dtype=np.float64) # creates the orthogonal vector to the main vector
            
        # rather than checking through the whole image, we'll just set the specific coordinated for where to grab a group
        # we have the placement, length and range, so lets make a group from that.
        # first so the boundingRect understands teh vectors we need to put them into the same format as a contour:
        lineVector = np.floor(np.vstack([globalVectorStart, globalVectorEnd])).astype(np.int32).reshape(-1, 1, 2)
        simpleBBox = cv2.boundingRect(lineVector)

        #simpleBBox = cv2.boundingRect([np.floor(globalVectorStart).astype(int),np.floor(globalVectorEnd).astype(int)]) # creates a simple bbox which only bounds the line itself
        # this bbox has lost info due to rounding, so let expand by 1 to make up for that
        # and we also expand by samplesize to make sure we include all pixels which could possibly be part of the groups
        x, y, w, h = simpleBBox
        x = int(np.clip(x-pad -sampleSize,0,width))
        y = int(np.clip(y-pad -sampleSize,0,height))
        w = int(w + 2*(pad +sampleSize)) # makes up for the left shift made by changing x
        h = int(h + 2*(pad +sampleSize)) # makes up for the left shift made by changing y

        #check if w or h expands beyond the image
        if x+w > width:
            w = width-x
        if y+h > height:
            h = height-y

        # now we have the bounding box we can cut this out of the image and then check all pixels in this cutout:
        cutOut = brightnessLayers[y:y+h,x:x+w]
        if cutOut.size == 0: 
            print("Somehow the cutout to look at the contour was outside of the image, here are the coordiantes. (x,y,w,h)",x," ",y," ",w," ",h)
            continue



        # Global (x, y) coordinates for every pixel in cutOut
        globalX, globalY = np.meshgrid(np.arange(x, x + w), np.arange(y, y + h)) # creates an array of all xy coordinates within the bbox. 
        #arange is the same as range() but just for arrays.

        # lets get the delta vector, aka the position related to the centroid rather than global
        deltaX = globalX - centroid[0]
        deltaY = globalY - centroid[1]

        # Project onto line and orthogonal distance
        along = deltaX * normalized[0] + deltaY * normalized[1]
        orthogonal = deltaX * orthoVec[0] + deltaY * orthoVec[1]

        # and then we check if these projections are perpendicular to the main line and within the sampleSize
        onLine = (minProj <= along) & (along <= maxProj)

        # Split pixels on each side of the line into Side A and Side B, also confirming that they are actually perpendicular to the main line
        maskA = onLine & (orthogonal > 0) & (orthogonal <= sampleSize)
        maskB = onLine & (orthogonal < 0) & (orthogonal >= -sampleSize)

        if cutOut[maskA].size > 0:
            meanA = np.mean(cutOut[maskA]).astype(float)
        else: continue
        if cutOut[maskB].size > 0:
            meanB = np.mean(cutOut[maskB]).astype(float)
        else: continue

        meanArray.append([meanA,meanB])

        
        # we can now sort these values, we know that the top coat is very bright, and then the layers are generally dark with less change between them
        # so we can take the square root to get the best spectrum and then 
        squaredA= np.sqrt(meanA)
        squaredB= np.sqrt(meanB)
        
        diff = np.clip(np.round(abs(squaredA-squaredB)),0,16).astype(int)
        diffCounts[int(diff)] += 1
        meanRootBrightness = float(np.mean([squaredA, squaredB]))
        brightnessBand = min(int(meanRootBrightness // 4), 3)
        brightnessBandCounts[brightnessBand] += 1
        if diff == 5:
            brightnessBandDiff5Counts[brightnessBand] += 1
        
        #print("Found layer diff for contour ",i,"-> ",diff)


        if (diff < diffMinMax[0]) or (diff > diffMinMax[1]):
            continue 

        # with the diff we can then multiply it with darker colors to prioritize inner damage
        prioDiff = diff*(16-np.mean([squaredA,squaredB]))
        diffArray.append(prioDiff)
        centroids.append(centroid)
        brightnessBandAccepted[brightnessBand] += 1
        brightnessBandWeightedSums[brightnessBand] += prioDiff

        # --------------------------------------------------- Below is Temp for Troubleshooting------------------------------------------
        pt_start = tuple(np.round(globalVectorStart).astype(int))
        pt_end = tuple(np.round(globalVectorEnd).astype(int))
        pt_center = tuple(np.round(centroid).astype(int))
        pt_side_a = tuple(np.round(centroid + orthoVec * sampleSize).astype(int))
        pt_side_b = tuple(np.round(centroid - orthoVec * sampleSize).astype(int))

        # Tangent chunk line (green)
        cv2.line(vis, pt_start, pt_end, (0, 255, 0), 1)
        # Side A (+orthoVec) and Side B (-orthoVec) sample reach
        cv2.line(vis, pt_center, pt_side_a, (0, 200, 255), 1)
        cv2.line(vis, pt_center, pt_side_b, (255, 100, 0), 1)
        # Centroid marker
        cv2.circle(vis, pt_center, 1, (0, 0, 255), -1)

        # --------------------------------------------------- Above is Temp for Troubleshooting------------------------------------------


    # we now have an array with mean pixel values for each side of each contour, we can now compare those values to eachother to see if we are going down a layer.
    # After investigating images it seems that we often go down a layer from white to gray, then from gray to dark gray, and then dark gray to almost black. with smaller difference the further into the blade we go
    #print("total diff: ",sum(diffArray))

    if logDiffHistogram:
        histogram = {
            int(value): int(count)
            for value, count in enumerate(diffCounts)
            if count > 0
        }
        attempted = int(np.sum(diffCounts))
        print("Histogram Info: ")
        print("> chunkSize: ",chunkSize)
        print("> sampleSize: ",sampleSize)
        print("> diffMinMax: ", diffMinMax)
        print("> attempted: ", attempted)
        print("> accepted: ",len(diffArray))
        print("> rejected: ", attempted - len(diffArray))
        print("> histogram: ", histogram)

    if returnDiffHistogram:
        return vis, diffArray, centroids, diffCounts

    return vis, diffArray, centroids


def create_vectors_from_contours(contours, chunkSize = 8):
    if chunkSize == 0:
        print("Somehow the create_vectors_from_contours was passed 0 as input, this results in an error")
        #allowing the function to run and throw the error.

    vectorArray = []
    for contour in contours:
        flatCnt = contour.reshape(-1, 2).astype(np.float64) # flattening the array 
        vecStart = flatCnt[0] # getting the x and y for the first point in the contour

    
        cntLen = len(flatCnt) # amount of points in this contour
        if cntLen < 3: # confirming this specific contour has more than 3 points to define it, if not then it's likely just noice
                continue                   
        
        
        numChunks = int(max(1, round(cntLen/chunkSize))) # Figures out how many chunks there are in this contour, minimum of 1
        base, extra = divmod(cntLen, numChunks) # finds out how big each chunk has to be while staying as close to the wanted chunk size as possible
        # ^ Also returns the left over after the divide
    
        start = 0 
        for i in range(numChunks): #converts contours into chunks and runs on them.

            size = base + (1 if i >= numChunks - extra else 0) # sets chunk size to base + 1 if there is enough extra to be assigned already
            end = start + size 
            chunkPts = flatCnt[start:end]


            if len(chunkPts) >= 3: # confirming that this chunk has 3 or more points to calculate the vector from.

                centroid = chunkPts.mean(axis=0) # gathers the centroid / mean of the points
                centered = chunkPts - centroid # moves the points to a local coordinate system with orego in the centroid

                if not np.allclose(centered,0.0): # checks if the centered points are close to 0, if they are then we can't get a reliable vector from it

                    # then we can grab the eigen vectors and values to find out which direction the contour generally flows in
                    cov = np.cov(centered, rowvar= False) # makes a covariance matrix, False is just the data format, whether the vectors are transposed or not.

                    _, eigVecs = np.linalg.eigh(cov) # gets the eigenvectors from the covariance matrix.

                    mainVec = eigVecs[:, -1] # returns the longest/ strongest eigenvetor, which should be the one running along the contour
                    normalized = mainVec / np.linalg.norm(mainVec) # ensures the eigenvector is normalized

                   
                    projectedOnNormalized = centered @ normalized # @ takes the dot produkt of two matrices. 

                    minProj = float(projectedOnNormalized.min())
                    maxProj = float(projectedOnNormalized.max())
                    

                    vectorArray.append([normalized,centroid,[minProj,maxProj]]) # the normalized vector, the central position for the vector, the start and end point of the vector from the centroid baseline

            start = end

    return vectorArray


def pinhole_detector(locations,darkSpots, range = 10, estimatedSize = 15, falloff = 1.5):
    locations = np.array(locations)
    darkSpots = np.array(darkSpots)
    pinHoleArray = []

    for location in locations:
        x = location[0] #x location for the centroid
        y = location[1] #y location for the centroid

        darkPixelsNear = 0
        pinholeChance = []
        for darkpixel in darkSpots:
            px = darkpixel[0]
            py = darkpixel[1]
            val = darkpixel[2]
            distX = max(abs(px-x),1) # ensures a minimum of 1 distance
            distY = max(abs(py-y),1)
            dist = np.sqrt(distX**2+distY**2)

            if dist > range:
                continue # if the pixel is not within range of the contour then we go to the next one

            # now we get to calculate chance, the darker a pixel is the higher chance so lets say
            pinChance = np.clip(0.999**float(val)-(float(val)*0.015),0.0,1.0)
            #then we apply this chance to darkpixelsNear so we get a full combined look
            darkPixelsNear  += 1
            pinholeChance.append(pinChance)


        fallOffCoeff = float(falloff)/100.0
        nearDiff = float(abs(darkPixelsNear-estimatedSize)) 
        #print(darkPixelsNear)
        nearMod = max((0.99**nearDiff)-nearDiff*fallOffCoeff,0.0) # clamping to 0 
        if len(pinholeChance) > 0:
            pinholeChance = np.mean(pinholeChance)
        else: 
            pinholeChance = 0.0

        finalChance = pinholeChance*nearMod
        #print("Possible Pinhole with: ",finalChance*100,"%"," chance, based on amountMod: ",nearMod*100,"%"," and pinhole chance for each pixel: ",pinholeChance*100)
        
        pinHoleArray.append(finalChance)

    if len(pinHoleArray) > 0:
        totalPinholeChance = np.max(pinHoleArray)
    else:
        totalPinholeChance = 0.0

    return totalPinholeChance






def detect_brightness_layers(image, master, trustMaster, binSize = 2,allowance = 15): # note that Master should only be the curve or the line, never both
    img = np.array(cv2.cvtColor(image.copy(),cv2.COLOR_BGR2GRAY)) # creates a pure grayscale img for eaiser handling
    width = img.shape[1]
    height = img.shape[0]
    if master is None or trustMaster is False:
        trustMaster = False
        top_x = np.arange(width, dtype=np.float64) # creates x points that span the image width
        top_y = np.zeros_like(top_x)  # creates y points at the top of the image (y = 0)

        master = Polynomial.fit(top_x, top_y, deg=1)

    
    yGrid, xGrid = np.indices((height, width))
    masterY = master(xGrid)

    # Below the master curve in image coordinates (larger y = lower in image)
    bladeMask = (yGrid > masterY) & (masterY < height)

    bladePixels = img[bladeMask] # the maske which only allows the pixels below the master line/curve


    # gets the darkest pixel, but only from the actual blade and not the background:
    darkestVal = np.min(bladePixels)+allowance

    darkY, darkX = np.where(bladeMask & (img <= darkestVal)) #uses blademask to keep the x,y coordinates

    darkVal = (img[darkY,darkX])
    
    darkArray = np.column_stack([darkX,darkY,darkVal])
    """
    # - - - - - - - - Below is Troubleshooting, remove before publish - - - - - - - - 
    print("Loacting dark spots")
    print("Width: ", width, ", Height: ",height)
    min_dist = 30.0  # minimum pixel distance from previously printed locations
    printed_pts = []

    for x, y in zip(darkX.tolist(), darkY.tolist()):
        if not any(np.hypot(x - px, y - py) < min_dist for px, py in printed_pts):
            printed_pts.append((x, y))
            print(f"Dark spot at x={x}, y={y}")


    # - - - - - - - - Above is Troubleshooting, remove before publish - - - - - - - - 
    """
    if bladePixels.size > 0:
        brightest = int(bladePixels.max())
        darkest = int(bladePixels.min())
    else: # in case something went wrong with the mask
        brightest = int(img.max())
        darkest = int(img.min())


    bins = int(np.ceil((brightest-darkest)/binSize)) # finds the amount of bins needed to capture data into all, rounds up to include all data
    if bins < 2:
        print("Not enough bins founs with give binSize, exiting...")
        return img
    
    out= np.zeros_like(img,np.uint8) # creates an empty image 


    
    for bin in range(bins):
        binMax = brightest-bin*binSize
        binMin = max(darkest-1, binMax-binSize)

        binMask = bladeMask & (img > binMin) & (img <= binMax)
        layerVal = (max(np.ceil((255-(255//bins)*bin)),0)).astype(np.uint8)
        out[binMask] = layerVal
        
    

    
    return cv2.cvtColor(out,cv2.COLOR_GRAY2BGR), darkArray






def draw_all_bboxes(image, bbox, color=(0, 255, 255), thickness=1):
    out = image

    [x, y, w, h] = bbox
    cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
    return out

def advanced_contour_Removal(image, contours, jaggedError = 8, MCAllowedOffset = 10, MCmaxlinefit = 15 ,preventRecursion = False, troubleshooting = False):
    """
    The purpose of advanced_contour_Removal is to find the edge between the turbine blade and the background
    This is in order to remove the contours defining that edge, as that edge isn't true damage and those contours therfore are misleading
    Additionally this edge can be used to remove the background entirely.
    """
    
    orientated = image.copy() # ensures that output image will have the new orientation
    width = image.shape[1] # width of image
    height = image.shape[0] # height of image
    removeOutliers = 20 

    """
    contours which are more than removeOutliers amount of pixels away from other contours will not affect the master curve
    the master curve is a curve based on contours which are aligned to the edge of the blade. This is to detect the blade edge
    when the master curve is found it can be used to remove contours on the edge which doesn't detect actual damage
    """

    prcCntArr = gather_important_contour_info(contours, height, jaggedError)
    # ^ prcCntArr = Proccessed Contour Array ^
    if not prcCntArr:
        if preventRecursion:# if we've already run this twice then don't run it again
            return image.copy(), contours, False, [None,None], image.copy() 
        else:
            # Flip the image and contours, then run the advanced contour function again to try and detect a top edge in the flipped image
            flipped = flip_all_contours(contours, height)
            output, contoursLeft, detection, master, orientated = advanced_contour_Removal(cv2.flip(image,0), flipped, jaggedError = jaggedError, MCAllowedOffset = MCAllowedOffset,MCmaxlinefit = MCmaxlinefit, preventRecursion = True)
            if not detection: #if a top edge wasn't detected then print:
                print("No edge found - don't use advanced contour result.") 
            return output, contoursLeft, detection, master, orientated

        
    # Sort candidates by their horizontal position (X position)
    prcCntArr.sort(key=lambda item: item[3][0])

    filteredPrcCnt = pass_only_higher_contours(prcCntArr)
    # next we filter based on how close each contour is to each other, but we need to sort it again
    filteredPrcCnt.sort(key=lambda item: item[3][0])
    filteredPrcCnt = Check_contour_bbox_gaps(filteredPrcCnt, removeOutliers,width)
    # and lets remove any contours that are wrong after the trim:
    correctSize = []
    for i in range(len(filteredPrcCnt)): 
        x, y, w, h = filteredPrcCnt[i][3] # this grabs the bbox(Bounding box) values for each item
        if w > h*1.2: # ensures that generally contours are wider than high but allows them to be 20% higher than they are wide
            correctSize.append(filteredPrcCnt[i])

    filteredPrcCnt = correctSize




    if filteredPrcCnt:
        masterCurve, masterLine, CurveLineFit = master_curve(filteredPrcCnt,width,MCmaxlinefit)
    else:
        masterCurve, masterLine, CurveLineFit = None, None, None


    if (not masterCurve ) or (CurveLineFit >  MCmaxlinefit):
        #print("Coefficient error - polynomial doesn't fit.")
        if preventRecursion:
            return image.copy(), contours, False, [None,None], image.copy()
        else:
            #print("Looking for bottom edge instead...")
            flipped = flip_all_contours(contours, height) # flips all contours vertically
            output, contoursLeft, detection, master, orientated = advanced_contour_Removal(cv2.flip(image,0), flipped, jaggedError = jaggedError, MCAllowedOffset = MCAllowedOffset,MCmaxlinefit = MCmaxlinefit, preventRecursion = True)
            if detection:
                pass
            else:
                print("No edge found - don't use advanced contour result.") 
            return output, contoursLeft, detection, master, orientated
    
    else: trustBool = True


    curveContours = Contours_based_on_master(contours,masterCurve,MCAllowedOffset)


    master = [masterCurve,masterLine]
    # Visualize the Master Curve and Master Line across the image width:
    out = image.copy() # create a copy of the image to draw on
    plot_x = np.arange(0, width, dtype=np.int32) # generate all x coordinates across image width

    # 1. Master Curve (deg=2) in BLUE
    curve_y = masterCurve(plot_x) # evaluate master curve at every x coordinate
    valid_curve = (curve_y >= 0) & (curve_y < height) & (~np.isnan(curve_y)) # filter valid points within image bounds
    curve_points = np.stack((plot_x[valid_curve], curve_y[valid_curve].astype(np.int32)), axis=-1).reshape((-1, 1, 2)) # format points for cv2.polylines
    cv2.polylines(out, [curve_points], isClosed=False, color=(255, 0, 0), thickness=2) # draw master curve in BLUE
    
    # 2. Master Line (deg=1) in YELLOW (or use (128, 128, 128) for GRAY)
    line_y = masterLine(plot_x) # evaluate master line at every x coordinate
    valid_line = (line_y >= 0) & (line_y < height) & (~np.isnan(line_y)) # filter valid points within image bounds
    line_points = np.stack((plot_x[valid_line], line_y[valid_line].astype(np.int32)), axis=-1).reshape((-1, 1, 2)) # format line points for cv2.polylines
    cv2.polylines(out, [line_points], isClosed=False, color=(100, 170, 200), thickness=2) # draw master line in orange ish color
    
    # Draw the successfully tracked top edge in RED
    if curveContours:
        cv2.drawContours(out, curveContours, -1, (0, 0, 255), 2) # draw filtered top contours in Red (these contours are the ones to be removed)

    if filteredPrcCnt:
        # Draw in the trimmed and filtered contours, which will also be removed, but these helped create the master curve
        # and lets also draw the bounding boxes for these contours
        for item in filteredPrcCnt:
            bbox, tx, ty = item[3], item[4], item[5]
            if len(tx) > 0:
                trimmed_pts = np.stack((tx.astype(np.int32), ty.astype(np.int32)), axis=-1).reshape((-1, 1, 2))
                cv2.polylines(out, [trimmed_pts], isClosed=False, color=(255, 255, 0), thickness=2)
                draw_all_bboxes(out,bbox)


    if trustBool:
        idxToRemove = {item[0] for item in filteredPrcCnt}
        curveIDtoRemove = {id(cnt) for cnt in curveContours} if curveContours else set()

        contoursLeft = [
            cnt
            for idx, cnt in enumerate(contours)
            if idx not in idxToRemove and id(cnt) not in curveIDtoRemove
        ]
    
    else:
        contoursLeft = contours

    if not troubleshooting:
        out = cv2.drawContours(image.copy(), contoursLeft, -1, (255, 200, 50), 2) # draw remaining contours in blue
        
    
    return out, contoursLeft, trustBool, master, orientated




    
def master_curve(filtered_prcCnt,width,MCmaxlinefit):
    # Extract points ONLY from the clean, validated main chain
    all_top_x = np.concatenate([item[4] for item in filtered_prcCnt]) # combines all x points from filtered contours
    all_top_y = np.concatenate([item[5] for item in filtered_prcCnt]) # combines all y points from filtered contours
        
    # Fit a master curve across all top filtered points
    master_curve = Polynomial.fit(all_top_x, all_top_y, deg = 2) # fits a 2nd degree polynomial as the master trend line
    
    # with the master_curve we need to check if it is accurate, we know the curve should be close to a straight line
    master_line = Polynomial.fit(all_top_x,all_top_y, deg = 1) # straight line through the points
    
    plot_x = np.arange(0, width, dtype=np.int32) # generate all x coordinates across image width
    
    #checking if the line and curve match closely
    Mcurve_Mline_fit = np.mean(np.abs(master_curve(plot_x)-master_line(plot_x)))
    #print("Advanced Contour Master Curve to Master line fit is: ",Mcurve_Mline_fit)
    

    return master_curve, master_line, Mcurve_Mline_fit
        



def gather_important_contour_info(contours, height, jaggedError, widthScalar = 1.2):
    prcCntArr = [] # array which will eventually hold the processed contours
    # ^ prcCntArr = Proccessed Contour Array ^
    """
    Proccessed Contour Array, will hold flattened contours, which make them easier to access in loops
    It also sorts contours based on how jagged they are, if they are too jagged they will be filtered out based on jaggedError
    Proccessed Contour Array also sort away contours which are placed in the lower half of the image
    """

    for i, contour in enumerate(contours):
        flatCnt = contour.reshape(-1, 2) # flattening the array 
        pointsX = flatCnt[:, 0] # getting x points for the current contour
        pointsY = flatCnt[:, 1] # getting y points for the current contour
            
        if len(np.unique(pointsX)) < 3: # confirming this specific contour has more than 5 x points to define it
                continue                    # this is important as to fit a polynomial we need at least 3, so 5 increases the accuracy.
            
        if not (np.ptp(pointsX) > np.ptp(pointsY)*widthScalar): # ensures that the contour is wider than it is tall
                continue
                
        x, y, w, h = cv2.boundingRect(contour) # makes a bounding box, to find the location, width and height of the contour
        if y > height * 0.4: # filters out anything in the lower half of the image
            continue
    
        polycoeffs = Polynomial.fit(pointsX, pointsY, deg=2) # fits a 2nd degree polynomial to the contour, to check how jagged the contour is
        expectedY = polycoeffs(pointsX)                      # gets the expected y values from the polynomial for the given x values
        meanErrorY = np.mean(np.abs(pointsY - expectedY))    # checks how far off the actual y values are from the expected y values
    
        if meanErrorY > jaggedError:  # if there is a high error then we skip this contour
            continue 
    
        # Stores contour, error, bbox and points
        prcCntArr.append([i, contour, meanErrorY, [x, y, w, h], pointsX, pointsY])
    if len(prcCntArr) < 1:
            print("-- No valid top edge contours found --")
            prcCntArr = False
    return prcCntArr


def pass_only_higher_contours(prcCntArr):
    """
    removes contours below other contours
    """

    claimedX = set() # tracks X coordinates already claimed by higher contours, set() allows for only unique values, no duplicates.
    # Enforce single Y per X and remove lower stacked contours
    filtered_prcCnt = [] # array to hold clean non-overlapping top contours


    for current in prcCntArr: # loop through all candidate contours
        idx, contour, _ , bbox, pointsX, pointsY = current #gathering the data from prcCntArr
        cx, cy, cw, ch = bbox #forming bbox values
    
        # First we check if the current contour is located at a higher position (lower y val) than previous contours
        AboveExisting = False
        for existing in filtered_prcCnt:
            ex, ey, ew, eh = existing[3] #existing bbox
            overlapX = min(cx + cw, ex + ew) - max(cx, ex) #checks if we have an x overlap with previous contours
            if overlapX > 0 and cy < ey:
                AboveExisting = True
                break

        # Then if the current contour was higher than all previously checked contours:
        if AboveExisting:
            # Trim claimed X points from lower contours already in filtered_prcCnt
            currentXpoints = spanXset(pointsX) #spans the whole contour, and allows only unique x values
            updated_existing = []
            for existing in filtered_prcCnt: #checks all existing contours one after another, to check if they share x 
                epointsX = existing[4]
                epointsY = existing[5]
                keepMask = ~np.isin(epointsX, list(currentXpoints)) # checks if existingPointsX are in the current contour
                if np.sum(keepMask) >= 3: # keep contour only if more or equal to 3 points remain
                    existing = list(existing) # ensuring existing is a list and not a tuple
                    existing[4] = epointsX[keepMask] #only allows the points which are not in a higher contour
                    existing[5] = epointsY[keepMask] #only allows the points which are not in a higher contour
                    existing[3] = trim_bbox(epointsX[keepMask], epointsY[keepMask], bbox) # re-adjusting bbox for the new trimmed contour
                    updated_existing.append(existing)
            filtered_prcCnt = updated_existing    
            
            # Then we also add the current contour to the existing array
            filtered_prcCnt.append(current)
            claimedX.update(currentXpoints) # mark the full spanned X range of this higher contour as claimed
    
        else:
            # Drop points in current contour that already have a higher contour's Y at that X
            keepMask = ~np.isin(pointsX, list(claimedX))
            trimPX = pointsX[keepMask]
            trimPY = pointsY[keepMask]

            if len(trimPX) >= 3: # we need at least 3 points in each contour
                trimCurrent = list(current)
                trimCurrent[4] = trimPX #setting current X to the new trimmed x points
                trimCurrent[5] = trimPY #setting current y to the new trimmed y points
                trimCurrent[3] = trim_bbox(trimPX, trimPY, bbox) # re-adjusting bbox for the new trimmed contour
                filtered_prcCnt.append(trimCurrent)
                claimedX.update(spanXset(trimPX)) # updating claimedX with the new x values

    return filtered_prcCnt

def trim_bbox(tpx, tpy, original):
    if (len(tpx) == 0) or (len(tpy) == 0):
        print("> trim_bbox issue, tpx or tpy has length of 0")
        return original
    x = int(abs(min(tpx)))
    y = int(abs(min(tpy)))
    w = int(abs(max(tpx)-x))
    h = int(abs(max(tpy)-y))

    bbox = [x,y,w,h]
    return bbox




def Check_contour_bbox_gaps(filtered_prcCnt, removeOutliers,width):
    rmvdprcCnt = [] 
    
    for i, item in enumerate(filtered_prcCnt): # iterate over the current contour list
        currX, currY, currW, currH = item[3] # bbox of current contour
        currMid = currX+(currW/2)
        neighbors = 0
    
        for j, neighborItem in enumerate(filtered_prcCnt):
            if i == j: continue # we shouldn't check if our current contour is neighbor to itself
            nX, nY, nW, nH = neighborItem[3]
            nMid = nX+(nW/2)
            xDist = abs(currMid-nMid)
            xDistBounds = max(xDist-(currW/2)-(nW/2),0)
            if xDistBounds > removeOutliers: # check if this neighbor is within acceptable x range
                continue
    
                
            yDist = abs((currY+currH/2) - (nY+nH/2))
            yDistBounds = max(yDist-(currH/2)-(nH/2),0)
            if yDistBounds <= removeOutliers: # check if this neighbor is within acceptable y range
                neighbors += 1
    
        #print("Contour: ",i," x = ",currX+(currH/2),"Neighbors: ",neighbors)
        if (neighbors >= 2) or (currW > width/4):
            rmvdprcCnt.append(item) # keep contour if close to its neighbors
    
    if not rmvdprcCnt:
        print("All Contours removed by filters")
    return rmvdprcCnt


def Contours_based_on_master(contours,masterCurve,MCAllowedOffset):
    # Keep ONLY contours whose points closely follow this master curve
    curveContours = [] # array for final accepted contours matching the curve
    
        
    for cnt in contours: # check all original valid candidates against the master curve
        flatCnt = cnt.reshape(-1, 2) # flattening the contour
        pX = flatCnt[:, 0] # getting x points for the current contour
        pY = flatCnt[:, 1] # getting y points for the current contour
       
        curve_expected_y = masterCurve(pX) # get expected y from master curve for this contour's x points
        yComparements = (pY - curve_expected_y) # calculates y displacements and relations
        meanPlacement = np.mean(yComparements) # gets the mean, if this is negative then the contour is above the master curve
        if meanPlacement < 0:
            curveContours.append(cnt) # accept contour if it closely follows the master trend line
            continue


        distance = np.mean(np.abs(yComparements)) # calculate absolute distance from master curve
    
        if distance < MCAllowedOffset:  # Max pixel deviation from the master curve
            curveContours.append(cnt) # accept contour if it closely follows the master trend line

    return curveContours







def spanXset(xVal, tol=0):
    if len(xVal) == 0:
        return set()
    x_min = int(np.min(xVal)) - tol
    x_max = int(np.max(xVal)) + tol
    return set(range(x_min, x_max + 1))


def flip_contour_vertically(contour, height):
    # Vertically mirrors/flips a contour array 
    
    flipped_cnt = contour.copy()
    # Flips the Y coordinate: new_y = height - 1 - old_y.
    flipped_cnt[:, 0, 1] = height - 1 - flipped_cnt[:, 0, 1] 
    return flipped_cnt

def flip_all_contours(contours, height):
    #Flips a list of contours vertically.
    newContours = [flip_contour_vertically(cnt, height) for cnt in contours]
    return newContours




def bilateral(image):
    bilateral = cv2.bilateralFilter(image,7,30,20)
    # Bilateral works like a gaussion but also weights higher if colors are similar
    return bilateral


def trimSide(image,sideLength=100): # trims the sides of an image by sisdeLength amount (in pxs)
    img = np.array(image.copy()) #makes a copy so the original isn't affected
    trim = img[:,sideLength:-sideLength]
    return trim


def edgeDetection(img, lowThreshold=50, highThreshold=150): # uses canny edge detection 
    edges = cv2.Canny(img, lowThreshold, highThreshold)
    return edges



def lightRemoval(img,wanted):                       # attempts to remove major light shadows and light effects on the image
    ksize=(img.shape[1]//2|1,img.shape[0]//2|1)     # size of the kernel to be used on the image
    blur = cv2.GaussianBlur(img,ksize,0)
    # I(x,y)=R(x,y)+S(x,y) (I = Image, S = Shadow, R = Removed shadows)
    # Bluring I with G gets an estimated(S)=I/G*mean(G) (S = Shadows, G = Gaussian, I = Image)
    blur32=np.float32(blur)
    newImg=np.float32(img)*wanted/np.maximum(blur32,1.0) #I(x,y)/S(x,y) = R(x,y) Using wanted to scale the image by the wanted mean

    return np.clip(newImg, 0, 255).astype(np.uint8)



def contourSegmentation(img): # finds edges and creates contours from them
    edged = edgeDetection(img)

    # Gather contours using cv2 function. ignore child contours keep the most externals and give a simple hierarchy.
    contours, hierarchy = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) 
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy() #checks if image is grayscale and converts it into BGR

    out = cv2.drawContours(out, contours, -1, (0, 255, 255), 2) # draws contours onto the output image
    
    return out, contours

   

    
    



def testingImg(changed,img,NameChanged="changed",Name="OG",sizeX=800,sizeY=600):
    showImg(img,Name,sizeX=800,sizeY=600)
    showImg(changed,NameChanged,sizeX=800,sizeY=600)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def showImg(img,Name="default",sizeX=800,sizeY=600):
    cv2.namedWindow(Name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(Name, sizeX, sizeY)
    cv2.imshow(Name,img)




def main():
    file = r"/home/captiveraptor/Documents/reblade-data (1)/REBLADE_Rated_Images/REBLADE_Rated_Images/frame_000028_BV1.png"
    file2 = r"/home/captiveraptor/Documents/reblade-data (1)/REBLADE_Rated_Images/REBLADE_Rated_Images/frame_000056.png"
    img = cv2.imread(str(file))
    imgFrame2 = cv2.imread(str(file2))
    if img  is None:
        raise FileNotFoundError(f"cv2 could not read: {file} or {file2}")
    if imgFrame2 is None:
        raise FileNotFoundError(f"cv2 could not read: {file} or {file2}")
    print(img.shape)
    print(imgFrame2.shape)

    img2=img.copy()
    img = trimSide(img2,sideLength=410)
    imgFrame2 = trimSide(imgFrame2,sideLength=410)
    testingImg(img,imgFrame2,"frame1","frame2")

    #light removal vs clahe
    newImg=lightRemoval(img)
    claheTest = img.copy()
    claheTest = cv2.cvtColor(claheTest, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    claheTest = clahe.apply(claheTest)


    edgy = edgeDetection(claheTest,50,255)
    secondEdgy = edgeDetection(newImg)



    gray = cv2.cvtColor(newImg, cv2.COLOR_BGR2GRAY)
    #Testing histogram equalization to see if it helps
    equ = cv2.equalizeHist(gray)
    res = np.hstack((gray, equ))

    edge =  cv2.threshold(equ, 130, 255, cv2.THRESH_BINARY_INV)[1]    
    testingImg(claheTest,img,"CLAHE","Original")
    showImg(res,'res.png')
    testingImg(edge,claheTest,"Thresholded Histogram Equalization","Original")
    testingImg(edgy,claheTest,"Edgy","Clahetest")
    testingImg(secondEdgy,edgy,"Second Edgy","edgy")

    img1Zoom,data = boxCompare(secondEdgy)
    testingImg(img1Zoom,edgy,"Zoom","img")

    trim1,trim2=compareImageValueThresholdEdges(newImg,claheTest)
    testingImg(trim1,trim2,"TRIM 1!!!!!","TRIM 2")

    plt.figure()
    plt.hist(img.ravel(),256,[0,256])
    plt.title("Histogram for original image")

    plt.figure()
    plt.hist(claheTest.ravel(),256,[0,256])
    plt.title("Histogram for CLAHE image")

    plt.figure()
    plt.hist(newImg.ravel(),256,[0,256])
    plt.title("Histogram for lightRemoval image")

    plt.figure()
    plt.hist(edge.ravel(),256,[0,256])
    plt.title("Histogram for edge detection image")

    plt.show()





def overlay(img1, img2, alpha=0.5):
    "Makes an overlay of 2 pictures which must be the same size"
    if img1.ndim == 2:
        img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
    if img2.ndim == 2:
        img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    return cv2.addWeighted(img1, alpha, img2, 1 - alpha, 0)




def gausian(image, kernel = 5): # insert kernel size
    image = np.array(image,np.uint8)
    if not (kernel % 2):  kernel = kernel+1
    kernel = [kernel,kernel]
    return cv2.GaussianBlur(image,kernel,0)


def to_gray(img):
    if img.ndim == 2:
            return img
    if img.shape[2] == 1:
            return img[:, :, 0]
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


"""This Class will be used to find comparisons between edges and thresholded images. 
The purpose of this is to find the alignment between two images."""
def compareImageValueThresholdEdges(img1, img2):
    """Finding alignments between two images by comparing the edge of one image and the 
    binaray threshold of the other image."""
    edges1 = edgeDetection(img1)
    edges2 = edgeDetection(img2)
    thresh1 = cv2.threshold(img1, 100, 255, cv2.THRESH_BINARY)[1]
    thresh2 = cv2.threshold(img2, 100, 255, cv2.THRESH_BINARY)[1]
 
    boxed,data,connected = boxCompare(edges1)
 
    x,y,w,h,area = datakey(data)
    trim1=img1.copy()
    trim2=img2.copy()
    trim1 = trim1[y:y+h,x:x+w]
    trim2 = trim2[y:y+h,x:x+w]
 
    showImg(trim1,"OG")
    print(f'pixexl size is from:{x,y} to {x+w,y+h}')
 
    size=200
    print(f'x length is: {x+w-x}')
    print(f'y length is: {y+h-y}')
    print(f'the size is: {size}')
    if (x+w-x)<size and (y+h-y)<size:
        print("THERE IS PROBABLY NO CATEGORY 3 OR 4 ON THIS PICTURE")
 
    else:
        print("Probably CATEGORY 3 OR 4")
 
 
    trim1 = to_gray(trim1)
    trim2 = to_gray(trim2)
 
    __,trim1=cv2.threshold(trim1,100,150,cv2.THRESH_BINARY)
    __,trim2=cv2.threshold(trim2,100,150,cv2.THRESH_BINARY)
 
    trim1 = cv2.morphologyEx(trim1, cv2.MORPH_OPEN,(7,7))
    showImg(trim1,"Thresholded")
 
    cv2.cvtColor(trim1,cv2.COLOR_GRAY2BGR)
    trim1, contours = contourSegmentation(trim1)
 
    thresh1=thresh1[y:y+h,x:x+w]
 
    return trim1,trim2
 
 
def findLayerBounderies(cca,gray):
    """needs data from CCA and an img so it can attempt to return a direct value this value will be and indication
    of which class it think it is"""
    filteredMask=np.zeros_like(gray)
    number, labels, stats, _ = cca
    sizes = np.sort(np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]))[::-1]
    print(number, sizes[:20])
 
    for i in range(1,cca[0]):
        x, y, w, h, area = cca[2][i]
 
        # Filtrér meget små områder
        if area < 15:
            continue
 
        # Beregn forholdet mellem længde og bredde
        aspect_ratio = max(w, h) / max(1, min(w, h))
 
        # Behold primært aflange områder
        if max(w, h) < 18 or aspect_ratio < 1:
            continue
 
        filteredMask[cca[1] == i] = 255
    
 
    return filteredMask



def LayerBounderiesCatDetermin(data,cca,img):
    gray=to_gray(img)
    maskBound=findLayerBounderies(cca,gray)
    lines=BounderiesCandidates(data,cca,maskBound)

    out, contours = contourSegmentation(maskBound)


    # placeholder rule: decide from the long structures that survived
    longest = max((cv2.arcLength(c, False) for c in contours), default=0)
    return lines,out,(3 if longest > 200 else 1)



def BounderiesCandidates(data,cca,lines,minLengthRatio=0.):
    out=lines.copy()
    out=cv2.cvtColor(out,cv2.COLOR_GRAY2BGR)
    number,label,stats,__=cca
    x,y,w,h,area=datakey(data)
    out=out[y:y+h,x:x+w]

    inside = []
    for i in range(1,number-1):
        x1, y1, w1, h1, area1 = stats[i]
        cx, cy = x1 + w1 // 2, y1 + h1 // 2
        if area1 > 300 and x < cx < x + w and y < cy < y + h:
            inside.append((int(cx), int(cy)))

    inside.sort()
    for p1, p2 in zip(inside, inside[1:]):
        p1Local = (p1[0] - x, p1[1] - y)
        p2Local = (p2[0] - x, p2[1] - y)
        cv2.line(out, p1Local, p2Local, (0, 255, 255), 2)
    
    return out

def matchPrevLayer():
    pass



 
 
def boxCompare(edges1,img,contours2):
    """Finding the bounding box of an image to find where we need to look after damages"""
 
    """conectedcomponentsWithStats runs a grassfire algorithm to find connectivity in the image.
    The output one gets is 4 elements, the first number is the number of connected components.
    The second is a Label which is the id of the connected components part.
    the third is the stats in which the location of the connected components is given in form of x,y,w,h,area.
    the last is the center of the connected components via X and Y (x,y)"""

    #making a kernel to use of a tophat morphological operation to reduce noise and find the connected components more easily
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    tophat = cv2.morphologyEx(edges1, cv2.MORPH_TOPHAT, kernel)
 
    connected1 = cv2.connectedComponentsWithStats(tophat, 8, cv2.CV_16U)
 


    # The following code is used to check if any of the connected components overlap with each other. 
    # If they do, they are merged into a single bounding box.
    
    #confirmation if any of the connected components overlap with each other
    overlapConfirmation = False
    overlapCount =0
    #amount of connected component runs there has been made
    overlapArr=[]
 
    for i in range(1, connected1[0]):
        x,y,w,h,area = connected1[2][i]
 
        j=0
        #overlapArr only runs if the for loop has run atleast once.
        while j < len(overlapArr):
            ox,oy,ow,oh,oarea = overlapArr[j]

            #cheking if the previous and current connected components overlap with each other.
            if ox < x+w and ox + ow > x and oy < y+h and oy + oh > y: 

                #makes a new  bounding box for the two overlapping connected components.
                newX = min(x, ox)
                newY = min(y, oy)
                newW = max(x + w, ox + ow) - newX
                newH = max(y + h, oy + oh) - newY


                x,y,w,h,area=newX,newY,newW,newH,area+oarea
                #deletes the j'th element of the overlapArr list, which is the previous connected component that overlapped with the current one.
                overlapArr.pop(j)
                overlapConfirmation = True
                overlapCount += 1
                j=0
            else:
                j+=1
 
        overlapArr.append((x,y,w,h,area))
 
    data=[] # aray of the bounding boxes and area of the connected components
    out = cv2.cvtColor(tophat, cv2.COLOR_GRAY2BGR)
    for (x, y, w, h, area) in overlapArr:
        if (boxHasContent(img,(x,y,w,h),contours2)):
            # creates rectangles which represtents the given bounding boxes
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 255), 2)
            if area < 1: area = 1 #if a circumstance it would near 0 then it would be set to 1 to avoid any errors in the future.

            data.append((x,y,w,h,area)) # appends the bounding box and area to the data array
    print("Overlap Confirmation:",overlapConfirmation)
    print("Overlap Count:",overlapCount)

    
    #xD,yD,wD,hD,areaD=datakey(data)      
    #print("Biggest area is:", areaD)
 
    return out,data,connected1
 

        
        
def boxHasContent(img, box,contours2):
    """Returns false if no contour lies inside the box, else True."""
    x, y, w, h = box[:4]
    for c in contours2:
        cx, cy, cw, ch = cv2.boundingRect(c)
        #find the center of the contour
        mx, my = cx + cw // 2, cy + ch // 2

        #checks if the center of the contour is inside the box, if it is then it returns True
        if x <= mx < x + w and y <= my < y + h:
            return True
    return False


def datakey(data):
    bigArea = 0
    areaKey = 0
    #runs through the data array to find the bounding box with the largest area
    for i in range(len(data)):
        x,y,w,h,area = data[i]

        if (area>bigArea):
            #gives an indexkey to the bounding box with the largest area
            bigArea=area
            areaKey=i
    if areaKey < len(data): #makes sure that the areaKey is within the bounds of the data array
        #takes the biggest bounding box and area and returns it
        x,y,w,h,area = data[areaKey]
    else:
        print("Issue while getting datakey, length of data is: ",len(data)) 
        return None
    return data[areaKey]
            

        


        








if __name__ == "__main__":
    main()
