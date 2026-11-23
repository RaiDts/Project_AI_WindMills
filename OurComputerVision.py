import cv2 
import sys
import numpy as np
from matplotlib import pyplot as plt
from numpy.polynomial import Polynomial

"USE FOR YOLO"
"""Camera(Useless) → Greyscale pipeline(Useless) → Edge detection → Contour segmentation → ML
feature analysis → Machine learning classification"""


def advanced_contour_Removal(image, contours, jaggedError = 8, MCAllowedOffset = 10, MCmaxlinefit = 120 ,preventRecursion = False):
    removeOutliers = 50 # contours which are more than this amount of pixels away from other contours will not affect the master curve
    width = image.shape[1] # width of image
    height = image.shape[0] # height of image
    prcCntArr = [] # array which will eventually hold the processed contours
    
    for i, contour in enumerate(contours):
        flatCnt = contour.reshape(-1, 2) # flattening the array 
        pointsX = flatCnt[:, 0] # getting x points for the current contour
        pointsY = flatCnt[:, 1] # getting y points for the current contour
        
        if len(np.unique(pointsX)) < 3: # confirming this specific contour has more than 5 x points to define it
            continue                    # this is important as to fit a polynomial we need at least 3, so 5 increases the accuracy.
        
        if not (np.ptp(pointsX) > np.ptp(pointsY)*0.8): # ensures that the contour is wider than it is tall
            continue
            
        x, y, w, h = cv2.boundingRect(contour) # makes a bounding box, to find the location, width and height of the contour
        if y > height * 0.5: # filters out anything in the lower half of the image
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
        if preventRecursion:
            return image.copy(), False
        else:
            print("Searching for lower edge...")
            flipped = flip_all_contours(contours, height)
            output, detection = advanced_contour_Removal(cv2.flip(image,0), flipped, jaggedError = jaggedError, MCAllowedOffset = MCAllowedOffset,MCmaxlinefit = MCmaxlinefit, preventRecursion = True)
            if detection:
                print("Found edge")
            else:
                print("No edge found - don't use advanced contour result.") 
            return cv2.flip(output,0), detection
        
    
    # Sort candidates by their horizontal position (X position)
    prcCntArr.sort(key=lambda item: item[3][0])

    # Enforce single Y per X and remove lower stacked contours
    filtered_prcCnt = [] # array to hold clean non-overlapping top contours
    claimedX = set() # tracks X coordinates already claimed by higher contours, set() allows for only unique values, no duplicates.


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
        
        if AboveExisting:
            # Trim claimed X points from lower contours already in filtered_prcCnt
            currentXpoints = spanXset(pointsX) #spans the whole contour, and allows only unique x values
            updated_existing = []
            for existing in filtered_prcCnt:
                epointsX = existing[4]
                epointsY = existing[5]
                keepMask = ~np.isin(epointsX, list(currentXpoints)) # checks if existingPointsX are in the current contour
                if np.sum(keepMask) >= 3: # keep contour only if more or equal to 3 points remain
                    existing = list(existing) # ensuring existing is a list and not a tuple
                    existing[4] = epointsX[keepMask] #only allows the points which are not in a higher contour
                    existing[5] = epointsY[keepMask] #only allows the points which are not in a higher contour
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

            if len(trimPX) >= 3:
                trimCurrent = list(current)
                trimCurrent[4] = trimPX
                trimCurrent[5] = trimPY
                filtered_prcCnt.append(trimCurrent)
                claimedX.update(spanXset(trimPX))

    # next we filter based on how close each contour is to each other, but we need to sort it again
    filtered_prcCnt.sort(key=lambda item: item[3][0])

    rmvdprcCnt = [] 

    for i, item in enumerate(filtered_prcCnt): # iterate over the current contour list
        # check for first and last item
        has_prev = i > 0
        has_next = i < len(filtered_prcCnt) - 1

        currX, currY, currW, currH = item[3] # bbox of current contour

        closeToPrev = True
        if has_prev:
            prevX, prevY, prevW, prevH = filtered_prcCnt[i - 1][3] # previous contour bbox
            gapBetweenX = max(0,currX - (prevX + prevW)) # checks how much pixel space is between the x values, min val of 0
        
            gapBetweenY = max(0, currY - (prevY + prevH), prevY - (currY + currH)) # checks if y is higher or lower than previous
            closeToPrev = np.sqrt(gapBetweenX**2+gapBetweenY**2) < removeOutliers #we check the distance from one contour to the other

        closeToNext = True
        if has_next:
            nextX, nextY, _, nextH = filtered_prcCnt[i + 1][3] # next contour left edge
            gapBetweenX = max(0,nextX - (currX + currW)) # checks how much pixel space is between the x values, min val of 0
            gapBetweenY = max(0, nextY - (currY + currH), currY - (nextY + nextH)) # checks if y is higher or lower than next
            closeToNext = np.sqrt(gapBetweenX**2+gapBetweenY**2) < removeOutliers

        if closeToPrev and closeToNext:
            rmvdprcCnt.append(item) # keep contour if close to its neighbors

    filtered_prcCnt = rmvdprcCnt # replace with distance-filtered list

    if not filtered_prcCnt:
        print("-- All candidates filtered out --") # techincally an error, shouldn't happen.
        return image.copy(), False

    # Extract points ONLY from the clean, validated main chain
    all_top_x = np.concatenate([item[4] for item in filtered_prcCnt]) # combines all x points from filtered contours
    all_top_y = np.concatenate([item[5] for item in filtered_prcCnt]) # combines all y points from filtered contours
    
    # Fit a master curve across all top filtered points now that lower duplicates are gone
    master_curve = Polynomial.fit(all_top_x, all_top_y, deg = 2) # fits a 2nd degree polynomial as the master trend line

    # with the master_curve we need to check if it is accurate, we know the curve should be close to a straight line
    master_line = Polynomial.fit(all_top_x,all_top_y, deg = 1) # straight line through the points

    plot_x = np.arange(0, width, dtype=np.int32) # generate all x coordinates across image width

    #checking if the line and curve match closely
    Mcurve_Mline_fit = np.mean(np.abs(master_curve(plot_x)-master_line(plot_x)))
    print("Advanced Contour Master Curve to Master line fit is: ",Mcurve_Mline_fit)

    if Mcurve_Mline_fit >  MCmaxlinefit: # checks if the a coefficient of the master curve is higher than allowed
        print("Coefficient error - polynomial doesn't fit.")
        if preventRecursion:
            trustBool = False 
        else:
            print("Looking for bottom edge instead...")
            flipped = flip_all_contours(contours, height) # flips all contours vertically
            output, detection = advanced_contour_Removal(cv2.flip(image,0), flipped, jaggedError = jaggedError, MCAllowedOffset = MCAllowedOffset,MCmaxlinefit = MCmaxlinefit, preventRecursion = True)
            if detection:
                print("Found edge")
            else:
                print("No edge found - don't use advanced contour result.") 
            return cv2.flip(output,0), detection
    else: trustBool = True
            
    # Second Pass: Keep ONLY contours whose points closely follow this master curve
    top_contours = [] # array for final accepted contours matching the curve
    out = image.copy() # create a copy of the image to draw on
    
    for item in prcCntArr: # check all original valid candidates against the master curve
        contour = item[1]
        pX, pY = item[4], item[5]
        
        curve_expected_y = master_curve(pX) # get expected y from master curve for this contour's x points
        distances = np.abs(pY - curve_expected_y) # calculate absolute distance from master curve
        
        if np.mean(distances) < MCAllowedOffset:  # Max pixel deviation from the master curve
            top_contours.append(contour) # accept contour if it closely follows the master trend line

    # Visualize the Master Curve and Master Line across the image width:

    # 1. Master Curve (deg=2) in BLUE
    curve_y = master_curve(plot_x) # evaluate master curve at every x coordinate
    valid_curve = (curve_y >= 0) & (curve_y < height) & (~np.isnan(curve_y)) # filter valid points within image bounds
    curve_points = np.stack((plot_x[valid_curve], curve_y[valid_curve].astype(np.int32)), axis=-1).reshape((-1, 1, 2)) # format points for cv2.polylines
    cv2.polylines(out, [curve_points], isClosed=False, color=(255, 0, 0), thickness=2) # draw master curve in BLUE

    # 2. Master Line (deg=1) in YELLOW (or use (128, 128, 128) for GRAY)
    line_y = master_line(plot_x) # evaluate master line at every x coordinate
    valid_line = (line_y >= 0) & (line_y < height) & (~np.isnan(line_y)) # filter valid points within image bounds
    line_points = np.stack((plot_x[valid_line], line_y[valid_line].astype(np.int32)), axis=-1).reshape((-1, 1, 2)) # format line points for cv2.polylines
    cv2.polylines(out, [line_points], isClosed=False, color=(100, 170, 200), thickness=2) # draw master line in orange ish color

    # Draw the successfully tracked top edge in RED
    if top_contours:
        cv2.drawContours(out, top_contours, -1, (0, 0, 255), 2) # draw filtered top contours in Red (these contours are the ones to be removed)

    if filtered_prcCnt:
        # Draw in the trimmed and filtered contours, which will also be removed, but these helped create the master curve
        for item in filtered_prcCnt:
            tx, ty = item[4], item[5]
            if len(tx) > 0:
                trimmed_pts = np.stack((tx.astype(np.int32), ty.astype(np.int32)), axis=-1).reshape((-1, 1, 2))
                cv2.polylines(out, [trimmed_pts], isClosed=False, color=(255, 255, 0), thickness=2)
        
    return out, trustBool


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
    # This is slow, so may not be too useful if we want to be fast
    bilateral = cv2.bilateralFilter(image,7,30,20)
    return bilateral


def trimSide(image,sideLength=100):
    img = np.array(image.copy())
    trim = img[:,sideLength:-sideLength]
    return trim


def edging(img, lowThreshold=50, highThreshold=150):
    edges = cv2.Canny(img, lowThreshold, highThreshold)
    return edges



def lightRemoval(img):
    ksize=(img.shape[1]//2|1,img.shape[0]//2|1)
    blur = cv2.GaussianBlur(img,ksize,0)
    #I(x,y)=R(x,y)+S(x,y) where S is shadows  by bluring we wipe out the details. 
    #So by bluring it we get estimated(S)=G*I
    blur32=np.float32(blur)
    newImg=np.float32(img)*blur32.mean()/np.maximum(blur32,1.0) #I(x,y)/S(x,y) = R(x,y)
    return np.clip(newImg, 0, 255).astype(np.uint8)



def contourSegmentation(img):
    edged = edging(img)
    contours, hierarchy = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()



    # find the longest contour
    high_length = max((cv2.arcLength(c, closed=True) for c in contours), default=0)
    print("Highest arc length:", high_length)

    out = img.copy()
    out = cv2.drawContours(out, contours, -1, (0, 255, 255), 2)
    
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
    file = r"/home/captiveraptor/Documents/reblade-data (1)/REBLADE_Rated_Images/REBLADE_Rated_Images/frame_000000_BV1.png"
    file2 = r"/home/captiveraptor/Documents/reblade-data (1)/REBLADE_Rated_Images/REBLADE_Rated_Images/frame_000028_BV1.png"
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


    edgy = edging(claheTest,50,255)
    secondEdgy = edging(newImg)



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

    comp = CompareImageThresholdEdges(newImg,edge)
    img1Zoom,data = comp.boxCompare()
    comp.compareImageValueThresholdEdges()
    testingImg(img1Zoom,edgy,"Zoom","img")

    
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




def gausian(image, kernel = 5): # insert kernel size
    image = np.array(image,np.uint8)
    if not (kernel % 2):  kernel = kernel+1
    kernel = [kernel,kernel]
    return cv2.GaussianBlur(image,kernel,0)



"""This Class will be used to find comparisons between edges and thresholded images. 
The purpose of this is to find the alignment between two images."""

class CompareImageThresholdEdges:
    def __init__(self,img1,img2):
        self.img1 = img1
        self.img2 = img2
        self.edges1 = edging(img1)
        self.edges2 = edging(img2)
        self.thresh1 = cv2.threshold(img1, 100, 255, cv2.THRESH_BINARY)[1]
        self.thresh2 = cv2.threshold(img2, 100, 255, cv2.THRESH_BINARY)[1]
    
    
    def compareImageValueThresholdEdges(self):
        """Finding alignments between two images by comparing the edge of one image and the 
        binaray threshold of the other image."""
        img1=self.img1
        img2=self.img2



        boxed,data = self.boxCompare()

        bigArea = 0
        areaKey = 0
        for i in range(len(data)):
            x,y,w,h,area = data[i]
            if (area>bigArea):
                bigArea=area
                areaKey=i

        x,y,w,h,area = data[areaKey]
        trim1=img1.copy()
        trim2=img2.copy()
        trim1 = trim1[y:y+h,x:x+w]
        trim2 = trim2[y:y+h,x:x+w]


        print(f'pixexl size is from:{x,y} to {x+w,y+h}')

        size=200
        print(f'x length is: {x+w-x}')
        print(f'y length is: {y+h-y}')
        print(f'the size is: {size}')
        if (x+w-x)<size and (y+h-y)<size:
            print("THERE IS PROBABLY NO CATEGORY 3 OR 4 ON THIS PICTURE")

        else:
            print("CATEGORY 3 OR 4")

        def to_gray(img):
            if img.ndim == 2:
                return img
            if img.shape[2] == 1:
                return img[:, :, 0]
            if img.shape[2] == 4:
                return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        trim1 = to_gray(trim1)
        trim2 = to_gray(trim2)



        __,trim1=cv2.threshold(trim1,50,150,cv2.THRESH_BINARY)
        __,trim2=cv2.threshold(trim2,50,150,cv2.THRESH_BINARY)
        connected1=cv2.connectedComponentsWithStats(trim1,8,cv2.CV_32S)
        connected2=cv2.connectedComponentsWithStats(trim2,8,cv2.CV_32S)
        """
        for i in range(y+h):
            for j in range(x+w):
               """ 
        size=(y+h-y)*(x+w-x)
        for i in range(connected1[0]):
            x1,y1,w1,h1,area1=connected1[2][i]
            x2,y2,w2,h2,area2=connected2[2][i]
            frac1=area1/size*100
            frac2=area2/size*100
            print(f"the number{i}, the percentage 1:{frac1}, the percentage 2:{frac2}")
            if (frac1<6):
                print("percentage limiter reached potential Category 4")
                cv2.rectangle(trim1, (x1, y1), (x1 + w1, y1 + h1), (255, 0, 255), 2)




        return       
        


    def boxCompare(self):
        """Finding the bounding box of the two images and comparing them."""


        """conectedcomponentsWithStats runs a grassfire algorithm to find connectivity in the image.
        The output one gets is 4 elements, the first number is the number of connected components.
        The second is a Label which is the id of the connected components part.
        the third is the stats in which the location of the connected components is given in form of x,y,w,h,area.
        the last is the center of the connected components via X and Y (x,y)"""
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        tophat = cv2.morphologyEx(self.edges1, cv2.MORPH_TOPHAT, kernel)

        connected1 = cv2.connectedComponentsWithStats(tophat, 8, cv2.CV_32S)

        overlapConfirmation = False
        overlapCount =0
        overlapArr=[]
        for i in range(1, connected1[0]):
            x,y,w,h,area = connected1[2][i]
        

            j=0
            while j < len(overlapArr):
                ox,oy,ow,oh,oarea = overlapArr[j]
                
                if ox < x+w and ox + ow > x and oy < y+h and oy + oh > y:

                    newX = min(x, ox)
                    newY = min(y, oy)
                    newW = max(x + w, ox + ow) - newX
                    newH = max(y + h, oy + oh) - newY
                    x,y,w,h,area=newX,newY,newW,newH,area+oarea
                    overlapArr.pop(j)         
                    overlapConfirmation = True
                    overlapCount += 1
                    j=0
                else:
                    j+=1
            
            overlapArr.append((x,y,w,h,area))

        data=[]
        out = cv2.cvtColor(tophat, cv2.COLOR_GRAY2BGR) 
        for (x, y, w, h, area) in overlapArr:
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 255), 2)
            data.append((x,y,w,h,area))


        print("Overlap Confirmation:",overlapConfirmation)
        print("Overlap Count:",overlapCount)

        return out,data
    
        
        
        
            

            

        


        
    









if __name__ == "__main__":
    main()
