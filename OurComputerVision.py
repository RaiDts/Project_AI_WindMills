import cv2 
import sys
import numpy as np
from matplotlib import pyplot as plt
from numpy.polynomial import Polynomial

"USE FOR YOLO"
"""Camera(Useless) → Greyscale pipeline(Useless) → Edge detection → Contour segmentation → ML
feature analysis → Machine learning classification"""


def advanced_contour_Removal(image, contours):
    width = image.shape[1]
    height = image.shape[0]
    prcCntArr = []
    
    # 1. First Pass: Collect all valid smooth contour pieces in the upper half
    for i, contour in enumerate(contours):
        flatCnt = contour.reshape(-1, 2)
        pointsX = flatCnt[:, 0]
        pointsY = flatCnt[:, 1]
        
        if len(np.unique(pointsX)) < 5:
            continue
        
        if not (np.ptp(pointsX) > np.ptp(pointsY)):
            continue
            
        x, y, w, h = cv2.boundingRect(contour)
        if y > height * 0.5:
            continue

        polycoeffs = Polynomial.fit(pointsX, pointsY, deg=2)
        expectedY = polycoeffs(pointsX)
        meanErrorY = np.mean(np.abs(pointsY - expectedY))

        if meanErrorY > 2:
            continue 

        # Store contour, error, bbox, points, and its horizontal center (x_center)
        x_center = x + w / 2
        prcCntArr.append([i, contour, meanErrorY, [x, y, w, h], pointsX, pointsY, x_center])

    if len(prcCntArr) < 1:
        print("-- No valid top edge contours found --")
        return image.copy()
    
    # 2. OUTLIER PRUNING: Keep only contours that form a dense, continuous horizontal chain.
    # This automatically drops isolated stray dots (like the one on the far right).
    # Sort candidates by their horizontal position (X center)
    prcCntArr.sort(key=lambda item: item[6])
    
    # Filter out fragments that are heavily isolated horizontally from neighbors
    # (If a fragment is separated by a massive X-gap from all other fragments, drop it)
    filtered_prcCnt = [prcCntArr[0]]
    for i in range(1, len(prcCntArr)):
        gap = prcCntArr[i][6] - prcCntArr[i-1][6]
        # If the gap between neighboring contour centers is too large (e.g., > 15% of width), 
        # assume everything after it is an isolated outlier/dot and break/discard.
        if gap > (width * 0.15):
            # If our accumulated chain is already substantial, stop adding disconnected right-side noise
            if len(filtered_prcCnt) >= 2:
                break
        filtered_prcCnt.append(prcCntArr[i])

    # 3. Extract points ONLY from the clean, validated main chain
    all_top_x = np.concatenate([item[4] for item in filtered_prcCnt])
    all_top_y = np.concatenate([item[5] for item in filtered_prcCnt])
    
    # Use a 1st-degree (linear/sloping) fit if the edge is mostly straight, 
    # or keep deg=2 now that outliers are gone so it won't parabola-arch.
    master_curve = Polynomial.fit(all_top_x, all_top_y, deg=1) # deg=1 prevents parabolic bowing entirely!

    # 4. Second Pass: Keep ONLY contours whose points closely follow this master curve
    top_contours = []
    out = image.copy()
    
    for item in prcCntArr:
        contour = item[1]
        pX, pY = item[4], item[5]
        
        curve_expected_y = master_curve(pX)
        distances = np.abs(pY - curve_expected_y)
        
        if np.mean(distances) < 6:  # Max 6 pixels deviation from trend line
            top_contours.append(contour)

    # 5. Visualize the Master Curve across the image width
    plot_x = np.arange(0, width, dtype=np.int32)
    plot_y = master_curve(plot_x)
    
    valid_idx = (plot_y >= 0) & (plot_y < height) & (~np.isnan(plot_y))
    plot_x = plot_x[valid_idx]
    plot_y = plot_y[valid_idx].astype(np.int32)
    
    curve_points = np.stack((plot_x, plot_y), axis=-1).reshape((-1, 1, 2))
    cv2.polylines(out, [curve_points], isClosed=False, color=(255, 0, 0), thickness=2)

    # 6. Draw the successfully tracked top edge in GREEN
    if top_contours:
        cv2.drawContours(out, top_contours, -1, (0, 255, 0), 2)
        
    return out


def boxes_almost_overlap_top(box1, box2, pad_x=20, max_downward_shift=3):
    """
    Specialized overlap check for the top edge:
    Allows wide horizontal chaining (pad_x), but strictly restricts 
    jumping downwards to parallel lines underneath.
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Horizontal check with padding
    overlap_x = (x1 - pad_x <= x2 + w2) and (x2 - pad_x <= x1 + w1)
    
    # Vertical check: Prevent jumping down significantly. 
    # box2 cannot be much lower than box1 (+max_downward_shift pixels)
    # and they must share a vertical band.
    vertical_diff = y2 - y1
    is_not_too_low = vertical_diff <= max_downward_shift
    
    # Also ensure they don't drift completely apart vertically
    overlap_y = abs(y1 - y2) <= 8 and (y1 - 5 <= y2 + h2)
    
    return overlap_x and is_not_too_low and overlap_y


def get_top_connected_group(seed_index, prcCntArr, pad_x=25):
    """Finds top edge contours while strictly preventing downward bleeding."""
    visited = {seed_index}
    queue = [seed_index]
    group = []

    while queue:
        curr_idx = queue.pop(0)
        group.append(prcCntArr[curr_idx])
        curr_box = prcCntArr[curr_idx][3]  # [x, y, w, h]

        for other_idx, other_item in enumerate(prcCntArr):
            if other_idx not in visited:
                # Use stricter downward restriction for the top edge
                if boxes_almost_overlap_top(curr_box, other_item[3], pad_x=pad_x, max_downward_shift=4):
                    visited.add(other_idx)
                    queue.append(other_idx)

    return group





def bilateral(image):
    # This is slow, so may not be too useful if we want to be fast
    bilateral = cv2.bilateralFilter(image,-1,30,50)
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

        connected1=cv2.connectedComponentsWithStats(trim1)
        connected2=cv2.connectedComponents(trim2)
        """
        for i in range(y+h):
            for j in range(x+w):
               """ 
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
