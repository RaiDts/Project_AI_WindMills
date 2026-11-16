import cv2 
import sys
import numpy as np
from matplotlib import pyplot as plt


"USE FOR YOLO"
"""Camera(Useless) → Greyscale pipeline(Useless) → Edge detection → Contour segmentation → ML
feature analysis → Machine learning classification"""


def advanced_contour_Removal(image,contours):
    # This function removes wrong contour/edge detections
    width = image.shape[1]
    height = image.shape[0]
      
    for contour in contours:
        #Flattens out contour array so the middle is removed
        flatCnt = contour.reshape(-1,2)
        pointsX = flatCnt[:,0] # gets x values of all points
        pointsY = flatCnt[:,1] # gets y values of all points            
        if (np.ptp(pointsX) > np.ptp(pointsY)): # check if x values of the contour are higher spread than y values
            x, y, w, h = cv2.boundingrect(contour)
            polycoeffs = np.polyfit(pointsX, pointsY, deg=2);   
            expectedY = np.polyval(polycoeffs,pointsX)
            




    return



def bilateral(image):
    # This is slow, so may not be too useful if we want to be fast
    bilateral = cv2.bilateralFilter(image,-1,30,50)
    return bilateral


def trimSide(image):
    img = np.array(image.copy())
    trim = img[:,100:-100]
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
    img = cv2.imread(str(file))
    if img is None:
        raise FileNotFoundError(f"cv2 could not read: {file}")
    print(img.shape)

    #light removal vs clahe
    newImg=lightRemoval(img)
    claheTest = newImg.copy()
    claheTest = cv2.cvtColor(claheTest, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    claheTest = clahe.apply(claheTest)


    edgy = edging(claheTest)
    secondEdgy = edging(newImg)




    gray = cv2.cvtColor(newImg, cv2.COLOR_BGR2GRAY)
    #Testing histogram equalization to see if it helps
    equ = cv2.equalizeHist(gray)
    res = np.hstack((gray, equ))

    edge =  cv2.threshold(equ, 100, 255, cv2.THRESH_BINARY)[1]    

    testingImg(claheTest,img,"CLAHE","Original")
    showImg(res,'res.png')
    testingImg(edge,claheTest,"Thresholded Histogram Equalization","Original")
    testingImg(edgy,claheTest,"Edgy","Clahetest")
    testingImg(secondEdgy,edgy,"Second Edgy","edgy")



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
    def compareImageValueThresholdEdges(img1,img2):
        """Finding alignments between two images by comparing the edge of one image and the 
        binaray threshold of the other image."""

    def boxCompare(self):
        """Finding the bounding box of the two images and comparing them."""


        """conectedcomponentsWithStats runs a grassfire algorithm to find connectivity in the image.
        The output one gets is 4 elements, the first number is the number of connected components.
        The second is a Label which is the id of the connected components part.
        the third is the stats in which the location of the connected components is given in form of x,y,w,h,area.
        the last is the center of the connected components via X and Y (x,y)"""
        connected2 = cv2.connectedComponentsWithStats(self.thresh2, 8, cv2.CV_32S)

        for i in range(1, connected2[0]):
            """Given there is need of a rectangle to drawn we take 
            advantage of the stats component aray the third element of the output."""
            x, y, w, h, area = connected2[2][i]
            """Lastly we draw the rectangle using cv2.rectangle function."""
            cv2.rectangle(self.thresh2, (x, y), (x + w, y + h), (255, 0, 0), 2)


        tophat = cv2.morphologyEx(self.edges1, cv2.MORPH_TOPHAT, kernel)

        connected1 = cv2.connectedComponentsWithStats(tophat, 8, cv2.CV_32S)

        


        
    









if __name__ == "__main__":
    main()
