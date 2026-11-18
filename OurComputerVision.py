import cv2 
import sys
import numpy as np
from matplotlib import pyplot as plt


"USE FOR YOLO"
"""Camera(Useless) → Greyscale pipeline(Useless) → Edge detection → Contour segmentation → ML
feature analysis → Machine learning classification"""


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
    
    return out

   

    
    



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
    file = r"/home/captiveraptor/Documents/reblade-data (1)/REBLADE_Rated_Images/REBLADE_Rated_Images/frame_000168_BV2.png"
    img = cv2.imread(str(file))
    if img is None:
        raise FileNotFoundError(f"cv2 could not read: {file}")
    print(img.shape)

    img = trimSide(img)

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

    edge =  cv2.threshold(equ, 130, 255, cv2.THRESH_BINARY_INV)[1]    
    """testingImg(claheTest,img,"CLAHE","Original")
    showImg(res,'res.png')
    testingImg(edge,claheTest,"Thresholded Histogram Equalization","Original")
    testingImg(edgy,claheTest,"Edgy","Clahetest")
    testingImg(secondEdgy,edgy,"Second Edgy","edgy")"""

    comp = CompareImageThresholdEdges(newImg,edge)
    img1Zoom,img2Zoom = comp.compareImageValueThresholdEdges(newImg,edge)
    testingImg(img1Zoom,img2Zoom,"Zoom","img")

    """plt.figure()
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

    plt.show()"""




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
    
    
    def compareImageValueThresholdEdges(self, img1, img2):
        """Finding alignments between two images by comparing the edge of one image and the 
        binaray threshold of the other image."""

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

        size=150
        if (x+w-x)<size and (y+h-y)<size:
            print("THERE IS PROBABLY NO CATEGORY 3 OR 4 ON THIS PICTURE")

        else:
            print("CATEGORY 3 OR 4")

        return trim1,trim2



        


        

        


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
