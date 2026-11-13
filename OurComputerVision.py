import cv2 
import sys
import numpy as np
from matplotlib import pyplot as plt


"USE FOR YOLO"
"""Camera(Useless) → Greyscale pipeline(Useless) → Edge detection → Contour segmentation → ML
feature analysis → Machine learning classification"""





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
    HighLength = 0
    HighNum = 0
    i = 0
    for contour in contours:

        area = cv2.contourArea(contour)
        arcLength = cv2.arcLength(contour, closed=True)


        if arcLength > HighLength:
            HighLength = arcLength
        if arcLength > 2000:
            np.delete(contours,i)
        else:
            i = i+1
    print("Highest arc length: ",HighLength)
   

    out = img.copy()
    cv2.drawContours(out, contours, -1, (0, 255, 255), 2)
    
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
    file = r"/home/captiveraptor/Documents/reblade-data (1)/REBLADE_Rated_Images/REBLADE_Rated_Images/frame_000000_BV3.png"
    img = cv2.imread(str(file))
    if img is None:
        raise FileNotFoundError(f"cv2 could not read: {file}")
    print(img.shape)

    
    newImg=lightRemoval(img)

    edgy = edging(newImg)




    gray = cv2.cvtColor(newImg, cv2.COLOR_BGR2GRAY)
    equ = cv2.equalizeHist(gray)
    res = np.hstack((gray, equ))

    edge =  cv2.threshold(equ, 100, 255, cv2.THRESH_BINARY)[1]    

    showImg(res,'res.png')
    showImg(edge,"Edge Detection")
    showImg(edgy,"Edgy")
    testingImg(newImg,img,"lightRemoval")



    plt.figure()
    plt.hist(img.ravel(),256,[0,256])
    plt.title("Histogram for original image")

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





if __name__ == "__main__":
    main()
