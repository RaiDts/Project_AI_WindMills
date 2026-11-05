import cv2 
# import matplotlib.pyplot
import sys
import numpy as np



"USE FOR YOLO"
"""Camera(Useless) → Greyscale pipeline(Useless) → Edge detection → Contour segmentation → ML
feature analysis → Machine learning classification"""




def edging(img):

    blur = cv2.GaussianBlur(img, (5, 5), 1.4)
    edges = cv2.Canny(blur, 50, 150)
    return edges



def lightRemoval(img):
    ksize=(img.shape[1]//2|1,img.shape[0]//2|1)
    blur = cv2.GaussianBlur(img,ksize,0)
    #I(x,y)=R(x,y)+S(x,y) where S is shadows  by bluring we wipe out the details. 
    #So by bluring it we get estimated(S)=G*I
    newImg=np.float32(img)-blur+np.float32(blur).mean()
    return np.clip(newImg, 0, 255).astype(np.uint8)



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
    file=r"C:\Users\Snollow\Documents\AAU\3_Semester\reblade-data\REBLADE_Rated_Images\REBLADE_Rated_Images\frame_000000.png"

    img=cv2.imread(file,cv2.IMREAD_GRAYSCALE)

    newImg=lightRemoval(img)

    testingImg(newImg,img,"lightRemoval")






def gausian(image, kernel = 5): # insert kernel size
    image = np.array(image,np.uint8)
    if not (kernel % 2):  kernel = kernel+1
    kernel = [kernel,kernel]
    return cv2.GaussianBlur(image,kernel,0)


def contourSegmentation():
    return



if __name__ == "__main__":
    main()
