import cv2 
import matplotlib.pyplot
import sys
import numpy as np

"""Camera(Useless) → Greyscale pipeline(Useless) → Edge detection → Contour segmentation → ML
feature analysis → Machine learning classification"""
file=r"C:\Users\Snollow\Documents\AAU\3_Semester\reblade-data\REBLADE_Rated_Images\REBLADE_Rated_Images\frame_000000.png"

img=cv2.imread(file,cv2.IMREAD_GRAYSCALE)




def edging(img):

    blur = cv2.GaussianBlur(img, (5, 5), 1.4)
    edges = cv2.Canny(blur, 50, 150)
    return edges




def main():

    cv2.namedWindow("original", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("original", 800, 600)
    cv2.imshow("original",img)


    cv2.namedWindow("insertName", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("insertName", 800, 600)
    cv2.imshow("insertName",edging(img))
    cv2.waitKey(0)
    cv2.destroyAllWindows()





def gausian(): #small
    return


def contourSegmentation():
    return



main()
