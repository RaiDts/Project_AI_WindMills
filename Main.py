import cv2 
import numpy as np
import tkinter as tk                    # used for finding images / filepaths. this is not needed in the actual program
from tkinter import filedialog, ttk     # the file dialouge system when choosing images
import os                               # grabbing items from a file path
import givenRatingPrinter as grp        # our own file, finds the given rating for a frame
import OurComputerVision as ocv         # our own file, includes our functions used in the pipeline.





def main_loop(runThroughAll = False): # if True, the pipeline runs through all images in a folder without showing images or stopping.
    results = [] # An array that holds all results, prints and returns this when the whole folder is proccessed.

    # Open tkinter window for one image or whole image folder to process:
    image_paths = choose_input_menu() 
    if not image_paths:
        print("No images selected or found.")
        return

    # Loop through all the images and process them one by one
    for file_path in image_paths:
        image = cv2.imread(file_path)   
        if image is None:
            print(f"Issue loading {os.path.basename(file_path)}, skipping.")
            continue

        print("""
            ╭───────────────────────────────────────────────────────────────────────────────────────────────────────────╮
            │                            ─═•⊰⊹  """,(f"Image ({os.path.basename(file_path)}) loaded..."),"""  ⊹⊱•═─                            │
            ╰───────────────────────────────────────────────────────────────────────────────────────────────────────────╯   
        """)

        
        if not runThroughAll:
            #grp.ratings(file_path, os.path.dirname(file_path))  # Print ratings for the current image
            ocv.showImg(image,"Original:")

        results.append([file_path,pipeline(image, runThroughAll)])
        if not runThroughAll:
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    print("Printing all results: ")
    for result in results:
        print("img: ",result[0],", Cat: ",result[1][0][1])






def pipeline(image, runThroughAll):
    """
    The purpose of this function is to run all the pipeline functions and act as the main bridge.
    """

    troubleshooting = False 
    areaThresh = 5000           # value which is passed as the minimum area for calculating damage per area
    wantedAvglight = 255/2      # wanted mean brightness for images

    # Below are the variables which we wish to figure out to output
    cat0Chance = float(0)
    cat1to3Chance = float(0)
    cat4PlusChance = float(0)
    catPinholes = float(0)
    highestChanceCat = float(0)
    warnings = ""
    # Variables are set to float(0) to ensure they can hold float values later, also to show what they do for us.

    # The below steps are explained in their corresponding function within the OurComputerViosion.py file.
    step1 = ocv.trimSide(image,100)
    step2 = ocv.lightRemoval(step1,wantedAvglight)
    step3 = ocv.bilateral(step2)
    step4, contours = ocv.contourSegmentation(step3)
    step5 , contours2, trustCntRemoval, master, orientatedImage = ocv.advanced_contour_Removal(step3,contours, jaggedError= 8, MCAllowedOffset= 15, MCmaxlinefit= 19, preventRecursion= False, troubleshooting= troubleshooting)

    if not trustCntRemoval: # in case the outer edge of the blade wasn't detected
        master = [None, None]
    step6, darkSpotArray = ocv.detect_brightness_layers(orientatedImage, master[0], trustCntRemoval, binSize = 5)

    testfix = ocv.edgeDetection(orientatedImage)
    step8,data,connected = ocv.boxCompare(testfix,step6,contours2)

    if len(data) < 1:
        maxAreaofBBox = 1

    else: 
        maxAreaofBBox = max(np.array(data,dtype= int)[:,4]) #useful for checking if we havge large areas or damage or we should focus on detecting pinholes
    


    step10, diffArray, centroids, mainDiffHistogram = ocv.detect_layers(step6, contours2, diffMinMax = [1,5], logDiffHistogram = True, returnDiffHistogram = True) #damage beyond pinholes, focus on major damage and differentiate between 3 and 4
    step11, pinDiffArray, pinCentroids = ocv.detect_layers(step6, contours2, chunkSize = 4, sampleSize = 4, pad = 1, diffMinMax = [4,10], logDiffHistogram = False)

    diffSum = np.sum(diffArray).astype(float)
    if (diffSum < 10000): # in some cases if background is detected as damage, to prevent endless stalling we'll skip it instead.
        # using darkArray to compare the positions of contours with dark spots
        rawPinholeChance = ocv.pinhole_detector(pinCentroids,darkSpotArray)*100
        catPinholes = rawPinholeChance
    else:
        rawPinholeChance = 5
        catPinholes = 5

    

    
    highestDamageSeen = 11583.0 # calibrated to seperate cat 3 and 4
    highestDamageArea = 28991 # for a cat 3
    dmgPerArea = diffSum/max(maxAreaofBBox,areaThresh) # ensures that low amounts of damage detections or dirt isnt passed becuase of a low area
    damageRatioRaw = dmgPerArea/(highestDamageSeen/highestDamageArea)
    damageprc = np.clip(damageRatioRaw,0.0,2.0)

    mainDiffAttempted = int(np.sum(mainDiffHistogram))
    diff6PlusCount = int(np.sum(mainDiffHistogram[6:]))
    diff6PlusRate = diff6PlusCount/max(mainDiffAttempted,1)
    diff6PlusRateThreshold = 0.002
    diff6PlusRateScale = 0.005
    highDiffScoreWeight = 40.0
    category4ScoreBias = -40.0
    highDiffScoreAdjustment = highDiffScoreWeight*np.clip(
        (diff6PlusRate-diff6PlusRateThreshold)/diff6PlusRateScale,-1.0,1.0 )


    
    #print("total damage layer steps found: ",int(diffSum))
    #if damageprc < 1: cat = 3
    #else: cat = 4
    #print("Calculated damage procent: ",damageprc*100,"% ~ cat: ",cat)
    
    if not (runThroughAll):
        #ocv.showImg(step4,"Edge Detection")             
        ocv.showImg(step4,"Contour Segmentation")
        #ocv.showImg(step3,"Bilateral cleanup")  
        ocv.showImg(step5,"Filtered Contours") 
        ocv.showImg(step6,10, "brightnessLeveled")
        ocv.showImg(step8,"Boxed Compare")
        #ocv.showImg(step9,"lines")

        ocv.showImg(step10, "Added detection")
    """gray = cv2.cvtColor(step2, cv2.COLOR_BGR2GRAY)
    equ = cv2.equalizeHist(gray)
    res = np.hstack((gray, equ))

    edge =  cv2.threshold(equ, 130, 255, cv2.THRESH_BINARY_INV)[1]    

    gray = cv2.cvtColor(step2, cv2.COLOR_BGR2GRAY)
    comp = ocv.CompareImageThresholdEdges(step2,edge)
    img1Zoom,img2Zoom = comp.compareImageValueThresholdEdges()
    ocv.showImg(img1Zoom,"Zoom1 Thresholded Gray and Rect")
    ocv.showImg(img2Zoom,"Zoom2")"""



    cat0Chance = np.clip(100-(maxAreaofBBox/50)-np.clip((damageprc*100),0.0,100.0),0.0,100.0)

    if damageprc > 0.5 :
        cat1to3Chance = 100-(damageprc*100-50) - (1-(maxAreaofBBox/highestDamageArea))*100/2
    else: 
        cat1to3Chance = damageprc*200 - (1-(maxAreaofBBox/highestDamageArea))*100

    cat1to3Chance = np.clip(cat1to3Chance,0.0,100.0)

    cat4PlusChance = min((damageprc*100)-50,100) - (1-(maxAreaofBBox/highestDamageArea))*100/2
    
    pinholeScoreModifier = np.clip(1-(cat1to3Chance+cat4PlusChance)/200,0.5,1.0)
    catPinholes = np.clip(catPinholes*pinholeScoreModifier,0.0,100.0)
    cat4PlusChance += highDiffScoreAdjustment + category4ScoreBias
    cat4PlusChance = np.clip(cat4PlusChance,0.0,100.0)


    warnings = []
    sortedArr = np.sort([cat0Chance,cat1to3Chance,cat4PlusChance,catPinholes])
    idx = len(sortedArr)-1
    if sortedArr[idx]-sortedArr[idx-1] < 10:
        warnings.append("Detection is unsure, manual categorization might be nessecary")
    
    
    if cat0Chance == sortedArr[idx]: 
        highestChanceCat = [0,"No damage",sortedArr[idx]]
    elif cat1to3Chance == sortedArr[idx]: 
        highestChanceCat = [3,"3 or below",sortedArr[idx]]
    elif cat4PlusChance == sortedArr[idx]: 
        highestChanceCat = [4,"4 or above",sortedArr[idx]]
    elif catPinholes == sortedArr[idx]: 
        highestChanceCat = [3,"Pinholes",sortedArr[idx]]

    # 0 is no damage, 3 is 3 or below, basically that this can be repaired, 4 is beyond repair capabilities
    # lets print the given output:
    print("")
    print("")
    print("-- -- -- -- -- OUTPUT -- -- -- -- --")

    print("Category with highest chance: ",highestChanceCat[1]," with: ",highestChanceCat[2],"%"," chance")
    print("")
    print("Category: no damage chance: ",cat0Chance,"%")
    print("Category: 3 and below chance: ",cat1to3Chance,"%")
    print("Category: 4 and above chance: ",cat4PlusChance,"%")
    print("Category: Pinholes: ",catPinholes,"%")
    print("")
    print("-- -- -- -- -- WARNINGS -- -- -- -- --")
    if len(warnings) == 0:
        warnings.append("No Warnings")
    for warning in warnings:
        print(warning)

    catChanceArray = []
    catChanceArray.append(cat0Chance)
    catChanceArray.append(cat1to3Chance)
    catChanceArray.append(cat4PlusChance)
    catChanceArray.append(catPinholes)
    return highestChanceCat, catChanceArray, warnings






























imageTypes = [".jpg", ".jpeg", ".jfif", ".pjpeg", ".pjp", ".png", ".apng", ".webp",]


def choose_input_menu():
    choise = ask_two_options("Would you like to process:","One image","Image folder")
    if choise is None:
        return [], False # Stopped because user closed window

    return get_user_images(choise)


def ask_two_options(question,option1,option2): # only for human interface, to use while testing
    # opens a small window with a question and two buttons, and returns the text of the button that was pressed
    
    choise = None

    # Tkinter window:
    root = tk.Tk()
    root.title("WindTurbineBlade")
    root.geometry("600x300")
    root.resizable(False,False)
    root.attributes("-topmost",True) # always on top
    root.eval('tk::PlaceWindow . center')

    def pick(option):
        nonlocal choise
        choise = option
        root.destroy()

    # display the question:
    label = ttk.Label(root, text=question)
    label.pack(pady=20)

    # The two options/(buttons):
    buttonRow = ttk.Frame(root)
    buttonRow.pack()
    ttk.Button(buttonRow, text=option1, command=lambda: pick(option1)).pack(side="left", padx=10)
    ttk.Label(buttonRow, text="or").pack(side="left")
    ttk.Button(buttonRow, text=option2, command=lambda: pick(option2)).pack(side="left", padx=10)

    root.mainloop() # keeps window open until button is pressed

    return choise # stays None if the window is closed


def get_user_images(choise,auto = False):

    root = tk.Tk()
    root.withdraw() # Hides the small tk window while in file exploror

    image_paths = []
    # For getting single image
    if choise == "One image":
        file_path = filedialog.askopenfilename(
            title = "Select a wind turbine blade image.",
            filetypes = [("Images"," ".join("*" + fileTypes for fileTypes in imageTypes)), ("All files", "*.*")]
        )
        if file_path: # Empty if window is closed
            image_paths.append(file_path)

    # For getting images from image folder
    elif choise == "Image folder":
        if not auto:
            folder_path = filedialog.askdirectory(title="Select the folder with images")
        else:
            folder_path = auto
        if folder_path:
            # List all files in the directory and filter by valid extensions (case-insensitive)
            try:
                for filename in sorted(os.listdir(folder_path)):
                    if any(filename.lower().endswith(ext) for ext in imageTypes):
                        image_paths.append(os.path.join(folder_path, filename))
            except Exception as e:
                print(f"Error reading folder: {e}")

    root.destroy()
    return image_paths



















































































main_loop()



