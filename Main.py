import cv2 
import numpy as np
import tkinter as tk                    # used for finding images / filepaths. this is not needed in the actual program
from tkinter import filedialog, ttk     # the file dialouge system when choosing images
import os                               # grabbing items from a file path
import givenRatingPrinter as grp        # our own file, finds the given rating for a frame
import OurComputerVision as ocv         # our own file, includes our functions used in the pipeline.
import time                             # Makes it possible to get run times and other time measurements.




def main_loop(runThroughAll = False, timing = True, limiter = 25): # if True, the pipeline runs through all images in a folder without showing images or stopping.
    results = [] # An array that holds all results, prints and returns this when the whole folder is proccessed.

    # Limiter is used to limit the amount of runs while testing.
    
    # Open tkinter window for one image or whole image folder to process:
    image_paths = choose_input_menu() 
    if not image_paths:
        print("No images selected or found.")
        return

    # Loop through all the images and process them one by one
    if timing:
        startTime = time.time()
        timeArray = []
        print(startTime)
    counter = 0
    for file_path in image_paths:
        if counter < limiter and limiter > 0: #breaks the loop at the specified amounnt of runs
            counter += 1
        elif counter >= limiter and limiter > 0:
            break


        if timing:
            loopStart = time.time()
        image = cv2.imread(file_path)   
        if image is None:
            print(f"Issue loading {os.path.basename(file_path)}, skipping.")
            continue

        print("""
            ╭───────────────────────────────────────────────────────────────────────────────────────────────────────────╮
            │                            ─═•⊰⊹  """,(f"Image ({os.path.basename(file_path)}) loaded..."),"""  ⊹⊱•═─                            │
            ╰───────────────────────────────────────────────────────────────────────────────────────────────────────────╯   
        """)


        ratings = grp.ratings(file_path, os.path.dirname(file_path))  # Print ratings for the current image
        if not runThroughAll:
            ocv.showImg(image,"Original:")

        results.append([file_path,pipeline(image, runThroughAll, rating=ratings, filepath=file_path)]) 
        if not runThroughAll:
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        if timing:
            loopTime = time.time()-loopStart
            timeArray.append(loopTime)
            print("Time spent: ",loopTime)

    print("Printing all results: ")
    for result in results:
        print("img: ",result[0],", Cat: ",result[1][0][1])


        

    if timing:
        timeArray = np.array(timeArray)
        print("Total time spent processing: ",np.sum(timeArray)," from start: ",time.time()-startTime, " mean: ",np.mean(timeArray))
        print("min time: ", min(timeArray), " max: ",max(timeArray))







def pipeline(image, runThroughAll, rating=None,filepath=None, makePathfolderPlacement=False):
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

    orientatedEdges = ocv.edgeDetection(orientatedImage)
    step7,data,connected = ocv.boxCompare(orientatedEdges,step6,contours2)

    if len(data) < 1:
        maxAreaofBBox = 1

    else: 
        maxAreaofBBox = max(np.array(data,dtype= int)[:,4]) #useful for checking if we havge large areas or damage or we should focus on detecting pinholes
    


    step8, diffArray, centroids, mainDiffHistogram = ocv.detect_layers(step6, contours2, diffMinMax = [1,5], logDiffHistogram = True, returnDiffHistogram = True) #damage beyond pinholes, focus on major damage and differentiate between 3 and 4
    step9, pinDiffArray, pinCentroids = ocv.detect_layers(step6, contours2, chunkSize = 4, sampleSize = 4, pad = 1, diffMinMax = [4,10], logDiffHistogram = False)

    diffSum = np.sum(diffArray).astype(float)
    if (diffSum < 100000): # in some cases if background is detected as damage, to prevent endless stalling we'll skip it instead.
        # using darkArray to compare the positions of contours with dark spots
        rawPinholeChance = ocv.pinhole_detector(pinCentroids,darkSpotArray)*100
        catPinholes = rawPinholeChance
    else:
        rawPinholeChance = 5
        catPinholes = 5

    

    
    highestDamageSeen = 11583.0 # calibrated to seperate cat 3 and 4
    # The above value was determined by humans but was later calibrated with the help of AI to get the best possible results. 
    highestDamageArea = 28991 # for a cat 3
    dmgPerArea = diffSum/max(maxAreaofBBox,areaThresh) # ensures that low amounts of damage detections or dirt isnt passed becuase of a low area
    damageRatioRaw = dmgPerArea/(highestDamageSeen/highestDamageArea)
    damageproprc = np.clip(damageRatioRaw,0.0,2.0) #damage in procent


    # The Code below is part of the AI calibration
    # The histogram counts valid side-to-side samples by rounded brightness difference.
    # Use all sampled pairs as the denominator, before the main detector's [1, 5] filter.
    mainDiffAttempted = int(np.sum(mainDiffHistogram)) 
    # Count samples with a difference of 6 or more; this signal separated categories 3 and 4 best in calibration.
    diff6PlusCount = int(np.sum(mainDiffHistogram[6:]))
    # Normalize the count so images with different numbers of contour samples are comparable.
    diff6PlusRate = diff6PlusCount/max(mainDiffAttempted,1)
    # Rates at or below this reference do not add a positive category-4 adjustment.
    diff6PlusRateThreshold = 0.002
    # A change of this size in the rate moves the adjustment across its full clipped range.
    diff6PlusRateScale = 0.005
    # Maximum magnitude of the signal-based adjustment, in category-score points.
    highDiffScoreWeight = 40.0
    # Calibration offset applied to the category-4 score independently of the layer signal.
    category4ScoreBias = -40.0
    # Map the rate relative to the reference and scale into [-1, 1], then convert to score points.
    highDiffScoreAdjustment = highDiffScoreWeight*np.clip( (diff6PlusRate-diff6PlusRateThreshold) / diff6PlusRateScale,-1.0,1.0 )
    # The Code above is part of the AI calibration
    
    if not (runThroughAll):
                   
        ocv.showImg(step4,"Contour Segmentation")
        ocv.showImg(step5,"Filtered Contours") 
        ocv.showImg(step6, "brightnessLeveled")
        ocv.showImg(step7,"Boxed Compare")
        ocv.showImg(step8, "Added detection")

    # Category 0 starts at 100, then loses points for damage ratio and detected damage-box area.
    # Both the damage component and final score are clamped to [0, 100].
    cat0Chance = np.clip(100-(maxAreaofBBox/50)-np.clip((damageproprc*100),0.0,100.0),0.0,100.0)

    # Categories 1-3 are favored around a damage ratio of 0.5. Above it the score
    # decreases as damage grows; below it, the score rises with damage from a low baseline.
    # In both branches, area relative to highestDamageArea adjusts the score.
    if damageproprc > 0.5 :
        cat1to3Chance = 100-(damageproprc*100-50) - (1-(maxAreaofBBox/highestDamageArea))*100/2
    else: 
        cat1to3Chance = damageproprc*200 - (1-(maxAreaofBBox/highestDamageArea))*100

    # Keep this heuristic score within its nominal percentage-like range.
    cat1to3Chance = np.clip(cat1to3Chance,0.0,100.0)

    # Category 4+ increases with damage beyond the 0.5 ratio crossover, caps its
    # damage component at 100, and receives the same relative-area adjustment.
    cat4PlusChance = min((damageproprc*100)-50,100) - (1-(maxAreaofBBox/highestDamageArea))*100/2
    
    # Reduce the pinhole score as the broad-damage category scores rise, but retain
    # at least half of its raw score; then clamp the result to [0, 100].
    pinholeScoreModifier = np.clip(1-(cat1to3Chance+cat4PlusChance)/200,0.5,1.0)
    catPinholes = np.clip(catPinholes*pinholeScoreModifier,0.0,100.0)
    # Apply the high-difference evidence and calibrated offset, then clamp the final score.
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
    isReparableImage(filepath, highestChanceCat[0] < 4)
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



    if rating is not None and filepath is not None and makePathfolderPlacement:
        #Creating a folder for images to be placed in for storing files.
        folder=os.path.dirname(filepath)
        folder=os.path.dirname(folder)
        newFolderName = os.path.join(folder, "OurProcessedImages")
        try:
            os.makedirs(newFolderName, exist_ok=True) #try to make the folder, if it already exists, it will not throw an error
        except OSError:
             print ('Error: Creating directory of ProcessedImages')
        steps = [step1, step2, step3, step4, step5, step6, step7, step8]
        #the names of the individual steps as a list of folder names
        stepNames = ["Trimmed Side", "Light Removed", "Bilateral Filtered", "Contour Segmentation", "Filtered Contours", "Brightness Leveled", "Boxed Compare", "Added Detection"]

        for i in range(len(stepNames)):
            stepName = stepNames[i]
            image = steps[i]

            stepFolder = os.path.join(newFolderName, stepName) #combines the new folder name with the step name to create a path for the step folder
            os.makedirs(stepFolder, exist_ok=True)#makes the step folder, if it already exists, it will not throw an error

            savePath = os.path.join(stepFolder, os.path.basename(filepath))#combines the step folder path with the file name to create a save path
            cv2.imwrite(savePath, image)#saves the image to the save path
        print(f"Processed images saved in: {newFolderName}")
            

        
        


    return highestChanceCat, catChanceArray, warnings





def isReparableImage(filepath, reparable=True):
    """
    Check if the file at file_path is a readable image.
    """
    if reparable:
        print(f"the image is reparable: {filepath}")
    else:
        print(f"the image is not reparable: {filepath}")
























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



