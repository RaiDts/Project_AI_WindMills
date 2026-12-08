import cv2 
import numpy as np
import tkinter as tk                    # used for finding images / filepaths. this is not needed in the actual program
from tkinter import filedialog, ttk     # the file dialouge system when choosing images
import os                               # grabbing items from a file path
import OurComputerVision as ocv         # our own file, includes our functions used in the pipeline.
import time                             # Makes it possible to get run times and other time measurements.




def main_loop(runThroughAll = True, timing = True, limiter = -1): # if True, the pipeline runs through all images in a folder without showing images or stopping.
    results = [] # An array that holds all results, prints and returns this when the whole folder is proccessed.

    # Limiter is used to limit the amount of runs while testing.
    
    # Open tkinter window for one image or whole image folder to process:
    if runThroughAll:
        image_paths = get_user_images("Image folder","C:/Users/gulle/Downloads/File downloads/REBLADE_Rated_Images")
    else:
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

        if counter < limiter and limiter > 0: #breaks the loop at the specified amount of runs
            counter += 1
        elif counter >= limiter and limiter > 0:
            break

        if timing:
            loopStart = time.time()
    
        functionStartTime = time.perf_counter()
        image = cv2.imread(file_path)   
        print(f"cv2.imread took {time.perf_counter() - functionStartTime:.6f} seconds")
   
        if image is None:
            print(f"Issue loading {os.path.basename(file_path)}, skipping.")
            continue


        results.append([file_path,pipeline(image)]) 


        if timing:
            loopTime = time.time()-loopStart
            timeArray.append(loopTime)
            print("Time spent: ",loopTime)




    print("Printing all results: ")
    for result in results:
        #------ Change Below -------
        print(
            "img: ", result[0],
            ", Cat: ", result[1][0][1],
            " dmgPoints: ", result[1][3],
            " dmgArea: ", result[1][4],
            " dmgPerArea: ", result[1][5],
            " Histogram: ", result[1][6],
            " HistogramBin3Rate: ", result[1][7]["histogram_bin3_rate"],
            " Category0RuleMatched: ", result[1][7]["category0_rule_matched"],
            " Category4RuleMatched: ", result[1][7]["category4_rule_matched"],
        )
        #------ Change Above -------

    if timing:
        timeArray = np.array(timeArray)
        print("Total time spent processing: ",np.sum(timeArray)," from start: ",time.time()-startTime, " mean: ",np.mean(timeArray))
        print("min time: ", min(timeArray), " max: ",max(timeArray))


    return results







def pipeline(image):
    """
    The purpose of this function is to run all the pipeline functions and act as the main bridge.
    """

    areaThresh = 5000           # value which is passed as the minimum area for calculating damage per area
    wantedAvglight = 128        # wanted mean brightness for images


    functionStartTime = time.perf_counter()
    step1 = ocv.trimSide(image,100)
    print(f"trimSide took {time.perf_counter() - functionStartTime:.6f} seconds")

    functionStartTime = time.perf_counter()
    step2 = ocv.lightRemoval(step1,wantedAvglight)
    print(f"lightRemoval took {time.perf_counter() - functionStartTime:.6f} seconds")

    functionStartTime = time.perf_counter()
    contours = ocv.contourSegmentation(step2)
    print(f"contourSegmentation took {time.perf_counter() - functionStartTime:.6f} seconds")



    functionStartTime = time.perf_counter()
    contours2, trustCntRemoval, master, orientatedImage = ocv.advanced_contour_Removal(step2,contours, jaggedError= 8, MCAllowedOffset= 15, MCmaxlinefit= 19, preventRecursion= False)
    print(f"advanced_contour_Removal took {time.perf_counter() - functionStartTime:.6f} seconds")


    if not trustCntRemoval: # in case the outer edge of the blade wasn't detected
        master = None

    functionStartTime = time.perf_counter()
    step3, darkSpotArray = ocv.remove_background(orientatedImage, master)
    print(f"remove_background took {time.perf_counter() - functionStartTime:.6f} seconds")



    functionStartTime = time.perf_counter()
    orientatedEdges = ocv.edgeDetection(orientatedImage)
    print(f"edgeDetection took {time.perf_counter() - functionStartTime:.6f} seconds")


    functionStartTime = time.perf_counter()
    data= ocv.boxCompare(orientatedEdges,step3,contours2)
    print(f"boxCompare took {time.perf_counter() - functionStartTime:.6f} seconds")


    if len(data) < 1:
        maxAreaofBBox = 1

    else: 
        maxAreaofBBox = max(np.array(data,dtype= int)[:,4]) #useful for checking if we have large areas or damage
    

    functionStartTime = time.perf_counter()
    diffArray, centroids, mainDiffHistogram = ocv.detect_layers(step3, contours2, diffMinMax = [5,8], logDiffHistogram = True, returnDiffHistogram = True) # focus on major damage and differentiate between 3 and 4
    print(f"detect_layers (main detection) took {time.perf_counter() - functionStartTime:.6f} seconds")



    diffSum = np.sum(diffArray).astype(float)
    print("Damage points: ",diffSum)
    
    #------ Change Below -------
    dmgPerArea = diffSum/max(maxAreaofBBox,areaThresh)
    #------ Change Above -------

#---------- below----------------------
    #------ Change Below -------
    histogramSampleCount = int(np.sum(mainDiffHistogram))
    histogramBin3Count = int(mainDiffHistogram[3])
    histogramBin3Rate = histogramBin3Count / max(histogramSampleCount, 1)

    category0AreaThreshold = 13761
    category0DmgPointsThreshold = 411.38013
    category0HistogramBin3RateThreshold = 0.03605
    category4HistogramBin3RateThreshold = 0.06

    # Category 0 requires low area plus corroborating damage points and histogram evidence.
    category0RuleMatched = (
        maxAreaofBBox <= category0AreaThreshold
        and diffSum >= category0DmgPointsThreshold
        and histogramBin3Rate >= category0HistogramBin3RateThreshold
    )
    category4RuleMatched = (
        not category0RuleMatched
        and histogramBin3Rate > category4HistogramBin3RateThreshold
    )

    if category0RuleMatched:
        predictedCategory = 0
        predictedCategoryName = "No damage"
        selectedRule = "category-0 area and histogram thresholds"
    elif category4RuleMatched:
        predictedCategory = 4
        predictedCategoryName = "4"
        selectedRule = "category-4 histogram threshold"
    else:
        predictedCategory = 3
        predictedCategoryName = "1-3"
        selectedRule = "default category 1-3"

    catChanceArray = [
        100.0 if predictedCategory == 0 else 0.0,
        100.0 if predictedCategory == 3 else 0.0,
        100.0 if predictedCategory == 4 else 0.0,
    ]
    highestChanceCat = [predictedCategory, predictedCategoryName, 100.0]
    classificationDiagnostics = {
        "histogram_sample_count": histogramSampleCount,
        "histogram_bin3_count": histogramBin3Count,
        "histogram_bin3_rate": histogramBin3Rate,
        "category0_area_threshold": category0AreaThreshold,
        "category0_dmg_points_threshold": category0DmgPointsThreshold,
        "category0_histogram_bin3_rate_threshold": category0HistogramBin3RateThreshold,
        "category4_histogram_bin3_rate_threshold": category4HistogramBin3RateThreshold,
        "category0_rule_matched": category0RuleMatched,
        "category4_rule_matched": category4RuleMatched,
        "selected_rule": selectedRule,
    }

    print(
        f"Classification: {predictedCategoryName} (category {predictedCategory}); "
        f"rule={selectedRule}"
    )
    print(
        f"Classification inputs: dmg_area={maxAreaofBBox}, "
        f"histogram_bin3={histogramBin3Count}/{histogramSampleCount}, "
        f"histogram_bin3_rate={histogramBin3Rate:.6f}, "
        f"dmg_points={diffSum:.4f}, "
        f"category0_rule={category0RuleMatched}, "
        f"category4_rule={category4RuleMatched}"
    )
    #------ Change Above -------
#----------------------------above---------------------------------
    #------ Change Below -------
    warnings = []
    if histogramSampleCount == 0:
        warnings.append("No histogram samples were available for classification.")
    if not trustCntRemoval:
        warnings.append("Couldn't detect edge of blade. Results are less accurate.")
    if len(warnings) == 0:
        warnings.append("No Warnings")
    #------ Change Above -------


    #------ Change Below -------
    print("-- -- -- -- -- OUTPUT -- -- -- -- --")
    print(f"Selected category group: {predictedCategoryName} (category {predictedCategory})")
    print("Decision scores (100 = selected rule, not a probability): ", catChanceArray)
    print("-- -- -- -- -- WARNINGS -- -- -- -- --")
    for warning in warnings:
        print(warning)
    #------ Change Above -------



    #------ Change Below -------
    return (
        highestChanceCat,
        catChanceArray,
        warnings,
        diffSum,
        maxAreaofBBox,
        dmgPerArea,
        mainDiffHistogram,
        classificationDiagnostics,
    )
    #------ Change Above -------



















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


















































































#------ Change Below -------
if __name__ == "__main__":
    main_loop()
#------ Change Above -------
#------ Previously Below -------
# if __name__ == "__main__":
#     main_loop(limiter=50)
#-------- Previously Above --------------




