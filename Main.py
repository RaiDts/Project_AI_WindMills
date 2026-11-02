import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, ttk
import os


def main_loop():
    # Open tkinter window for one image or whole image folder to process:
    image_paths, automatic = choose_input_menu()
    if not image_paths:
        print("No images selected or found.")
        return

    results = [] # [file name, points] for every board

    # Loop through all the images and process them one by one
    for file_path in image_paths:
        image = cv2.imread(file_path)
        if image is None:
            print(f"Issue loading {os.path.basename(file_path)}, skipping.")
            continue

        print("""
            ╭───────────────────────────────────────────────────────────────────────────────────────────────────────────╮
            │                                   ─═•⊰⊹  """,(f"Image ({os.path.basename(file_path)}) loaded..."),"""  ⊹⊱•═─                                │
            ╰───────────────────────────────────────────────────────────────────────────────────────────────────────────╯   
        """)
        
        # HueSaturationvalue = show_hsv_channels(image)
        if not automatic: # when running automatically we dont open any windows
            cv2.imshow("Original: ", image)

        terrainArray = get_terrain_image(image,show = not automatic)
        CrownArray = get_crowns_image(image,show = not automatic)


        # count total points for the board
        points = count_points(terrainArray,CrownArray)
        print(f"Board {os.path.basename(file_path)}: {points} points")
        results.append([os.path.basename(file_path),points])

        #print_matrix("Tile Type: ",terrainArray)
        #print_matrix("Crown Matrix: ",CrownArray)

        # manually: wait for a key press before going on to the next image
        if not automatic:
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    # when running automatically, the list of points for every board gets printed here
    if automatic:
        print("Points per board:")
        for i in range(len(results)):
            print(f"Board {results[i][0]} = {results[i][1]} points")















































































