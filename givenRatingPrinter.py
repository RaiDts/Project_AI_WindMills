import os

def ratings(filePath,FolderPath):
    """
    The purpose of this function is to print the set rating. Given in the list from Reblade
    """

    "Finding the correct file in the folder and getting the rating from the list"
    txt = filePath.split("/")[-1].split(".")[0]
    ListPath = os.path.join(FolderPath, "ratings.csv")
    print(ListPath)
    if not ListPath:
        print("No path to rating found")
        return
    
    with open(ListPath, "r") as listFile:
        lines = listFile.readlines()
        for line in lines:
            if txt in line:
                ratings = line.strip().split(",")[1:]
                break
        else:
            print(f"No rating found for {txt}.")
            return
    


    print(f"Ratings of {txt}:")
    for i, ratings in enumerate(ratings):
        print(f"Blade {txt}: {ratings}")

    return ratings 
