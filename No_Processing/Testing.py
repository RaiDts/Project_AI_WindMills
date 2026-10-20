import os
import cv2
import tkinter as tk
from tkinter import filedialog
from ultralytics import YOLO

# get the model
scriptFolder = os.path.dirname(os.path.abspath(__file__))


def main_loop():
    model = YOLO(os.path.join(scriptFolder, "yolo26n-seg.pt"))   # or "yolo26n.pt" for boxes only, downloads the first time

    image_paths = get_user_image()
    if not image_paths:
        print("No image selected.")
        return

    for file_path in image_paths:
        image = cv2.imread(file_path)
        if image is None:
            print(f"Issue loading {os.path.basename(file_path)}, skipping.")
            continue

        result = model(image)[0]   # one result per image

        # what did it find?
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()     # corners of the box in pixels
            name = result.names[int(box.cls)]         # class name, e.g. "person"
            conf = float(box.conf)                    # how sure the model is, 0 to 1
            print(name, round(conf, 2), int(x1), int(y1), int(x2), int(y2))

        # show the image with the boxes and outlines drawn on it
        cv2.imshow("YOLO", result.plot())
        cv2.waitKey(0)
        cv2.destroyAllWindows()

#########################               Get Image               #########################
def get_user_image():
    # Hide the main Tkinter window from appearing
    root = tk.Tk()
    root.withdraw()
    root.eval('tk::PlaceWindow . center')

    # Open a file dialog to select a single image
    file_path = filedialog.askopenfilename(
        title="Select a blade image",
        filetypes=[("Images", "*.jpg *.jpeg *.png"), ("All files", "*.*")]
    )
    root.destroy()
    if not file_path:
        return []

    # returned as a list with one path, so main_loop can loop over it just like a folder
    return [file_path]


if __name__ == "__main__":
    main_loop()