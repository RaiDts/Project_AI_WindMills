
import cv2
import numpy as np
import matplotlib.pyplot as plt
import OurComputerVision as ocv

image_path = r"/home/captiveraptor/Documents/reblade-data (1)/REBLADE_Rated_Images/REBLADE_Rated_Images/frame_000028_BV1" \
".png"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Could not load image. Check the image path.")

# Konverter billedet til gråtoner
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

enhanced = ocv.lightRemoval(gray)

#forbedring af kontrast vha. CLAHE (Contrast Limited Adaptive Histogram Equalization). Dette hjælper med at fremhæve ridser i billedet.
"""clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

enhanced = clahe.apply(gray)"""



#Morphological operations bruges til at fremhæve ridser i billedet. Vi anvender både blackhat og tophat operationer for at finde mørke og lyse ridser.
# Vandret kernel til at fremhæve lange,
# vandrette ridser.

kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT, (31, 3)
)

blackhat = cv2.morphologyEx(
    enhanced, cv2.MORPH_BLACKHAT, kernel
)

tophat = cv2.morphologyEx(
    enhanced, cv2.MORPH_TOPHAT, kernel
)



#Thresholding bruges til at finde mørke og lyse områder i billedet. Otsu's metode anvendes til automatisk at bestemme den optimale tærskelværdi.
_, dark_mask = cv2.threshold(
    blackhat, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

_, bright_mask = cv2.threshold(
    tophat, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Saml mørke og lyse kandidater
mask = cv2.bitwise_or(dark_mask, bright_mask)

# Forbind nærliggende områder
close_kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT, (7, 3)
)

mask = cv2.morphologyEx(
    mask, cv2.MORPH_CLOSE, close_kernel
)



#Grassfire via distance transform bruges til at finde de sammenhængende områder i masken. Dette hjælper med at identificere ridserne i billedet.
# Find sammenhængende områder
number, labels, stats, centroids = \
    cv2.connectedComponentsWithStats(mask, 8)

filtered_mask = np.zeros_like(mask)

for i in range(1, number):

    x, y, w, h, area = stats[i]

    # Filtrér meget små områder
    if area < 15:
        continue

    # Beregn forholdet mellem længde og bredde
    aspect_ratio = max(w, h) / max(1, min(w, h))

    # Behold primært aflange områder
    if max(w, h) < 18 or aspect_ratio < 2:
        continue

    filtered_mask[labels == i] = 255


# Grassfire via distance transform
distance_map = cv2.distanceTransform(
    filtered_mask,
    cv2.DIST_L2,
    5
)

# Maksimal afstand bruges til at estimere
# tykkelsen af de sammenhængende områder.
print("Maximum distance:", np.max(distance_map))



#Ridserne tegnes på det originale billede ved hjælp af rektangler. Dette giver en visuel repræsentation af de fundne ridser.
contours, _ = cv2.findContours(
    filtered_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

result = image.copy()

for contour in contours:

    x, y, w, h = cv2.boundingRect(contour)

    # Tegn kandidater med rødt
    cv2.rectangle(
        result,
        (x, y),
        (x + w, y + h),
        (0, 0, 255),
        2
    )




plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(mask, cmap="gray")
plt.title("Detected candidates")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(distance_map, cmap="viridis")
plt.title("Grassfire distance map")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Scratch detection")
plt.axis("off")

plt.tight_layout()
plt.show()

cv2.imwrite("scratch_result.png", result)
cv2.imwrite("scratch_mask.png", filtered_mask)
