import cv2

# Generate ArUco Marker #0 from the 4x4 dictionary
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
marker_img = cv2.aruco.generateImageMarker(aruco_dict, 0, 400)

# Add a white border around it so the camera spots the black edges easily
bordered = cv2.copyMakeBorder(marker_img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
cv2.imwrite("aruco_sticker.png", bordered)
print("Saved aruco_sticker.png successfully!")
