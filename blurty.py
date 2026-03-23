import cv2
import os


if __name__ == "__main__":
    # for img_name in  os.listdir("bg_demo_200"):
    #     img = cv2.imread(os.path.join("bg_demo_200", img_name))
    #     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #     lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    #     print(f"{img_name}:{lap}")

    img=  cv2.imread("./masks_150+_guolv_nofat/69_mask_mask.png")    
    cosmos = cv2.GaussianBlur(img, (5, 5), 0)
    cv2.imwrite("cosmos.jpg", cosmos)