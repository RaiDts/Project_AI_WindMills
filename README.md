Loading model_1 from /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_Cropped/Seed 61696 (trained on split 1)
  checkpoint: /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_Cropped/Seed 61696/resnet18_ft_fine_aug_best.pt
  evaluating on test_split ...
  evaluating on other_set_1 ...
  evaluating on other_set_2 ...

Loading model_2 from /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_CroppedNorm/Seed 83020 (trained on split 2)
  checkpoint: /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_CroppedNorm/Seed 83020/resnet18_ft_fine_aug_best.pt
  evaluating on test_split ...
  evaluating on other_set_1 ...
  evaluating on other_set_2 ...

Loading model_3 from /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_OGImagesNorm/Seed 7017 (trained on split 3)
  checkpoint: /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_OGImagesNorm/Seed 7017/resnet18_ft_fine_aug_best.pt
  evaluating on test_split ...
  evaluating on other_set_1 ...
  evaluating on other_set_2 ...

Loading model_4 from /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_OGImagesSTD/Seed 96021 (trained on split 4)
  checkpoint: /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_OGImagesSTD/Seed 96021/resnet18_ft_fine_aug_best.pt
  evaluating on test_split ...
  evaluating on other_set_1 ...
  evaluating on other_set_2 ...

Loading model_5 from /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/Cropped/V3/Seed 97816 - Best (trained on split 1)
  checkpoint: /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/Cropped/V3/Seed 97816 - Best/resnet18_ft_fine_aug_best.pt
  evaluating on test_split ...
  evaluating on other_set_1 ...
  evaluating on other_set_2 ...

Loading model_6 from /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/CroppedNorm/Seed 17691 (trained on split 2)
  checkpoint: /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/CroppedNorm/Seed 17691/resnet18_ft_fine_aug_best.pt
  evaluating on test_split ...
  evaluating on other_set_1 ...
  evaluating on other_set_2 ...

Loading model_7 from /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/OGImagesNorm/Seed 62326 (trained on split 3)
  checkpoint: /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/OGImagesNorm/Seed 62326/resnet18_ft_fine_aug_best.pt
  evaluating on test_split ...
  evaluating on other_set_1 ...
  evaluating on other_set_2 ...

Loading model_8 from /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/OGImagesSTD/Seed 62649 (trained on split 4)
  checkpoint: /home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/OGImagesSTD/Seed 62649/resnet18_ft_fine_aug_best.pt
  evaluating on test_split ...
  evaluating on other_set_1 ...
  evaluating on other_set_2 ...




# Project_AI_WindMills
The P3 project:
The code in this repository was made using traditional image processing techniques.
To run the code make sure you have the reblade-data folder or another folder, which holds pictures of eroded wind turbine blade
and the following dependencies: 
- Python 3.8+
- opencv-python
- NumPy
- Matplotlib
- Tkinter (included with Python)


If you have all the following requirements to run the code.
- Go to main and click run
there should pop a menu up.
- if you want to run for all the images pick folder
- locate the folder the images are in
- press select
if `runThroughall` is True
the program does not load any images but prints the reblade classification, programs theoretical classification.
lastly the time spent through all the images, the theoretical average time spent per image, max time per image and the minimum time spent on an image.

else it shows the images of the process and prints the reblade classification, programs theoretical classification, minimum time soent and lastly the time spent. 
Then it waits to go to the next image if any button is pressed.

- if you want to run for a single image 
- locate the image.
the image will come up with all pipline steps made for the image
lastly the time spent through all the images, the theoretical average time spent per image, max time per image and the minimum time spent on an image.



 

