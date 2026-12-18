import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2 as cv
import os
import pickle

base_options=python.BaseOptions(model_asset_path="hand_landmarker.task")    #Llamada a archivo de modelo de IA pre entrenado
options=vision.HandLandmarkerOptions(base_options=base_options, num_hands=1, running_mode=vision.RunningMode.IMAGE) #Configuracion para deteccion de manos
hand_landmarker=vision.HandLandmarker.create_from_options(options)  

DATA_DIR='./data'

data=[]
label=[]
for dir_ in os.listdir(DATA_DIR):
    for image_path in os.listdir(os.path.join(DATA_DIR, dir_)):
        data_aux=[]

        x_=[]
        y_=[]
        img=cv.imread(os.path.join(DATA_DIR, dir_, image_path))
        rgb_frame=cv.cvtColor(img, cv.COLOR_BGR2RGB)

        mp_image=mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result=hand_landmarker.detect(mp_image)  #Detectar manos de acuerdo a la imagen que mediapipe lee

        if result.hand_landmarks:
            for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):
                for landmark in hand_landmarks:
                    x=landmark.x
                    y=landmark.y

                    x_.append(x)
                    y_.append(y)

                for landmark in hand_landmarks:
                    x=landmark.x
                    y=landmark.y
                    data_aux.append(x-min(x_))
                    data_aux.append(y-min(y_))


            data.append(data_aux)
            label.append(dir_)

f=open('data.pickle', 'wb')
pickle.dump({'data': data, 'labels': label}, f)
f.close()

        