import cv2 as cv
import mediapipe as mp
import pickle
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


#Configuraciones basicas para Mediapipe
base_options=python.BaseOptions(model_asset_path="hand_landmarker.task")    #Llamada a archivo de modelo de IA pre entrenado
options=vision.HandLandmarkerOptions(base_options=base_options, num_hands=1, running_mode=vision.RunningMode.VIDEO) #Configuracion para deteccion de manos
hand_landmarker=vision.HandLandmarker.create_from_options(options)  
cap=cv.VideoCapture(0)  #Abrir camara
frame_timestamp=0   
tamaño=50
ventana=16
clases=3    

data=[]
label=[]

try:
    for j in range(clases):
        print(f"Recolectando datos para la muñeca clase {j}")

        done=False
        while True:
            ret, frame=cap.read()   #ret para valor booleano para identificar camara, frame para el marco de video

            if not ret:     #caso que no se detecte camara
                break

            frame=cv.flip(frame, 1)
            cv.putText(frame, f'Presionar q', (10, 30), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 2)
            cv.imshow('Live Cam', frame)
            c=cv.waitKey(25)
            if c==ord('q'):
                break

        contador=0
        while contador<tamaño:
            x_=[]
            y_=[]
            data_aux=[]
            while len(x_) < ventana:
                ret, frame=cap.read()   #ret para valor booleano para identificar camara, frame para el marco de video

                if not ret:     #caso que no se detecte camara
                    break

                frame=cv.flip(frame, 1)
                rgb_frame=cv.cvtColor(frame, cv.COLOR_BGR2RGB)  #Configuracion de colores BGR to RGB

                #detectar imagenes
                mp_image=mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame) #Convertir la imagen  a una imagen que mediapipe lea
                result=hand_landmarker.detect_for_video(mp_image, frame_timestamp)  #Detectar manos de acuerdo a la imagen que mediapipe lee
                frame_timestamp+=1

                #Dibujar marcas para las manos (deteccion de manso)
                if result.hand_landmarks:
                    wrist=result.hand_landmarks[0][0]
                    x_.append(wrist.x)
                    y_.append(wrist.y)
                cv.imshow('Live Cam', frame) #Video de la camara
                c=cv.waitKey(25) #Tiempo de espera (en ms) para que se ejecute algun comando

                if len(x_)==ventana:
                    for wrist_x, wrist_y in zip(x_, y_):
                        data_aux.append(wrist_x-x_[0])
                        data_aux.append(wrist_y-y_[0])

                    data.append(data_aux)
                    label.append(j)
                    contador+=1
            
        f=open('data_muñeca.pickle', 'wb')
        pickle.dump({'data': data, 'labels': label}, f)
        f.close()
finally:    #Ejecucion final del video
    cap.release()              
    cv.destroyAllWindows()
    cv.waitKey(1)
