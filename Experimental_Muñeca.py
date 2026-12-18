import cv2 as cv
import mediapipe as mp
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pickle
from pathlib import Path
C_DIRR=Path(__file__).resolve().parent
DIRR=C_DIRR.parent

model_dict=pickle.load(open(DIRR/'model.p', 'rb'))
model=model_dict['model']

model_dict_c=pickle.load(open(C_DIRR/'model_muñeca.p', 'rb'))
model_c=model_dict_c['model']

#Configuraciones basicas para Mediapipe
base_options=python.BaseOptions(model_asset_path=str(DIRR/"hand_landmarker.task"))    #Llamada a archivo de modelo de IA pre entrenado
options=vision.HandLandmarkerOptions(base_options=base_options, num_hands=2, running_mode=vision.RunningMode.VIDEO) #Configuracion para deteccion de manos
hand_landmarker=vision.HandLandmarker.create_from_options(options)  
cap=cv.VideoCapture(0)  #Abrir camara
frame_timestamp=0   
labels_dict_gestos={0: 'SUMA', 1:'RESTA', 2:'DIV', 3:'MULT', 4:'IGUAL', 5:'BORRAR', 6:'COMA'}
labels_dict_comandos={0: 'NADA', 1:'NEXT OPE', 2:'NEXT COM'}
ventana=16
cooldown=0
umbral=0.70
texto_c="Nada"
x_c=deque(maxlen=ventana)
y_c=deque(maxlen=ventana)

def contar_dedos(landmark, hand_name):
    dedos=[]

    if hand_name=="Derecha":
        dedos.append(landmark[4].x<landmark[3].x) #Evaluacion booleana para el pulgar (validado por eje x)
    else:
        dedos.append(landmark[3].x<landmark[4].x) #Evaluacion booleana para el pulgar (validado por eje x)

    for dedo in [8,12,16,20]:
        dedos.append(landmark[dedo].y<landmark[dedo-2].y)   #Evaluacion booleana para los dedos (validado por eje y)
    
    return dedos.count(True)     #Contar solo valores verdaderos

try:
    while True:
        ret, frame=cap.read()   #ret para valor booleano para identificar camara, frame para el marco de video
        data_aux=[]

        x_=[]
        y_=[]
        texto=""
        if cooldown>0:
            cooldown-=1
        elif texto_c != "NADA":
            texto_c = "NADA"

        if not ret:     #caso que no se detecte camara
            break

        frame=cv.flip(frame, 1)
        rgb_frame=cv.cvtColor(frame, cv.COLOR_BGR2RGB)  #Configuracion de colores BGR to RGB

        #detectar imagenes
        mp_image=mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame) #Convertir la imagen  a una imagen que mediapipe lea
        result=hand_landmarker.detect_for_video(mp_image, frame_timestamp)  #Detectar manos de acuerdo a la imagen que mediapipe lee

        frame_timestamp+=1

        #Inicializacion de numero de dedos 
        dedos_der=0
        dedos_izq=0
        suma_dedos=0

        #Dibujar marcas para las manos (deteccion de manso)
        if result.hand_landmarks:
            for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):    #Deteccion para las marcas de manos y mano derecha/izquierda (agrupado en zip)
                hand_name=handedness[0].category_name #"Derecha" o "Izquierda"

                if hand_name=="Left":           # Arreglo de problema de deteccion inversa de manos + conteo de dedos
                    hand_name="Derecha"
                    dedos_der=contar_dedos(hand_landmarks, hand_name)
                else:
                    hand_name="Izquierda"
                    dedos_izq=contar_dedos(hand_landmarks, hand_name)

                suma_dedos=dedos_der+dedos_izq

                if suma_dedos==10:
                    suma_dedos=9
            
                # convertir las marcas en pixeles
                h,w,c=frame.shape   #altura, longitud y color

                for landmark in hand_landmarks:
                    x=int(landmark.x*w) #Pasar la coordenada x landmark a pixeles
                    y=int(landmark.y*h) #Pasar la coordenada y landmark a pixeles
                    cv.circle(frame, (x,y), 5, (0,0,255), -1) #Mostrar puntos asociados a la mano

                    wrist=hand_landmarks[0] #Detectar que mano es (muñeca)
                    wrist_x=int(wrist.x*w)  #Pasar coordenada x wrist a pixeles
                    wrist_y=int(wrist.y*h)  #Pasar coordenada y wrist a pixeles
                    cv.putText(frame, hand_name, (wrist_x, wrist_y-20), cv.FONT_HERSHEY_COMPLEX, 0.5, (0,0,255), 2) #Texto para el nombre la mano

            for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):    #Detectar gestos de manso
                for i, landmark in enumerate(hand_landmarks):   #Determinar ejes de la lista auxiliar
                    x=landmark.x
                    y=landmark.y

                    x_.append(x)
                    y_.append(y)

                for i, landmark in enumerate(hand_landmarks):   #Determinar ejes para la lista final
                    x=landmark.x         
                    y=landmark.y
                    
                    data_aux.append(landmark.x-min(x_)) #Deteminacion de distancias
                    data_aux.append(landmark.y-min(y_))
            
            if len(data_aux)==42:   #Asegurar que se encuentre activa solo una mano
                prediccion=model.predict(np.asarray([data_aux]))    #Prediccion por las distancias calculadas
                texto=labels_dict_gestos[int(prediccion[0])]

            wrist=result.hand_landmarks[0][0]
            x_c.append(wrist.x)
            y_c.append(wrist.y)

            if len(x_c)==ventana and cooldown==0:
                data_aux_c=[]
                for wrist_x, wrist_y in zip(x_c, y_c):
                    data_aux_c.append(wrist_x-x_[0])
                    data_aux_c.append(wrist_y-y_[0])

                prediccion_c=model_c.predict(np.asarray([data_aux_c]))
                prob=model_c.predict_proba(np.asarray([data_aux_c]))[0]
                clase=int(np.argmax(prob))
                confianza=prob[clase]

                if clase in (1, 2) and confianza>=umbral:
                    texto_c=labels_dict_comandos[int(prediccion_c[0])] 
                    cooldown=20
                    x_c.clear()
                    y_c.clear()
        else:
            x_c.clear()
            y_c.clear()
    
        cv.putText(frame, f'Dedos: {suma_dedos}', (10, 30), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 2) #Texto para los dedos
        cv.putText(frame, f'Comando: {texto_c}', (10, 70), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 2) #Texto para los dedos
        if texto:
            cv.putText(frame, f'Gesto: {texto}', (10, 450), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 2) #Texto para los dedos



        cv.imshow('Live Cam', frame) #Video de la camara
        c=cv.waitKey(1) #Tiempo de espera (en ms) para que se ejecute algun comando
        if c==ord('q') or c==ord('Q'): #Comando de cierre de camara
            break

finally:    #Ejecucion final del video
    cap.release()              
    cv.destroyAllWindows()
    cv.waitKey(1)
