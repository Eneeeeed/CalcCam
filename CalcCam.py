import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pickle
import numpy as np
from collections import deque, Counter

#Configuraciones basicas para Mediapipe
base_options=python.BaseOptions(model_asset_path="hand_landmarker.task")    #Llamada a archivo de modelo de IA pre entrenado
options=vision.HandLandmarkerOptions(base_options=base_options, num_hands=2, running_mode=vision.RunningMode.VIDEO) #Configuracion para deteccion de manos
hand_landmarker=vision.HandLandmarker.create_from_options(options)  
cap=cv.VideoCapture(0)  #Abrir camara
frame_timestamp=0
labels_dict_gestos={0: '+', 1:'-', 2:'/', 3:'*', 4:'IGUAL', 5:'BORRAR', 6:'.', 7: '0'}
tiempo_next=30
ventana_votos=30
umbral_votos=0.80
cooldown=0
model_dict=pickle.load(open('./model.p', 'rb'))
model=model_dict['model']
historial=deque(maxlen=ventana_votos)
calc=""
resultado=""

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
        candidato=None
        x_=[]
        y_=[]
        texto=""
        if not ret:     #caso que no se detecte camara
            break

        if cooldown>0:
            cooldown-=1
        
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
                prob=model.predict_proba(np.asarray([data_aux]))[0]
                clase=int(np.argmax(prob))
                if prob[clase]>=0.55:   #Asegurar que el gesto es preciso a la prediccion
                    candidato=str(labels_dict_gestos[clase])

            if candidato is None:   #En caso no se establezca algun candidado
                candidato=str(suma_dedos)

            
            if cooldown==0 and candidato is not None:   #Evaluación de cooldown de lectura de gestos
                historial.append(candidato)

                conteo=Counter(historial)               #Asignar contador de 0.8s
                ganador, votos=conteo.most_common(1)[0]
                progreso=min(votos/int(ventana_votos*umbral_votos), 1.0)
                
                cv.putText(frame, f'Elemento: {candidato}', (10, 230), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 2) #Verificacion de elemento a poner
                cv.rectangle(frame, (10, 100), (210, 120), (200, 200, 200), 2)
                cv.rectangle(frame, (10, 100), (10 + int(200 * progreso), 120), (0, 255, 0), -1)

                if len(historial)==ventana_votos and votos>=int(ventana_votos*umbral_votos):    #Logica de calculadora
                    if ganador == 'BORRAR':
                        calc = calc[:-1]
                    elif ganador == 'IGUAL':
                        try:
                            resultado = str(eval(calc)) if calc else ""
                        except Exception:
                            resultado = "Error"
                    elif ganador in '+-*/.':
                        if calc and calc[-1] not in '+-*/.':
                            calc += ganador
                    else:
                        calc += ganador

                    cooldown = tiempo_next
                    historial.clear()


        cv.putText(frame, f'Calculo: {calc}', (10, 30), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 2) #Texto para los dedos

        cv.putText(frame, f'Resultado: {resultado}', (10, 450), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 2) #Texto para los dedos

        cv.imshow('Live Cam', frame) #Video de la camara
        c=cv.waitKey(1) #Tiempo de espera (en ms) para que se ejecute algun comando
        if c==ord('q') or c==ord('Q'): #Comando de cierre de camara
            break
        elif c == ord('k') or c == ord('K'):
            calc = ""
            resultado = ""
            historial.clear()
            cooldown = 0

finally:    #Ejecucion final del video
    cap.release()              
    cv.destroyAllWindows()
    cv.waitKey(1)
