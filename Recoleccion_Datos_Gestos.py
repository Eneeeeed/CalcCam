import cv2 as cv
import os

DATA_DIR='./data'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

clases=8
tamaño=100
cap=cv.VideoCapture(0)

try:
    for j in range(clases):
        if not os.path.exists(os.path.join(DATA_DIR, str(j))):
            os.makedirs(os.path.join(DATA_DIR, str(j)))

        print(f"Recolectando datos para la clase {j}")
        done=False
        while True:     #Primer video
            ret, frame=cap.read()  
            if not ret:
                break

            frame=cv.flip(frame, 1)
            cv.putText(frame, f'Presionar q', (10, 30), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 2)
            cv.imshow('Live Cam', frame)
            c=cv.waitKey(25)
            if c==ord('q'):
                break

        contador=0
        while contador<tamaño:  #Segundo video TOMA CAPTURAS FRAME POR FRAME
            ret, frame=cap.read()
            if not ret:
                break

            frame=cv.flip(frame, 1)
            cv.imshow('Live Cam', frame)
            cv.waitKey(25)
            cv.imwrite(os.path.join(DATA_DIR, str(j), '{}.jpg'.format(contador)), frame)
            contador+=1

finally:
    cap.release()              
    cv.destroyAllWindows()

