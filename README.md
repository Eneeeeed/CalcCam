# CalcCam
Pequeño proyecto el cual consiste en una calculadora que funciona mediante el uso de gestos en la camara. Como referencia usa los siguientes gestos para poder usar el programa (Puedes dar gestos personalizados en caso quieras usar la pipelien completa):
<img width="922" height="538" alt="image" src="https://github.com/user-attachments/assets/4ea3aafc-e6dd-44d2-bf75-2fdb81f7fff7" />

Consideraciones de uso:
- Considera valores del 1-9 ya que evalua cada elemento digito por digito
- Usa Q para poder salir de CalcCam
- Usa k para poder borrar los calculos

Consideraciones tecnicas:
- El modelo usa las denominadas "landmarks" para la identificación de coordenadas relativas a la mano.
- Mediante el uso de coordenadas se entreno un randomforestclassifier para la asignación de distancias relativas de coordenadas x-min(x) y y-min(y) para la asignación de gestos
- Se considero de igual manera un pequeño temporizador para poder asignar elementos a los calculos
- El temporizador considera que se mantenga algún elemento identificado para que posterior a 0.8s de mantenerlo se le asigne a la interfaz de calculo.

Video demostracion: https://www.youtube.com/watch?v=r0gMxsvLmNI
