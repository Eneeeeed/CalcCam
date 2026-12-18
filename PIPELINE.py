def pipeline():
    print("=== CalcCAM ===")
    print("1. Pipeline completo (Recoleccion de datos hasta calculadora)")
    print("2. Abrir calculadora directamente (usar model.p actual)")
    print("3. Salir")

    opcion = input("Elige una opción (1,2,3): ").strip()
    while True:
        if opcion == "1":
            from CalcCam import calccam
            from Recoleccion_Datos_Gestos import tomar_datos
            from Procesar_Datos_Gestos import procesar_datos
            from ML_Gestos_Manos import ml_gestos
            
            tomar_datos()
            procesar_datos()
            ml_gestos()
            calccam()
        elif opcion == "2":
            from CalcCam import calccam

            calccam()
        else:
            print("Saliendo.")
            break


if __name__ == "__main__":
    pipeline()