import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data_dict=pickle.load(open('./data_muñeca.pickle', 'rb'))

#Pasar las listas a array
data=np.asarray(data_dict['data'])
labels=np.asarray(data_dict['labels'])

#Division de variables x e y para entrenamiento y pruebas
x_train, x_test, y_train, y_test=train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels) #Shuffle en caso se hagan clasificadores 
model=RandomForestClassifier()
model.fit(x_train, y_train)

y_predict=model.predict(x_test)

score=accuracy_score(y_predict, y_test)
print('{}% de ejemplos que fueron clasificados correctamente'.format(score*100))

f=open('model_muñeca.p', 'wb')
pickle.dump({'model': model}, f)
f.close()
