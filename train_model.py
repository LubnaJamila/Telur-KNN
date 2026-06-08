import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
import pickle

# Contoh data dan pelatihan model ketebalan
df_ketebalan = pd.read_excel('model/data_telur_ketebalan_2.xlsx')
X_ketebalan = df_ketebalan[['Nilai_R', 'Nilai_G', 'Nilai_B']]
y_ketebalan = df_ketebalan['Label']

X_train, X_test, y_train, y_test = train_test_split(X_ketebalan, y_ketebalan, test_size=0.2, random_state=42)
model_ketebalan = KNeighborsClassifier(n_neighbors=1)
model_ketebalan.fit(X_train, y_train)

with open('model/model_ketebalan2.pkl', 'wb') as f:
    pickle.dump(model_ketebalan, f)

# Contoh data dan pelatihan model noda
df_noda = pd.read_excel('model/data_telur_noda.xlsx')
X_noda = df_noda[['Jumlah_Noda']]
y_noda = df_noda['Grade']

X_train, X_test, y_train, y_test = train_test_split(X_noda, y_noda, test_size=0.2, random_state=42)
model_noda = KNeighborsClassifier(n_neighbors=3)
model_noda.fit(X_train, y_train)

with open('model/model_noda2.pkl', 'wb') as f:
    pickle.dump(model_noda, f)
