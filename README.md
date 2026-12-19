# Business Client Segmentation

Proiect academic independent care foloseste algebra liniara si inteligenta artificiala pentru segmentarea companiilor in functie de profilul lor economic. Aplicatia combina analiza componentelor principale (PCA) cu algoritmul K-means.

## Problema de business

O firma de consultanta poate avea clienti cu dimensiuni, performante si nevoi diferite. Analiza manuala a fiecarui profil necesita timp. Aplicatia grupeaza companiile cu caracteristici similare si propune orientativ o directie de consultanta pentru fiecare segment.

Cele trei segmente sunt:

- IMM in dezvoltare: optimizarea proceselor si transformare digitala.
- Companie cu crestere accelerata: strategie de crestere si extindere operationala.
- Corporatie matura: eficienta operationala si managementul riscurilor.

## Datele folosite

Fisierul `companies.csv` contine 100 de companii fictive, generate cu NumPy folosind seed-ul 42. Fiecare companie este reprezentata printr-un vector cu 5 caracteristici:

1. Cifra de afaceri (milioane EUR).
2. Numarul de angajati.
3. Marja de profit (%).
4. Cresterea anuala (%).
5. Gradul de digitalizare (0-100).

Nu sunt folosite date reale despre clienti, date personale sau informatii confidentiale.

## Metoda matematica

1. Reprezentarea companiilor sub forma unei matrice X de dimensiune 100 x 5.
2. Standardizarea caracteristicilor cu media si deviatia standard, pentru a elimina diferentele de scara.
3. Centrarea matricei standardizate si descompunerea in valori singulare (SVD): `Xc = U Sigma V^T`.
4. Proiectarea datelor pe primii doi vectori singulari din dreapta (componente PCA): `Z = Xc V2`.
5. Aplicarea algoritmului K-means cu 3 centroizi. Companiile sunt atribuite celui mai apropiat centroid folosind distanta euclidiana, iar centroizii sunt actualizati prin media aritmetica.
6. Pentru un client nou, se aplica aceeasi standardizare si proiectie, apoi se determina segmentul pe baza distantei minime.

Primele doua componente principale pastreaza aproximativ 95.08% din varianta datelor standardizate. Aceasta valoare nu reprezinta acuratetea clasificarii.

## Instalare si rulare

Necesita Python 3.10+ si NumPy. Nu sunt necesare baze de date, conturi sau servicii externe.

```bash
git clone https://github.com/vl4d0ne/business-client-segmentation-AI.git
cd business-client-segmentation-AI
python -m pip install -r requirements.txt
python app.py
```

Deschide in browser: http://127.0.0.1:8000

Aplicatia permite introducerea unui vector nou, vizualizarea segmentelor in spatiul PCA si inspectarea valorilor singulare, matricelor intermediare, centroizilor si distantelor.

## Testare

```bash
python -m unittest discover -s tests -v
```

Proiectul include 12 teste automate pentru modelul matematic si serverul local.

| Vector de intrare | Rezultat asteptat |
|---|---|
| [8, 70, 8, 7, 32] | IMM in dezvoltare |
| [36, 245, 14, 32, 73] | Companie cu crestere accelerata |
| [120, 950, 24, 5, 85] | Corporatie matura |
| [1, 2] | Vector invalid |
| [1, 2, 3, 4, 120] | Grad de digitalizare invalid |

## Structura proiectului

- `app.py` - serverul local si punctul de pornire.
- `model.py` - implementarea PCA, SVD si K-means.
- `index.html` - interfata aplicatiei.
- `companies.csv` - setul de date sintetice.
- `requirements.txt` - dependentele proiectului.
- `tests/` - testele automate.

## Limitari

Datele sunt sintetice, iar rezultatele au scop demonstrativ. PCA poate pierde informatie, iar K-means depinde de numarul, forma si scara grupurilor. Modelul nu a fost validat pe companii reale.

Proiectul nu este afiliat unei organizatii comerciale. Recomandarile sunt ilustrative si nu reprezinta decizii profesionale de consultanta. Nu include materiale interne, elemente de branding sau date confidentiale. Nu a fost selectata o licenta open-source pentru acest proiect.
