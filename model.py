"""Model PCA si K-means."""
from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np

FEATURES = ["revenue_m_eur", "employees", "profit_pct", "growth_pct", "digital_pct"]
LABELS = ["Cifra de afaceri (mil. EUR)", "Angajati", "Marja de profit (%)", "Crestere anuala (%)", "Digitalizare (%)"]
BOUNDS = np.array([[0, 1000], [1, 100000], [-100, 100], [-100, 300], [0, 100]], dtype=float)
PROFILES = {
    "IMM in dezvoltare": "Optimizarea proceselor si transformare digitala",
    "Companie cu crestere accelerata": "Strategie de crestere si extindere operationala",
    "Corporatie matura": "Eficienta operationala si managementul riscurilor",
}
COLORS = ["#3976c6", "#168b77", "#d18b36"]
DATA = Path(__file__).with_name("companies.csv")

def generate_data(path=DATA):
    rng = np.random.default_rng(42)
    groups = [
        (34, [8, 70, 8, 7, 32], [3, 25, 2, 3, 7]),
        (33, [36, 245, 14, 32, 73], [8, 60, 3, 6, 8]),
        (33, [120, 950, 24, 5, 85], [18, 150, 3, 3, 7]),
    ]
    rows = []
    for n, mean, sd in groups:
        for x in rng.normal(mean, sd, (n, 5)):
            x = np.clip(x, [0.2, 5, -20, -20, 0], [1000, 100000, 100, 300, 100])
            x[1] = round(x[1])
            rows.append(np.round(x, 2))
    rng.shuffle(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["company", *FEATURES])
        writer.writerows([[f"Company {i+1:03d}", *v] for i, v in enumerate(rows)])

def load_data(path=DATA):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["company"] for r in rows], np.array([[float(r[k]) for k in FEATURES] for r in rows])

def kmeans(z, k=3, seed=42, n_init=12, max_iter=150):
    """Algoritmul K-means."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or not np.isfinite(z).all() or len(np.unique(z, axis=0)) < k or k < 1:
        raise ValueError("Date insuficiente sau invalide pentru numarul de grupuri.")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centers = [z[rng.integers(len(z))]]
        for j in range(1, k):
            d2 = ((z[:, None, :] - np.array(centers)[None, :, :]) ** 2).sum(axis=2).min(axis=1)
            centers.append(z[rng.choice(len(z), p=d2/d2.sum())])
        centers = np.array(centers)
        prev = None
        for iteration in range(1, max_iter+1):
            d2 = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = d2.argmin(axis=1)
            if prev is not None and np.array_equal(labels, prev):
                break
            prev = labels.copy()
            for j in range(k):
                members = z[labels == j]
                centers[j] = members.mean(axis=0) if len(members) else z[d2.min(axis=1).argmax()]
        d2 = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        if len(set(labels)) != k:
            continue
        inertia = float(d2.min(axis=1).sum())
        if best is None or inertia < best[0]:
            best = (inertia, centers.copy(), labels.copy(), iteration)
    if best is None:
        raise ValueError("Nu s-au putut obtine grupuri nevide.")
    return best

@dataclass
class Model:
    names: list
    x: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    standardized: np.ndarray
    center: np.ndarray
    singular: np.ndarray
    basis: np.ndarray
    evr: np.ndarray
    z: np.ndarray
    centers: np.ndarray
    labels: np.ndarray
    inertia: float
    iterations: int
    rmse: float
    segments: list

    def predict(self, vector):
        a = np.asarray(vector, dtype=float)
        if a.shape != (5,) or not np.isfinite(a).all() or np.any(a < BOUNDS[:, 0]) or np.any(a > BOUNDS[:, 1]) or a[1] != int(a[1]):
            raise ValueError("Introduceti cinci valori numerice in intervalele permise; angajatii trebuie sa fie intregi.")
        std = (a - self.mean) / self.scale
        centered = std - self.center
        z = centered @ self.basis[:2].T
        distances = np.linalg.norm(self.centers-z, axis=1)
        group = int(distances.argmin())
        return {"vector": a.tolist(), "standardized": std.tolist(), "centered": centered.tolist(),
                "pca": z.tolist(), "distances": distances.tolist(), "group": group,
                "segment": self.segments[group]["name"], "service": self.segments[group]["service"],
                "outside": bool(np.any(a < self.x.min(axis=0)) or np.any(a > self.x.max(axis=0)))}

    def dashboard(self):
        return {"features": LABELS, "n": len(self.x), "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "center": self.center.tolist(), "singular": self.singular.tolist(), "basis": self.basis[:2].tolist(),
                "evr": self.evr.tolist(), "retained": float(self.evr[:2].sum()), "rmse": self.rmse,
                "inertia": self.inertia, "iterations": self.iterations, "segments": self.segments,
                "points": [{"name": n, "raw": x.tolist(), "std": s.tolist(), "centered": (s-self.center).tolist(),
                            "pca": z.tolist(), "group": int(g)} for n,x,s,z,g in zip(self.names,self.x,self.standardized,self.z,self.labels)]}

def fit(names, x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 5 or x.shape[0] < 5 or len(names) != len(x) or not np.isfinite(x).all():
        raise ValueError("Este necesara o matrice numerica cu cel putin cinci observatii si cinci caracteristici.")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    s = (x-mean)/scale
    center = s.mean(axis=0)
    xc = s-center
    _, singular, basis = np.linalg.svd(xc, full_matrices=False)
    if np.sum(singular**2) <= 0:
        raise ValueError("Date fara variatie.")
    # Fixam semnul vectorilor singulari.
    for j in range(len(basis)):
        if basis[j, np.argmax(np.abs(basis[j]))] < 0:
            basis[j] *= -1
    evr = singular**2 / np.sum(singular**2)
    z = xc @ basis[:2].T
    inertia, centers, labels, it = kmeans(z)
    reconstructed = z @ basis[:2] + center
    rmse = float(np.sqrt(np.mean((s-reconstructed)**2)))
    raw_means = np.array([x[labels == j].mean(axis=0) for j in range(3)])
    # Etichetam grupurile dupa profilul mediu.
    mature = int(raw_means[:, 0].argmax())
    growth = max((i for i in range(3) if i!=mature), key=lambda i: raw_means[i, 3])
    small = next(i for i in range(3) if i not in (mature,growth))
    mapping = {small: "IMM in dezvoltare", growth:"Companie cu crestere accelerata", mature:"Corporatie matura"}
    segments = [{"id": j, "name":mapping[j], "service": PROFILES[mapping[j]], "color": COLORS[j],
                 "count":int((labels==j).sum()), "centroid": centers[j].tolist(), "mean": raw_means[j].tolist()} for j in range(3)]
    return Model(names,x,mean,scale,s,center,singular,basis,evr,z,centers,labels,inertia,it,rmse,segments)

if __name__ == "__main__":
    generate_data()
    m = fit(*load_data())
    print("EVR 2D:", m.evr[:2].sum(), "RMSE:", m.rmse, "Inertia:", m.inertia)
    print([(s["name"], s["count"]) for s in m.segments])
