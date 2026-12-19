# Business Client Segmentation

Independent educational prototype for grouping synthetic corporate profiles with principal component analysis (PCA) and K-means clustering. It is not affiliated with any commercial organization, and the suggestions are illustrative rather than professional consulting advice.

## Dataset

The included CSV contains 100 entirely synthetic companies (generated with NumPy, fixed random seed 42). Each row contains five numerical features: revenue in millions of euros, headcount, profit margin, growth rate, and digitalization score. No actual client records, personal data or confidential inputs are included. Do not upload real or confidential datasets to this demonstration.

## Method

1. Represent companies as rows of a 100 x 5 matrix.
2. Standardize each feature using the training mean and standard deviation.
3. Center the standardized matrix and compute its singular value decomposition, `Xc = U Sigma V^T`.
4. Project the matrix onto the first two right singular vectors, `Z = Xc V2`.
5. Apply K-means to the projected coordinates using Euclidean distance and arithmetic mean centroids. The algorithm is implemented in Python with NumPy.
6. Project new input using the fitted transformations and assign it to the nearest centroid.

The model is reproducible and uses three illustrative profiles, interpreted from their average original features. It retains about 95.08% of the standardized training variance with two principal components. This is not a classification accuracy metric and does not establish real-world performance.

## Run locally

Requires Python 3.10+ and NumPy. The browser interface is served by Python's standard-library HTTP server; no external API or database is required.

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8000. Select a preset or enter five feature values, then calculate the segment. Inspect the PCA plot, singular values, explained variance, centroids, distances, and intermediate matrices.

## Test

```bash
python -m unittest discover -s tests -v
```

The test suite includes 12 tests of matrix properties, PCA projection and reconstruction, K-means, fixed examples, input validation, reproducibility, and local HTTP endpoints.

| Input vector | Expected result |
|---|---|
| [8, 70, 8, 7, 32] | Small business in development |
| [36, 245, 14, 32, 73] | Fast-growing company |
| [120, 950, 24, 5, 85] | Mature corporation |
| [1, 2] | Invalid vector length |
| [1, 2, 3, 4, 120] | Invalid digitalization score |

The application interface and segment labels are in Romanian.

## Limits

The data distribution is intentionally simulated and does not validate the method on real companies. PCA can discard important information and K-means depends on the number, shape, and scale of clusters. This prototype is not a production decision system. Any actual deployment would require validation, governance, and review of data-access and security practices.

## Publication

This export contains only the implementation, generated dataset, standalone documentation and tests. Course materials, academic submission reports, branding assets and confidential records are intentionally excluded. NumPy is installed as a separate dependency under its applicable license. No open-source license for this project has been selected; publication and reuse permissions must be decided by the project owner.
